"""One wrapper around both LLM providers: pacing, retries, tokens and timing."""

import re
import time

from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from fraud_copilot.config import MODELS, ModelSpec

MAX_ATTEMPTS = 6
DAILY_LIMIT = re.compile(r"per day|perday|\b[RT]PD\b", re.IGNORECASE)


class QuotaExhausted(Exception):
    """The free daily limit is used up. Run the same command again tomorrow."""


def make_chat(spec: ModelSpec):
    load_dotenv()
    if spec.provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=spec.model_id,
            temperature=0,
            max_tokens=2500,
            reasoning_effort="low",
            max_retries=0,
            timeout=90,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    # No temperature: this Gemini model ignores it, so its runs can vary slightly.
    return ChatGoogleGenerativeAI(
        model=spec.model_id, max_output_tokens=4000, max_retries=0, timeout=90
    )


class CaseFailed(Exception):
    """The model cannot finish this case. Score it as undecided and move on."""


class LLM:
    def __init__(self, name: str, chat=None, sleep=time.sleep):
        self.name = name
        self.spec = MODELS[name]
        self.chat = chat or make_chat(self.spec)
        self._sleep = sleep
        self._last_call = float("-inf")
        self.reset()

    def reset(self) -> None:
        """Start counting again for a new case."""
        self.seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.requests = 0
        self.malformed_calls = 0

    @property
    def cost(self) -> float:
        """What this would cost at the paid list price, in USD."""
        return (
            self.input_tokens * self.spec.input_price
            + self.output_tokens * self.spec.output_price
        ) / 1_000_000

    def invoke(self, messages: list, tools: list | None = None) -> AIMessage:
        """Call the model. Only the successful attempt counts towards latency."""
        chat = self.chat.bind_tools(tools) if tools else self.chat
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = self._last_call + self.spec.seconds_between_calls - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()
            start = time.perf_counter()
            try:
                reply = chat.invoke(messages)
            except Exception as error:
                # Groq returns these when the model writes output it cannot parse.
                if "tool_use_failed" in str(error) or "output_parse_failed" in str(error):
                    self.malformed_calls += 1
                    if self.malformed_calls >= 3:
                        raise CaseFailed("three malformed replies") from error
                    continue
                delay = retry_delay(error, attempt)
                if delay is None or attempt == MAX_ATTEMPTS:
                    raise
                print(f"    retry {attempt} in {delay:.0f}s: {str(error)[:120]}")
                self._sleep(delay)
                continue
            self.seconds += time.perf_counter() - start
            self.requests += 1
            usage = reply.usage_metadata or {}
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            return reply
        raise CaseFailed("no usable reply")


def retry_delay(error: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None if retrying cannot help."""
    text = str(error)
    if "413" in text or "too large" in text.lower():
        raise CaseFailed(text[:300]) from error
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "rate_limit" in text:
        if DAILY_LIMIT.search(text):
            raise QuotaExhausted(text[:300]) from error
        return 20.0 * attempt
    if re.search(r"\b50[0234]\b|timed? ?out|connection", text, re.I):
        return 5.0 * attempt
    return None


def text_of(message: AIMessage) -> str:
    """Plain text of a reply; some providers return a list of blocks."""
    if isinstance(message.content, str):
        return message.content
    return "".join(
        b if isinstance(b, str) else b.get("text", "") if b.get("type", "text") == "text" else ""
        for b in message.content
    )
