"""Checks each claim against the tool output it cites. Plain code, no LLM.

A claim passes only if:
  1. the evidence id exists,
  2. the field exists in that evidence,
  3. the stated value equals the real one, and
  4. every number in the sentence appears in that evidence, or in the basic
     facts of the payment itself, so "196 is above the earlier maximum" can pass.
"""

import json
import re

from pydantic import BaseModel, Field

ENTITY_ID = re.compile(r"\b(?:[ADT]_\w+|E\d+)\b")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


class Claim(BaseModel):
    text: str
    evidence_id: str
    field: str
    value: str | int | float | bool | None = None


class Report(BaseModel):
    verdict: str = Field(pattern="^(fraud|legitimate)$")
    confidence: float = Field(ge=0, le=1)
    claims: list[Claim] = Field(min_length=1, max_length=8)


def lookup(result, path: str):
    """Follow a path such as rows[0].total. Raises KeyError if it is wrong."""
    for part in re.findall(r"[^.\[\]]+", path):
        try:
            result = result[int(part)] if isinstance(result, list) else result[part]
        except (KeyError, IndexError, TypeError, ValueError):
            raise KeyError(path) from None
    return result


def find_field(result: dict, path: str):
    """Like lookup, but forgives a needless "result." or "rows[0]." in front.

    Only the address is forgiven. The value found there must still match.
    """
    path = path.removeprefix("result.")
    if "rows" not in result:
        path = re.sub(r"^rows(\[\d+\]|\.\d+)\.", "", path)
    return lookup(result, path)


def list_facts(evidence: dict[str, dict]) -> str:
    """Every single value the Analyst may cite, one per line, with its address."""

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from walk(item, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                yield from walk(item, f"{path}[{i}]")
        else:
            yield f"{path} = {json.dumps(value, default=str)}"

    blocks = []
    for evidence_id, item in evidence.items():
        request = f" {json.dumps(item['args'], default=str)}" if item["args"] else ""
        facts = list(walk(item["result"], "")) or ["(no rows)"]
        blocks.append("\n".join([f"{evidence_id} from {item['tool']}{request}:", *facts]))
    return "\n\n".join(blocks)


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(str(value).replace(",", "").strip().lstrip("$").rstrip("%"))
    except ValueError:
        return None


def _rounds_to(stated: str, actual: float) -> bool:
    """True if actual, rounded as precisely as stated was written, matches it."""
    stated = stated.replace(",", "")
    decimals = len(stated.partition(".")[2])
    return abs(round(actual, decimals) - float(stated)) < 1e-9


def same(stated, actual) -> bool:
    a, b = _number(stated), _number(actual)
    if a is not None and b is not None:
        return _rounds_to(f"{a:.10f}".rstrip("0").rstrip("."), b)
    return str(stated).strip().casefold() == str(actual).strip().casefold()


def _numbers_in(value) -> list[float]:
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers_in(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers_in(v)]
    if isinstance(value, str):
        cleaned = ENTITY_ID.sub(" ", value)
        return [float(n.replace(",", "")) for n in NUMBER.findall(cleaned)]
    number = _number(value)
    return [] if number is None else [number]


def check_claim(claim: Claim, evidence: dict[str, dict]) -> str | None:
    """Return the reason a claim fails, or None if it passes."""
    source = evidence.get(claim.evidence_id)
    if source is None:
        return f"evidence {claim.evidence_id} does not exist"
    try:
        actual = find_field(source["result"], claim.field)
    except KeyError:
        return f"field {claim.field} is not in {claim.evidence_id}"
    if isinstance(actual, (dict, list)):
        return f"field {claim.field} is not a single value"
    if not same(claim.value, actual):
        return f"stated {claim.value!r}, evidence says {actual!r}"

    known = _numbers_in(source["result"]) + _numbers_in(source["args"])
    for item in evidence.values():
        if item["tool"] == "case_facts":
            known += _numbers_in(item["result"])
    for number in NUMBER.findall(ENTITY_ID.sub(" ", claim.text)):
        # A score of 0.87 may fairly be written as 87%.
        if not any(_rounds_to(number, abs(k)) or _rounds_to(number, abs(k) * 100) for k in known):
            return f"number {number} in the text is not in {claim.evidence_id}"
    return None
