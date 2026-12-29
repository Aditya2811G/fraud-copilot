"""File locations and settings shared by every module."""

from dataclasses import dataclass
from pathlib import Path

SEED = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.10  # the remaining 20% is the test set
LABEL_DELAY_DAYS = 30  # a fraud report becomes visible this long after payment
SECONDS_PER_DAY = 86_400

# A device shared by more accounts than this (for example "Windows + Chrome")
# says nothing about a link between them, so the graph does not follow it.
MAX_ACCOUNTS_PER_DEVICE = 20

EVAL_CASES = 50
DEV_CASES = 8  # for tuning prompts; taken from validation, never from test
MAX_INVESTIGATOR_TURNS = 4  # rounds of tool calls before the Analyst takes over

# Published size of the IEEE-CIS training set, used to catch a bad download.
EXPECTED_ROWS = 590_540
EXPECTED_FRAUDS = 20_663


@dataclass(frozen=True)
class Paths:
    """All paths hang off one root, so tests can use a temporary folder."""

    root: Path = Path(".")

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def db(self) -> Path:
        return self.root / "data" / "fraud.duckdb"

    @property
    def cases(self) -> Path:
        return self.root / "data" / "cases.json"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def results(self) -> Path:
        return self.root / "results"


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    input_price: float  # paid list price, USD per 1M tokens
    output_price: float
    seconds_between_calls: float  # stays under the free requests-per-minute limit


# Prices checked on the providers' pricing pages on 29 December 2026.
# Check them again before you publish results.
MODELS = {
    "groq": ModelSpec("groq", "openai/gpt-oss-120b", 0.33, 0.71, 6.5),
    "gemini": ModelSpec("gemini", "gemini-3.5-flash-lite", 0.30, 2.50, 6.5),
    "groq-small": ModelSpec("groq", "openai/gpt-oss-20b", 0.17, 0.36, 6.5),
}
