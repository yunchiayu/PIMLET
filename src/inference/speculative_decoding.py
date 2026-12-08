"""Expected progress for analytical target-only speculative verification."""

from dataclasses import dataclass
import json
from math import floor, isfinite
from pathlib import Path

def load_acceptance_table(path: Path) -> dict:
    """Read an EAGLE-3 table indexed by acceptance source, then draft length."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != "eagle3_acceptance_length_v1":
        raise ValueError(f"{path} must contain an EAGLE-3 acceptance table")
    tables = document.get("acceptance_lengths")
    if not isinstance(tables, dict):
        raise ValueError(f"{path} requires acceptance_lengths")
    return tables


@dataclass(frozen=True)
class SpeculativeDecoding:
    """Target input tokens and mean committed tokens per verification round."""

    verification_length: int
    acceptance_length: float

    def __post_init__(self) -> None:
        if type(self.verification_length) is not int or self.verification_length < 2:
            raise ValueError("Speculative verification_length must be an integer of at least two")
        mean = self.acceptance_length
        if (type(mean) not in (int, float) or not isfinite(mean)
                or not 1 <= mean <= self.verification_length):
            raise ValueError("acceptance_length must be finite and within the verification length")

    def count_rounds(self, remaining_tokens: int) -> int:
        """Count paid rounds after prefill's first token using cumulative half-up rounding."""
        if type(remaining_tokens) is not int or remaining_tokens < 0:
            raise ValueError("remaining_tokens must be a nonnegative integer")
        # Acceptance is at least one. One round per remaining token is an upper bound.
        lower, upper = 0, remaining_tokens
        while lower < upper:
            rounds = (lower + upper) // 2
            committed = floor(rounds * self.acceptance_length + 0.5)
            if committed < remaining_tokens:
                lower = rounds + 1
            else:
                upper = rounds
        return lower
