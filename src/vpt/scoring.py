"""Turn raw responses into answers and summarise accuracy."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence


def parse_answer(text: str, options: Sequence[str]) -> str | None:
    """Map a free-text response onto one of the options.

    Returns the option if exactly one of them appears as a whole word, and
    ``None`` if none or more than one does.
    """
    lowered = text.lower()
    found = [opt for opt in options if re.search(rf"\b{re.escape(opt.lower())}\b", lowered)]
    return found[0] if len(found) == 1 else None


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = correct / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(records: Iterable[dict]) -> list[dict]:
    """Accuracy per (frame, axis, congruent) cell, for the main wording.

    A response that could not be parsed counts as wrong and is also tallied
    under ``invalid``.
    """
    cells: dict[tuple[str, str, bool], dict[str, int]] = defaultdict(
        lambda: {"n": 0, "correct": 0, "invalid": 0}
    )
    for record in records:
        if record.get("wording", 1) != 1:
            continue
        cell = cells[record["frame"], record["axis"], record["congruent"]]
        cell["n"] += 1
        cell["correct"] += int(record["correct"])
        cell["invalid"] += int(record["parsed"] is None)

    summary = []
    for (frame, axis, congruent), cell in sorted(cells.items()):
        low, high = wilson_interval(cell["correct"], cell["n"])
        summary.append(
            {
                "frame": frame,
                "axis": axis,
                "congruent": congruent,
                **cell,
                "accuracy": cell["correct"] / cell["n"],
                "ci_low": low,
                "ci_high": high,
            }
        )
    return summary
