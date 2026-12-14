"""Format results for reading."""

from __future__ import annotations

from collections.abc import Sequence

_HEADER = "| model | frame | axis | congruent | n | accuracy | 95% CI | invalid |"
_RULE = "|---|---|---|---|---:|---:|---|---:|"


def markdown_table(results: Sequence[dict]) -> str:
    """One row per model and (frame, axis, congruent) cell."""
    lines = [_HEADER, _RULE]
    for result in results:
        for cell in result["summary"]:
            lines.append(
                "| {model} | {frame} | {axis} | {congruent} | {n} | {accuracy:.2f} "
                "| [{ci_low:.2f}, {ci_high:.2f}] | {invalid} |".format(
                    model=result["model"],
                    frame=cell["frame"],
                    axis=cell["axis"],
                    congruent="yes" if cell["congruent"] else "no",
                    n=cell["n"],
                    accuracy=cell["accuracy"],
                    ci_low=cell["ci_low"],
                    ci_high=cell["ci_high"],
                    invalid=cell["invalid"],
                )
            )
    return "\n".join(lines)
