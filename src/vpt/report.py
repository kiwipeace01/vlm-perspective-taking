"""Format results for reading."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import quantiles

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


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], text: int = 1) -> str:
    """A markdown table whose first ``text`` columns hold text and the others numbers."""
    rule = ["---" if i < text else "---:" for i in range(len(header))]
    return "\n".join("| " + " | ".join(line) + " |" for line in [header, rule, *rows])


def with_interval(measured: dict | None) -> str:
    """A number with its interval, as ``0.71 (0.65 to 0.77)``."""
    if measured is None:
        return "-"
    return "{value:.2f} ({low:.2f} to {high:.2f})".format(**measured)


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _question(row: dict) -> str:
    name = f"{row['frame']}, {row['axis']}"
    return name if row.get("wording", 1) == 1 else f"{name}, other wording"


def answers_table(rows: Sequence[dict]) -> str:
    """What :func:`vpt.analysis.measure` found for one model."""
    names = [
        "accuracy",
        "agree",
        "differ",
        "follows_picture",
        "follows_observer",
        "leans_picture",
        "leans_observer",
    ]
    header = ["question", "n", "unusable", "second option", "named first"]
    header += [name.replace("_", " ") for name in names]
    return _table(
        header,
        [
            [
                _question(row),
                str(row["n"]),
                str(row["unusable"]),
                _share(row["second_share"]),
                _share(row["named_first_share"]),
                *(with_interval(row.get(name)) for name in names),
            ]
            for row in rows
        ],
    )


def _range(ends: Sequence[float] | None) -> str:
    return "-" if ends is None else "{:.2f} to {:.2f}".format(*ends)


def _middle_half(layers: Sequence[int]) -> str:
    """Where most of the picked layers are."""
    low, _, high = quantiles(layers, n=4, method="inclusive")
    return f"{low:.0f} to {high:.0f}"


def readout_table(rows: Sequence[dict]) -> str:
    """What :func:`vpt.probing.best_readout` found for one model."""
    header = ["question", "read out", "n", "layers", "accuracy", "single splits", "agree", "differ"]
    return _table(
        header,
        [
            [
                _question(row),
                row["target"],
                str(row["n"]),
                _middle_half(row["layers"]),
                with_interval(row["accuracy"]),
                _range(row["splits"]),
                *(with_interval(row[name]) for name in ("agree", "differ")),
            ]
            for row in rows
        ],
        text=2,
    )


def observer_readout_table(rows: Sequence[dict]) -> str:
    """How the observer probe compares with what the model's own answer gives away."""
    names = [
        "comparison",
        "gain_over_answer",
        "gain_over_camera_question",
        "model_right",
        "model_wrong",
    ]
    rows = [row for row in rows if (row["frame"], row["target"]) == ("observer", "observer")]
    return _table(
        ["axis", "accuracy", "by luck"] + [name.replace("_", " ") for name in names],
        [
            [
                row["axis"],
                with_interval(row["accuracy"]),
                _range(row.get("by_luck")),
                *(with_interval(row.get(name)) for name in names),
            ]
            for row in rows
        ],
    )
