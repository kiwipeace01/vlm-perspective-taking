"""Turn the saved results into docs/results.md and two charts.

Run from the repository root, after `vpt eval` and `vpt probe`. Needs the `docs` extra.

    python docs/make_results.py
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vpt import analysis, report

MODELS = {
    "smolvlm-256m": "SmolVLM 256M",
    "smolvlm-500m": "SmolVLM 500M",
    "smolvlm-2.2b": "SmolVLM 2.2B",
}
CONTROL = "smolvlm-256m-untrained"  # the network of the smallest model, with random weights
# What the model is asked directly, and the probe target that goes with it.
PIECES = {
    "side in the image": (("camera", "lateral"), "camera"),
    "arrow points up or down": (("arrow", "sagittal"), "arrow-sagittal"),
    "arrow points left or right": (("arrow", "lateral"), "arrow-lateral"),
    "side from the arrow": (("observer", "lateral"), "observer"),
}
AXES = {"lateral": "left/right", "sagittal": "front/behind"}

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT_INK, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "xtick.color": SOFT_INK,
        "ytick.color": INK,
    }
)


def _find(rows: list[dict], **wanted) -> dict:
    (row,) = [row for row in rows if wanted.items() <= row.items()]
    return row


def _dot(ax, measured: dict, y: float, color: str) -> None:
    """A value with its interval."""
    ax.plot([measured["low"], measured["high"]], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(measured["value"], y, "o", ms=8, color=color, mec="white", mew=1)


def _legend(fig, names: dict[str, str]) -> None:
    handles = [plt.Line2D([], [], marker="o", ms=8, lw=2, color=color) for color in names.values()]
    fig.legend(handles, names, loc="upper left", ncols=2, frameon=False, bbox_to_anchor=(0.0, 1.0))


def _percent_axis(ax, rows: list[str], low: float = 0.0) -> None:
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(low - 0.02, 1.02)
    ticks = [tick / 4 for tick in range(5) if tick / 4 >= low]
    ax.set_xticks(ticks, [f"{tick:.0%}" for tick in ticks])
    for tick in ticks:
        if tick != 0.5:
            ax.axvline(tick, color=GRID, lw=1, zorder=0)
    ax.axvline(0.5, color=SOFT_INK, lw=1.5, dashes=(4, 3), zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def answers_chart(measured: dict[str, list[dict]], out: Path) -> None:
    """Accuracy on the left/right questions where the two views agree and where they differ."""
    questions = {
        "camera": "In the image, is it left or right of the arrow?",
        "observer": "Standing at the arrow, is it on your left or right?",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 1.5 + 0.62 * len(measured)), sharey=True)
    for ax, (frame, question) in zip(axes, questions.items(), strict=True):
        for y, rows in enumerate(measured.values()):
            row = _find(rows, frame=frame, axis="lateral", wording=1)
            _dot(ax, row["agree"], y - 0.15, BLUE)
            _dot(ax, row["differ"], y + 0.15, ORANGE)
        _percent_axis(ax, [MODELS.get(key, key) for key in measured])
        ax.set_title(question, pad=10)
    axes[0].set_xlabel("right answers (dashed line: guessing, 50%)", color=SOFT_INK, size=10)
    axes[1].set_xlabel("right answers", color=SOFT_INK, size=10)
    _legend(
        fig,
        {"image and arrow give the same answer": BLUE, "they give opposite answers": ORANGE},
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def readout_chart(measured: dict, probes: dict, out: Path) -> None:
    """What each model says when asked, next to what probes read out of its activations."""
    fig, axes = plt.subplots(1, len(probes), figsize=(9.5, 3.4), sharey=True, squeeze=False)
    for ax, (key, probe) in zip(axes[0], probes.items(), strict=True):
        for y, ((frame, axis), target) in enumerate(PIECES.values()):
            says = _find(measured[key], frame=frame, axis=axis, wording=1)["accuracy"]
            inside = _find(probe["readout"], frame="observer", axis="lateral", target=target)
            _dot(ax, says, y + 0.13, ORANGE)
            _dot(ax, inside["accuracy"], y - 0.13, BLUE)
        _percent_axis(ax, list(PIECES), low=0.5)
        ax.set_xlim(0.43, 1.02)
        ax.set_title(MODELS.get(key, key), pad=8)
    axes[0][0].set_xlabel("right answers (dashed: guessing, 50%)", color=SOFT_INK, size=10)
    _legend(fig, {"read out of its activations by a probe": BLUE, "what the model says": ORANGE})
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200)
    plt.close(fig)


READING = """\
## How to read the tables

About the answers:

- *second option*: how often the model gives the second of the two words (right, below, behind, down). *Named first*: how often it gives the word that the question names first.
- *agree* and *differ*: right answers where the image and the arrow give the same answer, and where they give opposite answers. On front/behind, "above" in the image counts as "front" and "below" as "behind".
- *follows picture* and *follows observer*: 1 if the answers always match that view, 0 if they have nothing to do with it.
- *leans picture* and *leans observer*: the ranking scores from the rules. 0.5 is guessing. Below 0.5 the model leans away from that view. They look only at the first piece of each word, so an answer like "In front." is not covered.
- *unusable*: answers that name neither option, or both. They count as wrong.

About the probes:

- *read out*: "camera" is the side in the image, "observer" is the side from the arrow, and the other two are the way the arrow points. Arrows within 20 degrees of pointing neither way are left out there.
- *layers*: the middle half of the layers that were picked.
- *accuracy*: the average over ten ways of dividing the scenes into training and test. *Single splits*: the lowest and the highest of the ten. The intervals come from drawing the scenes again. The probes are not fitted again for each draw, so the intervals of their scores are a little too narrow.
- *by luck*: the lowest and the highest score of the same probe on 40 sets of answers that were dealt out to the scenes at random. Only for left/right, the main result.
- *comparison*: a probe that only gets the model's own lean, which word the question names first, the side in the image, and the first two multiplied by the third.
- *gain over answer*: the probe minus the comparison. *Gain over camera question*: the probe minus the same probe on image questions.
- *model right* and *model wrong*: the probe's score on pictures where the model itself was right or wrong, averaged over the two possible answers. "-" means too few pictures or, for the untrained copy, no answers."""  # noqa: E501


def _verdict(yes: bool, no: bool = False) -> str:
    return "yes" if yes else "no" if no else "unclear"


def verdicts(measured: list[dict], probe: dict, axis: str) -> dict[str, str]:
    """The rules from rules.md, applied to one model and one axis."""
    own = _find(measured, frame="observer", axis=axis, wording=1)
    picture, observer = own["follows_picture"], own["follows_observer"]
    leans_picture = own["leans_picture"]
    easy = [
        _find(measured, frame=frame, axis=which, wording=1)["accuracy"]
        for frame, which in (("arrow", "lateral"), ("arrow", "sagittal"), ("camera", axis))
    ]
    inside = _find(probe["readout"], frame="observer", axis=axis, target="observer")
    gain, extra = inside["gain_over_answer"], inside["gain_over_camera_question"]
    right, wrong = inside["model_right"], inside["model_wrong"]

    readable = _verdict(
        gain["value"] >= 0.05
        and gain["low"] > 0
        and min(inside["agree"]["value"], inside["differ"]["value"]) > 0.5
        and ("by_luck" not in inside or inside["accuracy"]["value"] > inside["by_luck"][1]),
        gain["high"] < 0.05,
    )
    if any(question["low"] <= 0.6 for question in easy):
        unused = "cannot tell"
    else:
        seen = all(question["value"] >= 0.8 and question["low"] > 0.7 for question in easy)
        unused = "yes" if seen and observer["high"] < 0.1 else "not shown"
    if right is None or wrong is None:
        hidden = "too few pictures"
    elif readable != "yes":
        hidden = "not shown"
    else:
        hidden = "yes" if min(right["low"], wrong["low"]) > 0.5 else "not shown"
    return {
        "The answers follow the picture": _verdict(
            picture["value"] >= 0.2 and picture["low"] > 0,
            picture["low"] > -0.1
            and picture["high"] < 0.1
            and leans_picture["low"] > 0.45
            and leans_picture["high"] < 0.55,
        ),
        "The model takes the observer's view": _verdict(
            observer["value"] >= 0.2 and observer["low"] > 0 and own["differ"]["low"] > 0.5,
            observer["high"] < 0.1 and own["leans_observer"]["high"] < 0.55,
        ),
        "It does more than flip the picture's answer when the arrow points down": (
            "yes" if own["accuracy"]["low"] > 0.8 else "not shown"
        ),
        "It sees the arrow but does not use it": unused,
        "The observer's answer can be read out of the activations, "
        "beyond what the model's own answer gives away": readable,
        "The right answer is in there when the model says the wrong one": hidden,
        "It is there because the question asked for it": (
            "yes" if extra["value"] >= 0.05 and extra["low"] > 0 else "not shown"
        ),
    }


def _verdict_table(measured: dict, probes: dict) -> str:
    columns = [(key, axis) for axis in AXES for key in probes]
    found = [verdicts(measured[key], probes[key], axis) for key, axis in columns]
    names = [f"{MODELS.get(key, key)}, {AXES[axis]}" for key, axis in columns]
    lines = [
        "| claim | " + " | ".join(names) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for claim in found[0]:
        lines.append(f"| {claim} | " + " | ".join(column[claim] for column in found) + " |")
    return "\n".join(lines)


def _angle_table(records: list[dict], axis: str) -> str:
    lines = [
        "| arrow turned by | n | right answers | if it always answered from the image |",
        "|---|---:|---:|---:|",
    ]
    for row in analysis.by_angle(records, axis):
        lines.append(
            f"| {row['from']} to {row['to']}° | {row['n']} "
            f"| {row['accuracy']:.2f} | {row['image']:.2f} |"
        )
    return "\n".join(lines)


def _comparisons(results: dict[str, dict]) -> str:
    lines = [
        "| models | axis | difference in agree + differ - 1 | two models differ |",
        "|---|---|---:|---|",
    ]
    for (one, first), (two, second) in combinations(results.items(), 2):
        for axis in AXES:
            difference = analysis.compare(second["records"], first["records"], axis)
            apart = difference["low"] > 0 or difference["high"] < 0
            verdict = "yes" if apart and abs(difference["value"]) >= 0.1 else "not shown"
            lines.append(
                f"| {MODELS.get(two, two)} minus {MODELS.get(one, one)} | {axis} "
                f"| {report.with_interval(difference)} | {verdict} |"
            )
    return "\n".join(lines)


def results_page(results: dict, measured: dict, probes: dict, control: dict | None) -> str:
    parts = [
        "# All results",
        "Made by `python docs/make_results.py` from the files in `results/balanced`. "
        "What would count as an answer is in [rules.md](rules.md). I wrote that down before "
        "running the models on this test, and it lists what I changed later. "
        "Brackets hold 95% intervals. "
        "Lateral is left/right, sagittal is above/below, front/behind or up/down.",
        "![Right answers of the three models on the left/right questions](answers.png)",
    ]
    if probes:
        parts += ["## What the rules say", _verdict_table(measured, probes)]
    parts.append(READING)
    for key, result in results.items():
        run = result["run"]
        parts += [
            f"## {MODELS.get(key, key)}",
            f"`{result['model']}`, revision `{run.get('revision')}`, {run.get('dtype')} on "
            f"{run.get('device')}, transformers {run.get('transformers')}.",
            "### Answers",
            report.answers_table(measured[key]),
        ]
        for axis, name in AXES.items():
            parts += [
                f"Observer questions, {name}, by how far the arrow is turned away from "
                "pointing up:",
                _angle_table(result["records"], axis),
            ]
        if key in probes:
            parts += [
                "### What probes read out of the activations",
                report.readout_table(probes[key]["readout"]),
                "The observer's answer on the observer questions, against the comparison probe "
                "and against the same probe on image questions:",
                report.observer_readout_table(probes[key]["readout"]),
            ]
    if len(results) > 1:
        parts += ["## Models against each other", _comparisons(results)]
    if control:
        parts += [
            "## An untrained copy of the smallest model",
            "The same network with random weights, in float32. It can't answer anything, so there "
            "are only probes. What they read out here comes with the shape of the network and "
            "was not learned.",
            report.readout_table(control["readout"]),
            "The observer's answer on the observer questions:",
            report.observer_readout_table(control["readout"]),
        ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results/balanced"))
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    args = parser.parse_args()

    results, probes = {}, {}
    for key in args.models:
        results[key] = json.loads((args.results / f"{key}.json").read_text(encoding="utf-8"))
        path = args.results / f"{key}-probes.json"
        if path.exists():
            probes[key] = json.loads(path.read_text(encoding="utf-8"))
    measured = {key: analysis.measure(result["records"]) for key, result in results.items()}
    path = args.results / f"{CONTROL}-probes.json"
    control = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    page = results_page(results, measured, probes, control)
    (args.out / "results.md").write_text(page, encoding="utf-8")
    answers_chart(measured, args.out / "answers.png")
    if probes:
        readout_chart(measured, probes, args.out / "readout.png")


if __name__ == "__main__":
    main()
