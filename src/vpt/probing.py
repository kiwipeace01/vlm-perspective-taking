"""Probe cached activations for the answer in each reference frame.

For every question type (frame x axis) and every layer, two probes are fitted
on the last-token activations: one for the camera-frame relation and one for
the observer-frame relation. Accuracy is also reported on the congruent and
incongruent scenes separately.

A probe that has only picked up the camera-frame relation cannot beat chance
on the observer-frame target overall: whichever way it maps the image onto an
answer, it is right on one kind of scene and wrong on the other. A layer
really carries the observer's view only when the observer-frame probe is
accurate on both. Requires the ``probes`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vpt.geometry import Axis, Frame
from vpt.probes import out_of_fold_predictions
from vpt.questions import Item

TARGETS = {"camera": "camera_relation", "observer": "observer_relation"}


def _mean(correct: np.ndarray, mask: np.ndarray) -> float | None:
    return float(correct[mask].mean()) if mask.any() else None


def run_probes(
    items: Sequence[Item],
    item_ids: Sequence[str],
    features: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[dict]:
    """Fit the probes and return one row per question type, target and layer.

    ``features`` has shape (n_items, n_layers, hidden_size) and its rows follow
    ``item_ids``.
    """
    by_id = {item.item_id: item for item in items}
    unknown = [item_id for item_id in item_ids if item_id not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} activation rows match no item, e.g. {unknown[0]!r}")

    rows = []
    for frame in Frame:
        for axis in Axis:
            index = [
                i
                for i, item_id in enumerate(item_ids)
                if (by_id[item_id].frame, by_id[item_id].axis) == (frame.value, axis.value)
            ]
            cell = [by_id[item_ids[i]] for i in index]
            congruent = np.array([item.congruent for item in cell], dtype=bool)

            for target, attribute in TARGETS.items():
                labels = np.array([getattr(item, attribute) for item in cell])
                for layer in range(features.shape[1]):
                    predicted = out_of_fold_predictions(
                        features[index, layer], labels, n_splits=n_splits, seed=seed
                    )
                    correct = predicted == labels
                    rows.append(
                        {
                            "frame": frame.value,
                            "axis": axis.value,
                            "target": target,
                            "layer": layer,
                            "n": int(correct.size),
                            "accuracy": float(correct.mean()),
                            "accuracy_congruent": _mean(correct, congruent),
                            "accuracy_incongruent": _mean(correct, ~congruent),
                        }
                    )
    return rows


def best_layers(rows: Sequence[dict]) -> list[dict]:
    """For each question type and target, the row of the most accurate layer."""
    best: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["frame"], row["axis"], row["target"])
        if key not in best or row["accuracy"] > best[key]["accuracy"]:
            best[key] = row
    return [best[key] for key in sorted(best)]


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def markdown_summary(rows: Sequence[dict]) -> str:
    """The best layer per question type and probe target, as a markdown table."""
    lines = [
        "| frame | axis | probe target | best layer | accuracy | congruent | incongruent |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in best_layers(rows):
        lines.append(
            f"| {row['frame']} | {row['axis']} | {row['target']} | {row['layer']} "
            f"| {row['accuracy']:.2f} | {_cell(row['accuracy_congruent'])} "
            f"| {_cell(row['accuracy_incongruent'])} |"
        )
    return "\n".join(lines)
