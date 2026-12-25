"""Probe cached activations for what can be read out of them.

For every type of question (frame x axis) and every layer, linear probes on the
last-token activations look for four things: the target's relation in the
image, its relation from the observer's point of view, and which way the arrow
points, sideways and up or down.

A probe that has only picked up the image relation cannot beat chance on the
observer's. If it answers as in the image, it is right only where the two
views agree. If it always answers the opposite, it is right only where they
differ. A layer carries the observer's view only when the probe for it is
accurate on both kinds of scene.

A probe shows what can be read out of the activations. It does not show that
the model uses it. Requires the ``probes`` extra.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from joblib import Parallel, delayed

from vpt import analysis
from vpt.geometry import Axis, Frame, pointing
from vpt.probes import assign_folds, nested_predictions, out_of_fold_predictions
from vpt.questions import Item

TARGETS: dict[str, Callable[[Item], str | None]] = {
    "camera": lambda item: item.camera_relation,
    "observer": lambda item: item.observer_relation,
    "arrow-lateral": lambda item: pointing(Axis.LATERAL, item.heading),
    "arrow-sagittal": lambda item: pointing(Axis.SAGITTAL, item.heading),
}
FEWEST = 40  # do not split results further than this many items


class _Cell:
    """The items of one type of question that have a label for one target."""

    def __init__(self, items: Sequence[Item], features: np.ndarray, target: str) -> None:
        labels = [TARGETS[target](item) for item in items]
        kept = [i for i, label in enumerate(labels) if label is not None]
        self.items = [items[i] for i in kept]
        self.features = features[kept]
        self.labels = np.array([labels[i] for i in kept])
        self.groups = [item.group for item in self.items]
        self.agree = np.array([item.congruent for item in self.items], dtype=bool)

    def scored(self, *predictions: np.ndarray) -> dict:
        """Predictions in the form that :mod:`vpt.analysis` works with.

        Given several, an item counts with the share of them that is right.
        """
        return {
            "group": np.array(self.groups),
            "correct": np.mean([predicted == self.labels for predicted in predictions], axis=0),
            "agree": self.agree,
        }


def _cells(items: Sequence[Item], item_ids: Sequence[str], features: np.ndarray):
    """Every type of question and target with its data."""
    by_id = {item.item_id: item for item in items}
    unknown = [item_id for item_id in item_ids if item_id not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} activation rows match no item, e.g. {unknown[0]!r}")
    asked = [by_id[item_id] for item_id in item_ids]
    for frame in Frame:
        for axis in Axis:
            rows = [i for i, item in enumerate(asked) if (item.frame, item.axis) == (frame, axis)]
            for target in TARGETS:
                cell = _Cell([asked[i] for i in rows], features[rows], target)
                yield {"frame": frame.value, "axis": axis.value, "target": target}, cell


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
    ``item_ids``. Versions of the same scene are never split between training
    and testing. Meant for looking at all layers. To quote one number, use
    :func:`best_readout`.
    """
    rows = []
    for name, cell in _cells(items, item_ids, features):
        folds = assign_folds(cell.groups, n_splits, seed)
        for layer in range(features.shape[1]):
            data = cell.scored(out_of_fold_predictions(cell.features[:, layer], cell.labels, folds))
            rows.append(
                {
                    **name,
                    "layer": layer,
                    "n": len(cell.items),
                    "accuracy": analysis.accuracy(data),
                    "accuracy_congruent": analysis.agree(data),
                    "accuracy_incongruent": analysis.differ(data),
                }
            )
    return rows


def _with_interval(data: dict | Sequence[dict], statistic: Callable) -> dict:
    value = statistic(data) if isinstance(data, dict) else statistic(*data)
    low, high = analysis.interval(data, statistic)
    return {"value": value, "low": low, "high": high}


def _gain(probe: dict, other: dict) -> float:
    return analysis.accuracy(probe) - analysis.accuracy(other)


def _balanced(data: dict) -> float:
    """Accuracy averaged over the two possible labels."""
    positive = data["positive"]
    return float((data["correct"][positive].mean() + data["correct"][~positive].mean()) / 2)


def best_readout(
    items: Sequence[Item],
    item_ids: Sequence[str],
    features: np.ndarray,
    records: Sequence[dict] | None = None,
    *,
    n_splits: int = 5,
    repeats: int = 10,
    shuffles: int = 0,
    seed: int = 0,
    n_jobs: int = -1,
) -> list[dict]:
    """How well each target can be read out, with the layer picked fairly.

    Everything is averaged over ``repeats`` ways of dividing the scenes into
    folds, because a single one can be off by several points. ``splits`` holds
    the lowest and the highest of them. The intervals only cover the choice of
    scenes.

    ``records`` are the model's own answers from :func:`vpt.evaluate.evaluate`.
    With them, the observer probe is compared with one that only gets the
    model's lean, which of the two words was named first, the target's side in
    the image, and the first two multiplied by the third. What the observer
    probe scores beyond that is not just the model's own answer read back. The
    accuracy is also split by whether the model was right.
    That split means little by itself. A probe that has only learned to turn a
    mostly wrong answer around does well exactly where the model was wrong.

    ``shuffles`` adds a control for the main result, the observer's left and
    right. The probe is fitted that many times to answers that were dealt out
    to the scenes at random, and ``by_luck`` holds its lowest and its highest
    score. This takes much longer than all the rest.
    """
    answers = {record["item_id"]: record for record in records or ()}
    rows, on_camera_questions = [], {}
    parallel = Parallel(n_jobs=n_jobs)
    for name, cell in _cells(items, item_ids, features):
        splits = [assign_folds(cell.groups, n_splits, seed + i) for i in range(repeats)]
        found = parallel(
            delayed(nested_predictions)(cell.features, cell.labels, folds) for folds in splits
        )
        predictions = [predicted for predicted, _ in found]
        data = cell.scored(*predictions)
        single = [analysis.accuracy(cell.scored(predicted)) for predicted in predictions]
        row = {
            **name,
            "n": len(cell.items),
            "layers": sorted(layer for _, picked in found for layer in picked),
            "splits": [min(single), max(single)],
        }
        for measure in (analysis.accuracy, analysis.agree, analysis.differ):
            row[measure.__name__] = _with_interval(data, measure)

        if name["target"] == "observer":
            if name["frame"] == Frame.CAMERA.value:
                on_camera_questions[name["axis"]] = data
            else:
                other = on_camera_questions[name["axis"]]
                row["gain_over_camera_question"] = _with_interval([data, other], _gain)
                if shuffles and name["axis"] == Axis.LATERAL.value:
                    row["by_luck"] = _by_luck(cell, splits, shuffles, seed, parallel)
                if answers:
                    row |= _against_answers(cell, data, splits, answers)
        rows.append(row)
    return rows


def _dealt_anew(cell: _Cell, rng: np.random.Generator) -> np.ndarray:
    """Labels that say nothing: every scene gets the answers of a random other one.

    The versions of a scene stay as they are to each other. Where turning the
    arrow swapped the answer, it still does.
    """
    _, first, scene = np.unique(cell.groups, return_index=True, return_inverse=True)
    one, two = np.unique(cell.labels)
    sign = np.where(cell.labels == one, 1, -1)
    pattern = sign * sign[first][scene]
    return np.where(pattern * rng.permutation(sign[first])[scene] > 0, one, two)


def _by_luck(
    cell: _Cell, splits: Sequence[np.ndarray], shuffles: int, seed: int, parallel: Parallel
) -> list[float]:
    """The lowest and the highest score of the same probes when there is nothing to find."""
    rng = np.random.default_rng(seed + 11)
    dealt = [_dealt_anew(cell, rng) for _ in range(shuffles)]
    found = parallel(
        delayed(nested_predictions)(cell.features, labels, folds)
        for labels in dealt
        for folds in splits
    )
    scores = [
        np.mean([predicted == labels for predicted, _ in found[start : start + len(splits)]])
        for start, labels in zip(range(0, len(found), len(splits)), dealt, strict=True)
    ]
    return [float(min(scores)), float(max(scores))]


def _against_answers(cell: _Cell, data: dict, splits: Sequence[np.ndarray], answers: dict) -> dict:
    own = [answers[item.item_id] for item in cell.items]
    relations = np.array([item.camera_relation for item in cell.items])
    side = np.where(relations == relations[0], 1.0, -1.0)
    order = np.where([item.swapped for item in cell.items], 1.0, -1.0)
    row = {}
    if all(answer["lean"] is not None for answer in own):
        lean = np.array([answer["lean"] for answer in own])
        simple = np.stack([lean, order, side, lean * side, order * side], axis=1)
        compared = cell.scored(
            *(out_of_fold_predictions(simple, cell.labels, folds) for folds in splits)
        )
        row["comparison"] = _with_interval(compared, analysis.accuracy)
        row["gain_over_answer"] = _with_interval([data, compared], _gain)

    data = {**data, "positive": cell.labels == cell.labels[0]}
    right = np.array([answer["correct"] for answer in own], dtype=bool)
    for name, chosen in (("model_right", right), ("model_wrong", ~right)):
        part = {key: column[chosen] for key, column in data.items()}
        smallest = min(part["positive"].sum(), (~part["positive"]).sum())
        row[name] = _with_interval(part, _balanced) if smallest >= FEWEST else None
    return row
