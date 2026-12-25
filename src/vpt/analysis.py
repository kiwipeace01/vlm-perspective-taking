"""What the answers on a balanced dataset say, with intervals.

The 95% intervals come from resampling scenes. The four versions of a scene
always stay together, because the answers to them are not independent. A model
that always says "left", for example, gets exactly two of the four right.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from vpt.geometry import OPTIONS, Axis, Frame
from vpt.questions import ARROW

DRAWS = 2000

# The answers that count as positive: right, below, behind and down.
_SECOND = {option[1] for option in OPTIONS.values()} | {"down"}


def select(records: Sequence[dict], frame: str, axis: str, wording: int = 1) -> dict:
    """The answers to one type of question, as arrays."""
    rows = [r for r in records if (r["frame"], r["axis"], r["wording"]) == (frame, axis, wording)]
    return {
        "group": np.array([r["group"] for r in rows]),
        "correct": np.array([r["correct"] for r in rows], dtype=float),
        "agree": np.array([r["congruent"] for r in rows], dtype=bool),
        "usable": np.array([r["parsed"] is not None for r in rows], dtype=bool),
        "second": np.array([r["parsed"] in _SECOND for r in rows], dtype=bool),
        "swapped": np.array([r["swapped"] for r in rows], dtype=bool),
        "lean": np.array([np.nan if r["lean"] is None else r["lean"] for r in rows], dtype=float),
        "camera": np.array([r["camera_relation"] in _SECOND for r in rows], dtype=bool),
        "observer": np.array([r["observer_relation"] in _SECOND for r in rows], dtype=bool),
        "disparity": np.array([r["disparity"] for r in rows], dtype=float),
    }


def agree(data: dict) -> float:
    """Accuracy where the image and the observer's view give the same answer."""
    return float(data["correct"][data["agree"]].mean())


def differ(data: dict) -> float:
    """Accuracy where they give opposite answers."""
    return float(data["correct"][~data["agree"]].mean())


def accuracy(data: dict) -> float:
    return float(data["correct"].mean())


def _follows(data: dict, view: str) -> float:
    same = data["usable"] & (data["second"] == data[view])
    return float(same[data["agree"]].mean() + same[~data["agree"]].mean() - 1.0)


def follows_picture(data: dict) -> float:
    """1 for a model that always answers from the image, 0 for one that never looks at it.

    On the observer questions this is agree - differ.
    """
    return _follows(data, "camera")


def follows_observer(data: dict) -> float:
    """1 for a model that always takes the observer's view, 0 for one that ignores it.

    On the observer questions this is agree + differ - 1.
    """
    return _follows(data, "observer")


def ranking_score(lean: np.ndarray, positive: np.ndarray) -> float:
    """The chance that a positive case has a higher lean than a negative one (ROC AUC).

    Unlike accuracy, this does not suffer when a model prefers one of the words.
    """
    below, above = np.sort(lean[~positive]), lean[positive]
    wins = np.searchsorted(below, above, "left") + np.searchsorted(below, above, "right")
    return float(wins.mean() / 2 / len(below))


def _leans(data: dict, view: str) -> float:
    """The ranking score for each order of the two words, averaged.

    A model that likes the word named first leans one way on half of the
    questions and the other way on the rest. In a single ranking, that would
    drown out what the picture does.
    """
    orders = data["swapped"], ~data["swapped"]
    return float(np.mean([ranking_score(data["lean"][o], data[view][o]) for o in orders]))


def leans_observer(data: dict) -> float:
    """How well the model's lean tracks the observer's answer. 0.5 is not at all."""
    return _leans(data, "observer")


def leans_picture(data: dict) -> float:
    """How well the model's lean tracks the answer in the image. 0.5 is not at all."""
    return _leans(data, "camera")


def interval(
    data: dict | Sequence[dict], statistic: Callable, draws: int = DRAWS, seed: int = 0
) -> tuple[float, float]:
    """A 95% interval for a statistic, from resampling scenes.

    Given several sets of answers about the same scenes, every draw uses the
    same scenes for all of them, so the statistic can compare them.
    """
    several = not isinstance(data, dict)
    sets = list(data) if several else [data]
    names = np.unique(np.concatenate([s["group"] for s in sets]))
    rows = [[np.flatnonzero(s["group"] == name) for name in names] for s in sets]
    sets = [{name: column for name, column in s.items() if name != "group"} for s in sets]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        drawn = rng.integers(len(names), size=len(names))
        resampled = []
        for one, index in zip(sets, rows, strict=True):
            take = np.concatenate([index[i] for i in drawn])
            resampled.append({name: column[take] for name, column in one.items()})
        values.append(statistic(*resampled))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _share(chosen: np.ndarray) -> float | None:
    return float(chosen.mean()) if len(chosen) else None


_MEASURES: dict[str, Callable] = {
    "accuracy": accuracy,
    "agree": agree,
    "differ": differ,
    "follows_picture": follows_picture,
    "follows_observer": follows_observer,
    "leans_picture": leans_picture,
    "leans_observer": leans_observer,
}


def measure(records: Sequence[dict], draws: int = DRAWS) -> list[dict]:
    """All measures for every type of question, one row per type."""
    rows = []
    kinds = [(Frame.CAMERA.value, 1), (Frame.OBSERVER.value, 1), (Frame.OBSERVER.value, 2)]
    for frame, wording in [*kinds, (ARROW, 1)]:
        for axis in Axis:
            data = select(records, frame, axis.value, wording)
            if not len(data["group"]):
                continue
            row = {"frame": frame, "axis": axis.value, "wording": wording, "n": len(data["group"])}
            usable = data["usable"]
            row["unusable"] = int((~usable).sum())
            # The second option is the one named first when a question is swapped.
            named_first = data["second"] == data["swapped"]
            row["second_share"] = _share(data["second"][usable])
            row["named_first_share"] = _share(named_first[usable])
            for name, statistic in _MEASURES.items():
                if frame == ARROW and name != "accuracy":
                    continue
                if name.startswith("leans") and np.isnan(data["lean"]).any():
                    continue
                low, high = interval(data, statistic, draws)
                row[name] = {"value": statistic(data), "low": low, "high": high}
            rows.append(row)
    return rows


def compare(
    first: Sequence[dict],
    second: Sequence[dict],
    axis: str,
    statistic: Callable = follows_observer,
    draws: int = DRAWS,
) -> dict:
    """How much higher the first model scores than the second on the observer questions."""

    def difference(a: dict, b: dict) -> float:
        return statistic(a) - statistic(b)

    pair = [select(records, Frame.OBSERVER.value, axis) for records in (first, second)]
    low, high = interval(pair, difference, draws)
    return {"value": difference(*pair), "low": low, "high": high}


def by_angle(records: Sequence[dict], axis: str, width: int = 30) -> list[dict]:
    """Accuracy on the observer questions against how far the arrow is turned from image-up.

    ``image`` is what always answering from the image would score on the same
    pictures, which is simply the share of them where the two views agree.
    """
    data = select(records, Frame.OBSERVER.value, axis)
    rows = []
    for low in range(0, 180, width):
        inside = (data["disparity"] >= low) & (data["disparity"] < low + width)
        inside |= (low + width == 180) & (data["disparity"] == 180)
        if inside.any():
            rows.append(
                {
                    "from": low,
                    "to": low + width,
                    "n": int(inside.sum()),
                    "accuracy": float(data["correct"][inside].mean()),
                    "image": float(data["agree"][inside].mean()),
                }
            )
    return rows
