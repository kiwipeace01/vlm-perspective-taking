"""Linear probes over cached activations.

Extracting activations is model-specific and belongs with the model adapters.
This module only needs arrays: an (n_items, d) matrix per layer and one label
per item. Requires the ``probes`` extra.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def _probe() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def probe_accuracy(
    features: np.ndarray,
    labels: Sequence,
    *,
    groups: Sequence | None = None,
    test_size: float = 0.25,
    seed: int = 0,
) -> float:
    """Held-out accuracy of a logistic-regression probe.

    Pass ``groups`` (for example scene ids) to keep every item from the same
    group on one side of the split. Several questions share one image, so a
    plain random split would let the probe see test images during training.
    """
    x = np.asarray(features)
    y = np.asarray(labels)
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(x, y, groups=np.asarray(groups)))
    else:
        train, test = train_test_split(
            np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y
        )

    probe = _probe().fit(x[train], y[train])
    return float(probe.score(x[test], y[test]))


def layerwise_accuracy(
    features_by_layer: Mapping[str, np.ndarray],
    labels: Sequence,
    **kwargs,
) -> dict[str, float]:
    """Run :func:`probe_accuracy` on each layer's features."""
    return {
        layer: probe_accuracy(features, labels, **kwargs)
        for layer, features in features_by_layer.items()
    }


def assign_folds(groups: Sequence, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """A fold number for every item. Items of the same group always share a fold."""
    names, index = np.unique(np.asarray(groups), return_inverse=True)
    if len(names) < n_splits:
        raise ValueError(f"{len(names)} groups cannot fill {n_splits} folds")
    order = np.random.default_rng(seed).permutation(len(names))
    return (order % n_splits)[index]


def out_of_fold_predictions(
    features: np.ndarray, labels: Sequence, folds: np.ndarray
) -> np.ndarray:
    """Predict every item's label with a probe that never saw its fold."""
    x, y = np.asarray(features), np.asarray(labels)
    predicted = np.empty_like(y)
    for fold in np.unique(folds):
        test = folds == fold
        predicted[test] = _probe().fit(x[~test], y[~test]).predict(x[test])
    return predicted


def nested_predictions(
    features: np.ndarray, labels: Sequence, folds: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """The same with several layers, and the layer picked without looking at the test fold.

    ``features`` has shape (n_items, n_layers, d). For every test fold, each
    layer is tried on one of the other folds after training on the rest. The
    best layer is then fitted on everything but the test fold. Quoting the
    best layer of a plain run instead would be too optimistic: with this many
    layers, one of them does well by luck.

    Returns the predictions and the layer picked for each fold.
    """
    x, y = np.asarray(features), np.asarray(labels)
    names = np.unique(folds)
    if len(names) < 3:
        raise ValueError("picking a layer needs at least three folds")
    predicted, picked = np.empty_like(y), []
    for position, fold in enumerate(names):
        test, trial = folds == fold, folds == names[(position + 1) % len(names)]
        train = ~test & ~trial
        scores = [
            _probe().fit(x[train, layer], y[train]).score(x[trial, layer], y[trial])
            for layer in range(x.shape[1])
        ]
        best = int(np.argmax(scores))
        predicted[test] = _probe().fit(x[~test, best], y[~test]).predict(x[test, best])
        picked.append(best)
    return predicted, picked
