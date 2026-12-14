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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def probe_accuracy(
    features: np.ndarray,
    labels: Sequence,
    *,
    groups: Sequence | None = None,
    test_size: float = 0.25,
    seed: int = 0,
    c: float = 1.0,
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

    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
    probe.fit(x[train], y[train])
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
