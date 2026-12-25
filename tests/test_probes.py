from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from vpt.probes import (  # noqa: E402
    assign_folds,
    layerwise_accuracy,
    nested_predictions,
    probe_accuracy,
)


def _toy_data(n=400, d=16, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    noise = rng.normal(size=(n, d))
    signal = noise.copy()
    signal[:, 0] += 4.0 * (labels - 0.5)  # one direction carries the label
    return signal, noise, labels


def test_probe_finds_a_linear_signal():
    signal, _, labels = _toy_data()
    assert probe_accuracy(signal, labels) > 0.9


def test_probe_is_at_chance_on_noise():
    _, noise, labels = _toy_data()
    assert probe_accuracy(noise, labels) < 0.65


def test_grouped_split_runs():
    signal, _, labels = _toy_data()
    groups = np.arange(len(labels)) // 4  # four items per scene
    assert probe_accuracy(signal, labels, groups=groups) > 0.9


def test_layerwise_accuracy():
    signal, noise, labels = _toy_data()
    scores = layerwise_accuracy({"early": noise, "late": signal}, labels)
    assert set(scores) == {"early", "late"}
    assert scores["late"] > scores["early"]


def test_items_of_a_group_share_a_fold():
    groups = [f"scene-{i // 4}" for i in range(100)]
    folds = assign_folds(groups, n_splits=5)
    assert all(len(set(folds[i : i + 4])) == 1 for i in range(0, 100, 4))
    assert np.bincount(folds).tolist() == [20] * 5


def test_more_folds_than_groups_is_an_error():
    with pytest.raises(ValueError, match="cannot fill"):
        assign_folds(["a", "a", "b"], n_splits=3)


def test_the_layer_that_carries_the_signal_is_picked():
    signal, noise, labels = _toy_data()
    folds = assign_folds(np.arange(len(labels)))
    predicted, layers = nested_predictions(np.stack([noise, signal], axis=1), labels, folds)
    assert layers == [1] * 5
    assert (predicted == labels).mean() > 0.9


def test_picking_a_layer_needs_three_folds():
    signal, noise, labels = _toy_data(n=40)
    with pytest.raises(ValueError, match="three folds"):
        nested_predictions(np.stack([noise, signal], axis=1), labels, np.arange(40) % 2)
