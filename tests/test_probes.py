from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from vpt.probes import layerwise_accuracy, probe_accuracy  # noqa: E402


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
