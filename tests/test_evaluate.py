from __future__ import annotations

import json

import pytest

from vpt.evaluate import evaluate, save_results
from vpt.models import build_model


def test_oracle_is_perfect(dataset_dir):
    results = evaluate(build_model("oracle"), dataset_dir)
    assert results["model"] == "oracle"
    assert all(cell["accuracy"] == 1.0 for cell in results["summary"])
    assert all(cell["invalid"] == 0 for cell in results["summary"])


def test_camera_frame_baseline_fails_only_incongruent_observer_items(dataset_dir):
    results = evaluate(build_model("camera-frame"), dataset_dir)
    for cell in results["summary"]:
        wrong = cell["frame"] == "observer" and not cell["congruent"]
        assert cell["accuracy"] == (0.0 if wrong else 1.0)


def test_random_baseline_is_near_chance(dataset_dir):
    results = evaluate(build_model("random"), dataset_dir)
    correct = sum(record["correct"] for record in results["records"])
    assert 0.4 <= correct / len(results["records"]) <= 0.6


def test_results_round_trip(dataset_dir, tmp_path):
    results = evaluate(build_model("oracle"), dataset_dir)
    path = tmp_path / "nested" / "oracle.json"
    save_results(results, path)
    assert json.loads(path.read_text()) == results


def test_unknown_model_spec():
    with pytest.raises(ValueError):
        build_model("no-such-model")


def test_hf_adapter_is_a_stub():
    with pytest.raises(NotImplementedError):
        build_model("hf:some/model")
