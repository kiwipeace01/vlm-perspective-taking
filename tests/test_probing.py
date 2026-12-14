from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from vpt.dataset import load  # noqa: E402
from vpt.probing import best_layers, markdown_summary, run_probes  # noqa: E402

NOISE, CAMERA, OBSERVER = 0, 1, 2  # what each synthetic layer encodes
SIGN = {"left": -1.0, "right": 1.0, "above": -1.0, "below": 1.0, "front": -1.0, "behind": 1.0}


@pytest.fixture(scope="module")
def probe_rows(dataset_dir):
    """Probe results on synthetic activations with a known structure.

    Layer 0 is noise, layer 1 carries the camera-frame relation and layer 2
    carries the observer-frame relation, each along one direction.
    """
    _, items = load(dataset_dir)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(len(items), 3, 12)).astype(np.float32)
    for row, item in enumerate(items):
        features[row, CAMERA, 0] += 4.0 * SIGN[item.camera_relation]
        features[row, OBSERVER, 0] += 4.0 * SIGN[item.observer_relation]
    return run_probes(items, [item.item_id for item in items], features)


def _row(rows, frame, axis, target, layer):
    (match,) = [
        r
        for r in rows
        if (r["frame"], r["axis"], r["target"], r["layer"]) == (frame, axis, target, layer)
    ]
    return match


def test_one_row_per_question_type_target_and_layer(probe_rows, dataset_dir):
    meta, _ = load(dataset_dir)
    assert len(probe_rows) == 4 * 2 * 3
    assert {row["n"] for row in probe_rows} == {meta["n_scenes"]}


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_each_relation_is_found_in_the_layer_that_carries_it(probe_rows, axis):
    assert _row(probe_rows, "observer", axis, "camera", CAMERA)["accuracy"] > 0.9
    observer = _row(probe_rows, "observer", axis, "observer", OBSERVER)
    assert observer["accuracy"] > 0.9
    assert observer["accuracy_congruent"] > 0.9
    assert observer["accuracy_incongruent"] > 0.9


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_noise_is_at_chance(probe_rows, axis):
    for target in ("camera", "observer"):
        assert _row(probe_rows, "observer", axis, target, NOISE)["accuracy"] < 0.7


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_camera_information_alone_does_not_give_the_observer_answer(probe_rows, axis):
    # The image-frame relation is right for congruent scenes and wrong for
    # incongruent ones, so it cannot lift the observer probe above chance.
    assert _row(probe_rows, "observer", axis, "observer", CAMERA)["accuracy"] < 0.7


def test_best_layers_and_summary(probe_rows):
    best = {(r["frame"], r["axis"], r["target"]): r["layer"] for r in best_layers(probe_rows)}
    assert len(best) == 8
    assert best["observer", "lateral", "observer"] == OBSERVER
    assert best["observer", "lateral", "camera"] == CAMERA

    lines = markdown_summary(probe_rows).splitlines()
    assert lines[0].startswith("| frame | axis | probe target | best layer |")
    assert len(lines) == 2 + 8


def test_activations_for_unknown_items_are_rejected(dataset_dir):
    _, items = load(dataset_dir)
    with pytest.raises(ValueError, match="match no item"):
        run_probes(items, ["not-an-item"], np.zeros((1, 1, 4), dtype=np.float32))
