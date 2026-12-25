from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from vpt.activations import (  # noqa: E402
    extract,
    load_activations,
    save_activations,
    to_half,
)
from vpt.dataset import load  # noqa: E402
from vpt.models import build_model  # noqa: E402
from vpt.models.base import Model  # noqa: E402

N_LAYERS, HIDDEN_SIZE = 3, 8


class CountingModel(Model):
    """Returns a different constant block of activations for each call."""

    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def answer(self, image, item) -> str:
        return item.answer

    def hidden_states(self, image, item):
        self.calls += 1
        return np.full((N_LAYERS, HIDDEN_SIZE), self.calls, dtype=np.float32)


def test_extract_stacks_one_block_per_item(dataset_dir):
    _, items = load(dataset_dir)
    item_ids, features = extract(CountingModel(), dataset_dir)

    assert item_ids == [item.item_id for item in items]
    assert features.shape == (len(items), N_LAYERS, HIDDEN_SIZE)
    assert features.dtype == np.float32
    assert features[0, 0, 0] == 1.0
    assert features[-1, 0, 0] == len(items)


def test_only_the_questions_that_probes_look_at_are_kept(balanced_dir):
    meta, items = load(balanced_dir)
    item_ids, _ = extract(CountingModel(), balanced_dir)
    kept = [item for item in items if item.item_id in set(item_ids)]
    assert len(item_ids) == len(kept) == 4 * 4 * meta["n_scenes"]  # versions x types of question
    assert {(item.frame, item.wording) for item in kept} == {("camera", 1), ("observer", 1)}


@pytest.mark.parametrize("precision", [np.float16, np.float32])
def test_save_and_load_round_trip(tmp_path, precision):
    item_ids = ["a", "b", "c"]
    features = np.arange(3 * N_LAYERS * HIDDEN_SIZE, dtype=precision).reshape(3, N_LAYERS, -1)

    path = save_activations(tmp_path / "nested" / "run-0.5", item_ids, features)
    assert path.name == "run-0.5.npz"

    loaded_ids, loaded = load_activations(path)
    assert loaded_ids == item_ids
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, features)


def test_baselines_have_no_activations(dataset_dir):
    with pytest.raises(NotImplementedError):
        extract(build_model("oracle"), dataset_dir)


def test_numbers_too_large_for_half_precision_are_rejected():
    with pytest.raises(ValueError, match="half precision"):
        to_half(np.full((1, 1, 2), 1e5, dtype=np.float32))
