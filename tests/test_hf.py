from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tiny_vlm import HIDDEN_SIZE, N_LAYERS  # noqa: E402
from vpt.dataset import generate, iter_with_images, load  # noqa: E402
from vpt.evaluate import evaluate  # noqa: E402
from vpt.models import build_model  # noqa: E402


@pytest.fixture(scope="module")
def model(tiny_vlm):
    return build_model(f"hf:{tiny_vlm}")


@pytest.fixture(scope="module")
def first_item(dataset_dir):
    _, items = load(dataset_dir)
    return next(iter_with_images(dataset_dir, items))


def test_model_is_named_after_its_id(model, tiny_vlm):
    assert model.name == str(tiny_vlm)


def test_answer_is_text_and_repeatable(model, first_item):
    item, image = first_item
    first = model.answer(image, item)
    assert isinstance(first, str)
    assert model.answer(image, item) == first


def test_hidden_states_cover_the_embeddings_and_every_layer(model, first_item):
    item, image = first_item
    states = model.hidden_states(image, item)
    assert states.shape == (N_LAYERS + 1, HIDDEN_SIZE)
    assert states.dtype == np.float32
    assert np.isfinite(states).all()
    assert np.array_equal(states, model.hidden_states(image, item))


def test_hidden_states_depend_on_the_question(model, dataset_dir):
    _, items = load(dataset_dir)
    (camera, image), (observer, _) = list(iter_with_images(dataset_dir, items))[:2]
    assert camera.question != observer.question
    assert not np.allclose(model.hidden_states(image, camera), model.hidden_states(image, observer))


def test_evaluate_runs_end_to_end(model, tmp_path):
    generate(tmp_path, n_scenes=3, seed=0)
    results = evaluate(model, tmp_path)
    assert len(results["records"]) == 12
    assert all(isinstance(record["response"], str) for record in results["records"])
