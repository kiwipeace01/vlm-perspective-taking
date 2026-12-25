from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tiny_vlm import HIDDEN_SIZE, N_LAYERS  # noqa: E402
from vpt.activations import extract, load_activations  # noqa: E402
from vpt.dataset import generate, iter_images, iter_with_images, load  # noqa: E402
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
    assert all(isinstance(record["lean"], float) for record in results["records"])
    assert results["run"]["device"] == model.device


def test_reading_the_image_once_changes_nothing(model, balanced_dir):
    _, items = load(balanced_dir)
    for image, group in list(iter_images(balanced_dir, items))[:3]:
        assert len(group) >= 6
        for item, reply in zip(group, model.reply(image, group, activations=True), strict=True):
            assert reply.text == model.answer(image, item)
            assert np.allclose(reply.activations, model.hidden_states(image, item), atol=1e-3)


def test_an_untrained_copy_has_the_same_shape_but_other_weights(model, tiny_vlm, first_item):
    item, image = first_item
    states = model.hidden_states(image, item)
    untrained, again = (build_model(f"untrained:{tiny_vlm}") for _ in range(2))
    assert untrained.name == f"untrained:{tiny_vlm}"
    assert untrained.describe()["dtype"] == "float32"
    assert untrained.hidden_states(image, item).shape == states.shape
    assert not np.allclose(untrained.hidden_states(image, item), states)
    assert np.array_equal(untrained.hidden_states(image, item), again.hidden_states(image, item))


def test_a_prompt_that_marks_the_image_differently_is_rejected(model, monkeypatch):
    monkeypatch.setattr(model, "_prompt", lambda question: f"[IMG] {question}")
    with pytest.raises(ValueError, match="does not mark the image with <image>"):
        model._after_image("Is it on your left or on your right?")


def test_the_lean_compares_the_two_options(model):
    torch = pytest.importorskip("torch")
    tokenizer = model._processor.tokenizer
    logits = torch.zeros(len(tokenizer))
    assert model._lean(logits, ("left", "right")) == pytest.approx(0.0)
    logits[tokenizer.convert_tokens_to_ids("right")] = 2.0
    assert model._lean(logits, ("left", "right")) == pytest.approx(2.0)
    assert model._lean(logits, ("right", "left")) == pytest.approx(-2.0)


def test_activations_come_from_the_same_pass_as_the_answers(model, tmp_path):
    data, saved = tmp_path / "data", tmp_path / "activations.npz"
    generate(data, n_scenes=3, seed=0)
    evaluate(model, data, activations=saved)
    item_ids, features = load_activations(saved)
    same_ids, same = extract(model, data)
    assert item_ids == same_ids
    assert np.allclose(features, same, atol=1e-2)
