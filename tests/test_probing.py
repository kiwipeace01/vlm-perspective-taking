from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from vpt import probing  # noqa: E402
from vpt.dataset import load  # noqa: E402
from vpt.geometry import Axis, heading_vector, pointing  # noqa: E402
from vpt.probing import best_readout, run_probes  # noqa: E402
from vpt.scenes import Scene  # noqa: E402

NOISE, CAMERA, OBSERVER, ARROW = 0, 1, 2, 3  # what each synthetic layer carries
SECOND = {"right", "below", "behind"}


def _sign(relation):
    return 1.0 if relation in SECOND else -1.0


@pytest.fixture(scope="module")
def asked(balanced_dir):
    """The camera and observer questions, in the wording that is probed."""
    _, items = load(balanced_dir)
    return [item for item in items if item.frame != "arrow" and item.wording == 1]


@pytest.fixture(scope="module")
def features(asked):
    """Synthetic activations with a known structure.

    Layer 0 is noise. The others carry the camera relation, the observer
    relation and the direction of the arrow.
    """
    x = np.random.default_rng(0).normal(size=(len(asked), 4, 12)).astype(np.float32)
    for row, item in enumerate(asked):
        x[row, CAMERA, 0] += 4.0 * _sign(item.camera_relation)
        x[row, OBSERVER, 0] += 4.0 * _sign(item.observer_relation)
        x[row, ARROW, 0] += {"left": -4.0, "right": 4.0}.get(
            pointing(Axis.LATERAL, item.heading), 0.0
        )
        x[row, ARROW, 1] += {"up": -4.0, "down": 4.0}.get(
            pointing(Axis.SAGITTAL, item.heading), 0.0
        )
    return x


def _ids(asked):
    return [item.item_id for item in asked]


def _answers(asked, answer, lean):
    """Records of a model that gives ``answer(item)`` and leans by ``lean(item)``."""
    return [
        {
            "item_id": item.item_id,
            "correct": answer(item) == item.answer,
            "lean": lean(item),
        }
        for item in asked
    ]


def _read_out(asked, features, records=None, repeats=2):
    """The readout with fewer repeats than usual, and without extra processes."""
    ids = _ids(asked)
    return best_readout(asked, ids, features, records, repeats=repeats, n_jobs=1)


def _find(rows, frame, axis, target, **more):
    wanted = {"frame": frame, "axis": axis, "target": target, **more}
    (match,) = [row for row in rows if wanted.items() <= row.items()]
    return match


@pytest.fixture(scope="module")
def every_layer(asked, features):
    return run_probes(asked, _ids(asked), features)


def test_one_row_per_question_type_target_and_layer(every_layer, balanced_dir):
    assert len(every_layer) == 4 * 4 * 4
    images = {row["n"] for row in every_layer if not row["target"].startswith("arrow")}
    assert images == {4 * load(balanced_dir)[0]["n_scenes"]}


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_each_target_is_found_in_the_layer_that_carries_it(every_layer, axis):
    carried = {
        "camera": CAMERA,
        "observer": OBSERVER,
        "arrow-lateral": ARROW,
        "arrow-sagittal": ARROW,
    }
    for target, layer in carried.items():
        row = _find(every_layer, "observer", axis, target, layer=layer)
        assert row["accuracy"] > 0.9
        assert row["accuracy_congruent"] > 0.9
        assert row["accuracy_incongruent"] > 0.9
        assert _find(every_layer, "observer", axis, target, layer=NOISE)["accuracy"] < 0.7


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_the_picture_alone_does_not_give_the_observer_answer(every_layer, axis):
    # The camera relation is right where the two views agree and wrong where
    # they differ, so it cannot lift the observer probe above chance.
    assert _find(every_layer, "observer", axis, "observer", layer=CAMERA)["accuracy"] < 0.7


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_exact_positions_and_directions_do_not_give_it_either(asked, balanced_dir, axis):
    # A linear probe cannot put the pieces together. If it finds the observer's
    # answer in a model, then the model has done that.
    with (balanced_dir / "scenes.jsonl").open() as lines:
        scenes = {row["scene_id"]: Scene.from_dict(row) for row in map(json.loads, lines)}
    pieces = []
    for item in asked:
        scene = scenes[item.scene_id]
        target, arrow = scene.target.position, scene.observer
        across, up = heading_vector(scene.heading)
        pieces.append([target.x, target.y, arrow.x, arrow.y, 200 * across, 200 * up])
    rows = run_probes(asked, _ids(asked), np.array(pieces, dtype=np.float32)[:, None])
    assert _find(rows, "observer", axis, "camera")["accuracy"] > 0.95
    assert _find(rows, "observer", axis, "arrow-sagittal")["accuracy"] > 0.95
    assert _find(rows, "observer", axis, "observer")["accuracy"] == pytest.approx(0.5, abs=0.02)


def test_the_layer_is_picked_inside_the_training_folds(asked, features):
    rows = _read_out(asked, features)
    assert len(rows) == 4 * 4
    row = _find(rows, "observer", "lateral", "observer")
    assert row["layers"] == [OBSERVER] * 5 * 2
    assert row["accuracy"]["low"] > 0.9
    assert "comparison" not in row  # needs the model's own answers


def test_nothing_is_found_in_noise(asked):
    # 30 useless layers: the best one of a plain run looks better than it is.
    noise = np.random.default_rng(1).normal(size=(len(asked), 30, 12)).astype(np.float32)
    for row in _read_out(asked, noise, repeats=1):
        assert row["accuracy"]["value"] < 0.65


def test_the_result_is_the_average_of_the_repeats(asked):
    noise = np.random.default_rng(4).normal(size=(len(asked), 3, 12)).astype(np.float32)
    ids = _ids(asked)
    single = [best_readout(asked, ids, noise, repeats=1, seed=s, n_jobs=1) for s in (5, 6, 7)]
    together = best_readout(asked, ids, noise, repeats=3, seed=5, n_jobs=1)
    for row, *parts in zip(together, *single, strict=True):
        scores = [part["accuracy"]["value"] for part in parts]
        assert row["accuracy"]["value"] == pytest.approx(np.mean(scores))
        assert row["splits"] == pytest.approx([min(scores), max(scores)])
    assert any(row["splits"][0] < row["splits"][1] for row in together)


def test_answers_dealt_out_at_random_are_not_found(asked, features):
    ids, picked = _ids(asked), features[:, [NOISE, OBSERVER]]
    rows = best_readout(asked, ids, picked, repeats=1, shuffles=8, n_jobs=1)
    row = _find(rows, "observer", "lateral", "observer")
    low, high = row["by_luck"]
    assert row["accuracy"]["value"] > 0.9
    assert 0.25 < low < 0.5 < high < 0.75
    assert sum("by_luck" in row for row in rows) == 1  # only for the main result


def test_dealing_out_the_answers_keeps_the_versions_of_a_scene_together(asked):
    cell = probing._Cell(
        [item for item in asked if (item.frame, item.axis) == ("observer", "lateral")],
        np.zeros((len(asked) // 4, 1, 1)),
        "observer",
    )
    dealt = probing._dealt_anew(cell, np.random.default_rng(0))
    same = dealt == cell.labels
    kept = {
        group: {bool(s) for s, g in zip(same, cell.groups, strict=True) if g == group}
        for group in set(cell.groups)
    }
    assert all(len(values) == 1 for values in kept.values())  # a scene is swapped or it is not
    assert 0.2 < same.mean() < 0.8
    assert (dealt == dealt[0]).mean() == 0.5


def test_extra_processes_change_nothing(asked, features):
    ids, picked = _ids(asked), features[:, [NOISE, OBSERVER]]
    alone = best_readout(asked, ids, picked, repeats=2, n_jobs=1)
    assert best_readout(asked, ids, picked, repeats=2, n_jobs=2) == alone


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_reading_back_a_right_answer_is_no_gain(asked, features, axis):
    right = _answers(asked, lambda i: i.answer, lambda i: 3.0 * _sign(i.answer))
    row = _find(_read_out(asked, features, right), "observer", axis, "observer")
    assert row["accuracy"]["value"] > 0.9
    assert abs(row["gain_over_answer"]["value"]) < 0.1
    assert row["model_wrong"] is None  # it never was


def test_the_order_of_the_words_does_not_hide_the_answer(asked, features):
    def lean(item):
        return 0.2 * _sign(item.answer) + (5.0 if item.swapped else -5.0)

    leaning = _answers(asked, lambda i: i.options[0], lean)
    row = _find(_read_out(asked, features, leaning), "observer", "lateral", "observer")
    assert row["comparison"]["value"] > 0.9
    assert abs(row["gain_over_answer"]["value"]) < 0.1


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_what_the_model_does_not_say_is_a_gain(asked, features, axis, monkeypatch):
    monkeypatch.setattr(probing, "FEWEST", 10)
    rng = np.random.default_rng(2)
    guesses = {item.item_id: item.options[rng.integers(2)] for item in asked}
    guessing = _answers(asked, lambda i: guesses[i.item_id], lambda i: _sign(guesses[i.item_id]))
    row = _find(_read_out(asked, features, guessing), "observer", axis, "observer")
    assert row["gain_over_answer"]["low"] > 0.25
    assert row["model_right"]["low"] > 0.8
    assert row["model_wrong"]["low"] > 0.8


def test_turning_a_wrong_answer_around_is_no_gain(asked, monkeypatch):
    # A model that sees the observer's side and always says the opposite. The
    # probe does well where the model was wrong, but only by inverting it.
    x = np.random.default_rng(3).normal(size=(len(asked), 2, 12)).astype(np.float32)
    x[:, 1, 0] += [4.0 * _sign(item.observer_relation) for item in asked]
    wrong = _answers(asked, lambda i: "the other one", lambda i: -3.0 * _sign(i.answer))
    row = _find(_read_out(asked, x, wrong), "observer", "lateral", "observer")
    assert row["model_wrong"]["value"] > 0.9
    assert abs(row["gain_over_answer"]["value"]) < 0.1


def test_activations_for_unknown_items_are_rejected(asked):
    with pytest.raises(ValueError, match="match no item"):
        run_probes(asked, ["not-an-item"], np.zeros((1, 1, 4), dtype=np.float32))
