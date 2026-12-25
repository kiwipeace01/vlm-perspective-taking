from __future__ import annotations

import random

from vpt.geometry import Point
from vpt.questions import ARROW, OBSERVER_NAME, Item, build_items
from vpt.scenes import Placed, Scene, Shape, sample_scene


def _scene(heading: float) -> Scene:
    # The target is right of the observer and above it in the image.
    return Scene(
        size=448,
        observer=Point(200.0, 200.0),
        heading=heading,
        target=Placed(Shape("circle", "red"), Point(300.0, 100.0)),
    )


def _answers(scene: Scene) -> dict[tuple[str, str], str]:
    return {(i.frame, i.axis): i.answer for i in build_items("s", "s.png", scene)}


def test_four_items_per_scene():
    items = build_items("scene_00001", "images/scene_00001.png", _scene(0.0))
    assert {(i.frame, i.axis) for i in items} == {
        ("camera", "lateral"),
        ("camera", "sagittal"),
        ("observer", "lateral"),
        ("observer", "sagittal"),
    }
    assert len({i.item_id for i in items}) == 4
    for item in items:
        assert item.answer in item.options
        assert "red circle" in item.question
        assert OBSERVER_NAME in item.question


def test_frames_agree_when_the_observer_faces_up():
    answers = _answers(_scene(0.0))
    assert answers["camera", "lateral"] == answers["observer", "lateral"] == "right"
    assert answers["camera", "sagittal"] == "above"
    assert answers["observer", "sagittal"] == "front"
    assert all(i.congruent for i in build_items("s", "s.png", _scene(0.0)))


def test_frames_disagree_when_the_observer_faces_down():
    answers = _answers(_scene(180.0))
    assert answers["camera", "lateral"] == "right"
    assert answers["observer", "lateral"] == "left"
    assert answers["camera", "sagittal"] == "above"
    assert answers["observer", "sagittal"] == "behind"
    assert not any(i.congruent for i in build_items("s", "s.png", _scene(180.0)))


def test_mirroring_flips_left_right_only():
    rng = random.Random(3)
    flipped = {"left": "right", "right": "left"}
    for _ in range(200):
        scene = sample_scene(rng)
        original = build_items("s", "s.png", scene)
        mirrored = build_items("s", "s.png", scene.mirrored())
        for before, after in zip(original, mirrored, strict=True):
            assert (before.frame, before.axis) == (after.frame, after.axis)
            if before.axis == "lateral":
                assert after.answer == flipped[before.answer]
            else:
                assert after.answer == before.answer
            assert after.congruent == before.congruent


def test_item_round_trips_through_dict():
    for item in build_items("s", "s.png", _scene(135.0)):
        assert Item.from_dict(item.to_dict()) == item


def test_control_questions():
    items = build_items("s", "s.png", _scene(135.0), controls=True)
    assert len({item.item_id for item in items}) == len(items) == 8
    arrows = {item.axis: item for item in items if item.frame == ARROW}
    assert arrows["lateral"].answer == "right"
    assert arrows["sagittal"].answer == "down"

    first = {item.axis: item for item in items if item.frame == "observer" and item.wording == 1}
    other = {item.axis: item for item in items if item.wording == 2}
    for axis in ("lateral", "sagittal"):
        assert other[axis].question != first[axis].question
        assert other[axis].options == first[axis].options
        assert other[axis].answer == first[axis].answer


def test_no_arrow_question_when_the_answer_is_unclear():
    items = build_items("s", "s.png", _scene(5.0), controls=True)
    assert [item.axis for item in items if item.frame == ARROW] == ["sagittal"]


def test_swapping_only_changes_the_order_of_the_options():
    plain = build_items("s", "s.png", _scene(135.0), controls=True)
    swapped = build_items("s", "s.png", _scene(135.0), controls=True, swapped=True)
    for one, other in zip(plain, swapped, strict=True):
        first, second = one.options
        assert one.question.endswith(f"Answer with one word: {first} or {second}.")
        assert other.question.endswith(f"Answer with one word: {second} or {first}.")
        assert one.question.index(first) < one.question.index(second)
        assert other.question.index(second) < other.question.index(first)
        assert (other.options, other.answer) == (one.options, one.answer)
