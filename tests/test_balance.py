"""The promises that a balanced dataset makes, checked on every question."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import pytest

from vpt.dataset import generate, load
from vpt.geometry import Point, forward_offset, rightward_offset
from vpt.scenes import Scene


@pytest.fixture(scope="module")
def asked(balanced_dir):
    """Every item with its scene."""
    with (balanced_dir / "scenes.jsonl").open() as lines:
        scenes = {row["scene_id"]: Scene.from_dict(row) for row in map(json.loads, lines)}
    _, items = load(balanced_dir)
    return [(item, scenes[item.scene_id]) for item in items]


def _share_right(asked, rule, frame, axis, congruent=None):
    right = [
        rule(item, scene) == item.answer
        for item, scene in asked
        if (item.frame, item.axis) == (frame, axis) and congruent in (None, item.congruent)
    ]
    return sum(right) / len(right)


def _half(item, place, size):
    """The option that matches the half of the picture a point is in."""
    return item.options[(place.x if item.axis == "lateral" else place.y) > size / 2]


def _from_the_arrow(item, scene, place):
    """The option that matches where a point is, seen from the arrow."""
    if item.axis == "lateral":
        return item.options[rightward_offset(scene.observer, scene.heading, place) > 0]
    return item.options[forward_offset(scene.observer, scene.heading, place) < 0]


def _middle(scene, quarter=False):
    """The middle of the picture, or of the quarter that the arrow is in."""
    half = scene.size / 2
    if not quarter:
        return Point(half, half)
    return Point(*(half + math.copysign(half / 2, c - half) for c in _xy(scene.observer)))


def _xy(point):
    return point.x, point.y


def _pointing(item, scene):
    angle = math.radians(scene.heading)
    if item.axis == "lateral":
        return item.options[math.sin(angle) > 0]
    return item.options[math.cos(angle) < 0]


SHORTCUTS = {
    "always one word": lambda item, scene: item.options[0],
    "the option named first": lambda item, scene: item.options[item.swapped],
    "where the target is": lambda item, scene: _half(item, scene.target.position, scene.size),
    "where the arrow is": lambda item, scene: _half(item, scene.observer, scene.size),
    "the way the arrow points": _pointing,
    "the side the middle is on": lambda item, s: _from_the_arrow(item, s, _middle(s)),
    "the side the quarter is on": lambda item, s: _from_the_arrow(item, s, _middle(s, True)),
}


@pytest.mark.parametrize("rule", SHORTCUTS.values(), ids=SHORTCUTS.keys())
@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
@pytest.mark.parametrize("frame", ["camera", "observer"])
def test_shortcuts_are_right_exactly_half_of_the_time(asked, rule, axis, frame):
    assert _share_right(asked, rule, frame, axis) == 0.5
    assert _share_right(asked, rule, frame, axis, congruent=True) == 0.5
    assert _share_right(asked, rule, frame, axis, congruent=False) == 0.5


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_every_pair_of_answers_comes_up_equally_often(asked, axis):
    pairs = Counter(
        (item.camera_relation, item.observer_relation)
        for item, _ in asked
        if (item.frame, item.axis, item.wording) == ("observer", axis, 1)
    )
    assert len(pairs) == 4
    assert len(set(pairs.values())) == 1


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
@pytest.mark.parametrize("piece", ["the arrow", "the target"])
def test_one_piece_alone_says_nothing_about_the_observers_view(asked, axis, piece):
    # The very same arrow comes with both answers equally often, and so does the
    # very same place of the target. No rule that looks at only one can beat 50%.
    answers = defaultdict(Counter)
    for item, scene in asked:
        if (item.frame, item.axis) == ("observer", axis):
            arrow = (*_xy(scene.observer), scene.heading)
            seen = arrow if piece == "the arrow" else _xy(scene.target.position)
            answers[seen][item.answer] += 1
    assert len(answers) == 2 * 32
    assert all(len(count) == 2 and len(set(count.values())) == 1 for count in answers.values())


def test_each_version_changes_only_what_it_should(asked):
    answers = {
        (item.group, item.version, item.frame, item.axis): item.answer
        for item, _ in asked
        if item.wording == 1 and item.frame != "arrow"
    }
    for (group, version, frame, axis), answer in answers.items():
        same = answer == answers[group, "original", frame, axis]
        turned = {
            "original": (),
            "arrow-turned": ("observer",),
            "target-moved": ("camera", "observer"),
            "both": ("camera",),
        }
        assert same == (frame not in turned[version])


def test_arrow_questions_are_only_asked_when_the_answer_is_clear(asked):
    arrows = [(item, scene) for item, scene in asked if item.frame == "arrow"]
    assert 0 < len(arrows) < 2 * len({scene for _, scene in asked})
    for item, scene in arrows:
        assert item.answer == _pointing(item, scene)
        angle = math.radians(scene.heading)
        shown = math.sin(angle) if item.axis == "lateral" else math.cos(angle)
        assert abs(shown) >= math.sin(math.radians(20)) - 1e-9


def test_the_number_of_scenes_has_to_fit(tmp_path):
    with pytest.raises(ValueError, match="multiple of 16"):
        generate(tmp_path, n_scenes=20, balanced=True)
