from __future__ import annotations

import math
import random
from itertools import product

import pytest

from vpt.geometry import turn_heading
from vpt.scenes import BALANCED, Scene, SceneConfig, is_unambiguous, sample_scene


def _positions(scene: Scene):
    return [scene.observer, scene.target.position, *(d.position for d in scene.distractors)]


@pytest.mark.parametrize("n_distractors", [0, 1, 2])
def test_sampled_scenes_respect_the_config(n_distractors):
    cfg = SceneConfig(n_distractors=n_distractors)
    rng = random.Random(0)
    for _ in range(200):
        scene = sample_scene(rng, cfg)
        points = _positions(scene)
        assert len(points) == 2 + n_distractors

        for p in points:
            assert cfg.border <= p.x <= cfg.size - cfg.border
            assert cfg.border <= p.y <= cfg.size - cfg.border
        for i, p in enumerate(points):
            for q in points[i + 1 :]:
                assert math.hypot(p.x - q.x, p.y - q.y) >= cfg.min_distance

        assert 0.0 <= scene.heading < 360.0
        assert is_unambiguous(scene.observer, scene.heading, scene.target.position, cfg.min_gap)


def test_distractors_cannot_be_confused_with_the_target():
    rng = random.Random(1)
    for _ in range(200):
        scene = sample_scene(rng, SceneConfig(n_distractors=3))
        labels = [d.shape.label for d in scene.distractors]
        assert len(set(labels)) == len(labels)
        for d in scene.distractors:
            assert d.shape.color != scene.target.shape.color
            assert d.shape.kind != scene.target.shape.kind


def test_sampling_is_deterministic():
    first = [sample_scene(random.Random(42)) for _ in range(3)]
    assert first[0] == first[1] == first[2]


def test_fixed_headings():
    cfg = SceneConfig(headings=(0.0, 180.0))
    rng = random.Random(5)
    assert {sample_scene(rng, cfg).heading for _ in range(50)} == {0.0, 180.0}


def test_round_trip_through_dict():
    scene = sample_scene(random.Random(9), SceneConfig(n_distractors=2))
    assert Scene.from_dict(scene.to_dict()) == scene


def test_too_many_distractors():
    with pytest.raises(ValueError):
        sample_scene(random.Random(0), SceneConfig(n_distractors=50))


def test_versions_turn_the_arrow_or_move_the_target():
    rng = random.Random(4)
    for _ in range(50):
        scene = sample_scene(rng, BALANCED, (True, False, True))
        turned, moved, both = list(scene.versions().values())[1:]
        assert scene.versions()["original"] == scene
        assert _positions(turned) == _positions(scene)
        assert turned.heading == both.heading == turn_heading(scene.heading)
        assert moved.heading == scene.heading
        assert moved.target == both.target
        assert moved.distractors == both.distractors == scene.distractors
        before, after = scene.target.position, moved.target.position
        middle = ((before.x + after.x) / 2, (before.y + after.y) / 2)
        assert middle == pytest.approx((scene.observer.x, scene.observer.y))


@pytest.mark.parametrize("wanted", list(product((True, False), repeat=3)))
def test_every_version_of_a_layout_respects_the_config(wanted):
    rng = random.Random(6)
    for _ in range(20):
        scene = sample_scene(rng, BALANCED, wanted)
        for version in scene.versions().values():
            assert version.layout() == wanted
            arrow, target, *others = _positions(version)
            assert (arrow.x > 224, arrow.y > 224) == (target.x > 224, target.y > 224) == wanted[:2]
            assert all(40 <= c <= 408 for p in (arrow, target) for c in (p.x, p.y))
            assert is_unambiguous(arrow, version.heading, target, BALANCED.min_gap)
            for i, p in enumerate((arrow, target, *others)):
                for q in (arrow, target, *others)[i + 1 :]:
                    assert math.hypot(p.x - q.x, p.y - q.y) >= BALANCED.min_distance - 0.1
