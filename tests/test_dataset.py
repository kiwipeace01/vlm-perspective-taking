from __future__ import annotations

import json
from collections import Counter

from PIL import Image

from vpt.dataset import generate, load
from vpt.geometry import Axis, Frame, relation
from vpt.scenes import Scene


def test_files_and_counts(dataset_dir):
    meta, items = load(dataset_dir)
    n_scenes = meta["n_scenes"]
    assert n_scenes > 0
    assert meta["n_items"] == len(items) == 4 * n_scenes
    assert len(list((dataset_dir / "images").glob("*.png"))) == n_scenes
    assert len({item.item_id for item in items}) == len(items)


def test_images_match_the_config(dataset_dir):
    meta, items = load(dataset_dir)
    with Image.open(dataset_dir / items[0].image) as image:
        assert image.size == (meta["config"]["size"], meta["config"]["size"])
        assert image.mode == "RGB"


def test_answers_match_the_stored_scenes(dataset_dir):
    _, items = load(dataset_dir)
    scenes = {}
    with (dataset_dir / "scenes.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            scenes[record.pop("scene_id")] = Scene.from_dict(record)

    for item in items:
        scene = scenes[item.scene_id]
        expected = relation(
            Frame(item.frame),
            Axis(item.axis),
            scene.observer,
            scene.heading,
            scene.target.position,
        )
        assert item.answer == expected
        assert item.answer in item.options
        assert scene.target.shape.label in item.question


def test_answers_are_roughly_balanced(tmp_path):
    items = generate(tmp_path, n_scenes=400, seed=11)
    counts = Counter((item.frame, item.axis, item.answer) for item in items)
    for (_frame, _axis, _answer), count in counts.items():
        assert 0.4 <= count / 400 <= 0.6


def test_same_seed_gives_the_same_questions(tmp_path):
    first = generate(tmp_path / "a", n_scenes=20, seed=3)
    second = generate(tmp_path / "b", n_scenes=20, seed=3)
    assert first == second
