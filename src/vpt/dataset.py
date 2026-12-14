"""Generate a dataset on disk and read it back.

A dataset directory holds:

    meta.json       seed, config and package version
    scenes.jsonl    one scene description per line
    items.jsonl     one question per line, four per scene
    images/         one PNG per scene
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from vpt import __version__
from vpt.questions import Item, build_items
from vpt.render import render
from vpt.scenes import SceneConfig, sample_scene


def generate(
    out_dir: Path,
    n_scenes: int,
    seed: int = 0,
    cfg: SceneConfig | None = None,
) -> list[Item]:
    """Sample scenes, render them and write the question set to ``out_dir``."""
    cfg = cfg or SceneConfig()
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    items: list[Item] = []
    with (out_dir / "scenes.jsonl").open("w", encoding="utf-8") as scenes_file:
        for index in range(n_scenes):
            scene = sample_scene(rng, cfg)
            scene_id = f"scene_{index:05d}"
            image = f"images/{scene_id}.png"
            render(scene).save(out_dir / image)
            scenes_file.write(json.dumps({"scene_id": scene_id, **scene.to_dict()}) + "\n")
            items.extend(build_items(scene_id, image, scene))

    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as items_file:
        for item in items:
            items_file.write(json.dumps(item.to_dict()) + "\n")

    meta = {
        "version": __version__,
        "seed": seed,
        "n_scenes": n_scenes,
        "n_items": len(items),
        "config": asdict(cfg),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return items


def load(data_dir: Path) -> tuple[dict, list[Item]]:
    """Read a dataset written by :func:`generate`."""
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    with (data_dir / "items.jsonl").open(encoding="utf-8") as items_file:
        items = [Item.from_dict(json.loads(line)) for line in items_file if line.strip()]
    return meta, items


def iter_with_images(data_dir: Path, items: Iterable[Item]) -> Iterator[tuple[Item, Image.Image]]:
    """Yield each item together with its image.

    Items are grouped by scene, so consecutive items usually share an image
    and each file is only opened once.
    """
    data_dir = Path(data_dir)
    current_path: str | None = None
    current_image: Image.Image | None = None
    for item in items:
        if item.image != current_path:
            with Image.open(data_dir / item.image) as handle:
                current_image = handle.convert("RGB")
            current_path = item.image
        yield item, current_image
