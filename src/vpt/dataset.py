"""Generate a dataset on disk and read it back.

A dataset directory holds:

    meta.json       seed, config and package version
    scenes.jsonl    one scene description per line
    items.jsonl     one question per line
    images/         one PNG per line of scenes.jsonl
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from itertools import groupby, product
from pathlib import Path

from PIL import Image

from vpt import __version__
from vpt.questions import Item, build_items
from vpt.render import render
from vpt.scenes import BALANCED, SceneConfig, sample_scene

_LAYOUTS = tuple(product((True, False), repeat=3))


def generate(
    out_dir: Path,
    n_scenes: int,
    seed: int = 0,
    cfg: SceneConfig | None = None,
    *,
    balanced: bool = False,
) -> list[Item]:
    """Sample scenes, render them and write the question set to ``out_dir``.

    A ``balanced`` set takes away the shortcuts. Each scene is drawn four times:
    as it is, with the arrow turned around, with the target moved to the other
    side of the arrow, and with both. On the observer questions, looking only
    at the arrow, looking only at the target, or answering from the image then
    gets exactly 50% right. All of it happens in one quarter of the picture, so
    the half that the target is in does not give the camera questions away
    either. The order in which a question names its two options is balanced
    too. The control questions are added as well. The number of scenes has to
    be a multiple of 16.
    """
    if balanced and n_scenes % 16:
        raise ValueError("a balanced set needs a multiple of 16 scenes")
    cfg = cfg or (BALANCED if balanced else SceneConfig())
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    items: list[Item] = []
    with (out_dir / "scenes.jsonl").open("w", encoding="utf-8") as scenes_file:
        for index in range(n_scenes):
            sampled = sample_scene(rng, cfg, _LAYOUTS[index % 8] if balanced else None)
            base_id = f"scene_{index:05d}"
            drawn = sampled.versions() if balanced else {"original": sampled}
            for version, scene in drawn.items():
                scene_id = base_id if version == "original" else f"{base_id}-{version}"
                image = f"images/{scene_id}.png"
                render(scene).save(out_dir / image)
                scenes_file.write(json.dumps({"scene_id": scene_id, **scene.to_dict()}) + "\n")
                items.extend(
                    build_items(
                        scene_id,
                        image,
                        scene,
                        base_id=base_id,
                        version=version,
                        swapped=balanced and index % 16 >= 8,
                        controls=balanced,
                    )
                )

    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as items_file:
        for item in items:
            items_file.write(json.dumps(item.to_dict()) + "\n")

    meta = {
        "version": __version__,
        "seed": seed,
        "n_scenes": n_scenes,
        "balanced": balanced,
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


def iter_images(data_dir: Path, items: Iterable[Item]) -> Iterator[tuple[Image.Image, list[Item]]]:
    """Yield each image together with all the questions about it."""
    for path, group in groupby(items, key=lambda item: item.image):
        with Image.open(Path(data_dir) / path) as handle:
            image = handle.convert("RGB")
        yield image, list(group)


def iter_with_images(data_dir: Path, items: Iterable[Item]) -> Iterator[tuple[Item, Image.Image]]:
    """Yield each item together with its image."""
    for image, group in iter_images(data_dir, items):
        for item in group:
            yield item, image
