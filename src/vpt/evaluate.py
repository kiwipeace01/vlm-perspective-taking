"""Run a model over a dataset."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from vpt.dataset import load
from vpt.models.base import Model
from vpt.scoring import parse_answer, summarize


def evaluate(model: Model, data_dir: Path) -> dict:
    """Ask the model every question in the dataset and score the responses."""
    data_dir = Path(data_dir)
    meta, items = load(data_dir)

    records = []
    current_path: str | None = None
    current_image: Image.Image | None = None
    for item in items:
        # Items are grouped by scene, so the image only changes every few items.
        if item.image != current_path:
            with Image.open(data_dir / item.image) as handle:
                current_image = handle.convert("RGB")
            current_path = item.image

        response = model.answer(current_image, item)
        parsed = parse_answer(response, item.options)
        records.append(
            {
                "item_id": item.item_id,
                "scene_id": item.scene_id,
                "frame": item.frame,
                "axis": item.axis,
                "congruent": item.congruent,
                "disparity": item.disparity,
                "answer": item.answer,
                "response": response,
                "parsed": parsed,
                "correct": parsed == item.answer,
            }
        )

    return {
        "model": model.name,
        "dataset": meta,
        "summary": summarize(records),
        "records": records,
    }


def save_results(results: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
