"""Run a model over a dataset."""

from __future__ import annotations

import json
from pathlib import Path

from vpt.dataset import iter_with_images, load
from vpt.models.base import Model
from vpt.scoring import parse_answer, summarize


def evaluate(model: Model, data_dir: Path) -> dict:
    """Ask the model every question in the dataset and score the responses."""
    data_dir = Path(data_dir)
    meta, items = load(data_dir)

    records = []
    for item, image in iter_with_images(data_dir, items):
        response = model.answer(image, item)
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
