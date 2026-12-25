"""Run a model over a dataset."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from vpt.activations import is_probed, save_activations
from vpt.dataset import iter_images, load
from vpt.models.base import Model
from vpt.scoring import parse_answer, summarize

# What is copied from an item into its record, so that results can be read without the dataset.
_KEPT = (
    "item_id",
    "group",
    "version",
    "frame",
    "axis",
    "wording",
    "swapped",
    "congruent",
    "disparity",
    "camera_relation",
    "observer_relation",
    "answer",
)


def evaluate(
    model: Model,
    data_dir: Path,
    activations: Path | None = None,
    progress: Callable[[int], None] | None = None,
) -> dict:
    """Ask the model every question in the dataset and score the responses.

    With ``activations``, the activations for the questions that probes look at
    are also saved to that file. They come from the same pass as the answers.
    ``progress`` is called with the number of images done so far.
    """
    data_dir = Path(data_dir)
    meta, items = load(data_dir)

    records, item_ids, features = [], [], []
    for done, (image, group) in enumerate(iter_images(data_dir, items), start=1):
        replies = model.reply(image, group, activations=activations is not None)
        for item, reply in zip(group, replies, strict=True):
            parsed = parse_answer(reply.text, item.options)
            records.append(
                {
                    **{name: getattr(item, name) for name in _KEPT},
                    "response": reply.text,
                    "parsed": parsed,
                    "correct": parsed == item.answer,
                    "lean": reply.lean,
                }
            )
            if activations is not None and is_probed(item):
                item_ids.append(item.item_id)
                features.append(reply.activations)
        if progress is not None:
            progress(done)

    if activations is not None:
        save_activations(activations, item_ids, np.stack(features))

    return {
        "model": model.name,
        "run": model.describe(),
        "dataset": meta,
        "summary": summarize(records),
        "records": records,
    }


def save_results(results: dict, path: Path) -> None:
    """Write results as JSON, one record per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps({k: v for k, v in results.items() if k != "records"}, indent=2)
    records = ",\n".join("    " + json.dumps(record) for record in results["records"])
    text = head.removesuffix("\n}") + ',\n  "records": [\n' + records + "\n  ]\n}\n"
    path.write_text(text, encoding="utf-8")
