"""Cache a model's activations for every question in a dataset.

Requires the ``probes`` extra.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vpt.dataset import iter_with_images, load
from vpt.models.base import Model


def extract(model: Model, data_dir: Path) -> tuple[list[str], np.ndarray]:
    """Collect last-token activations for every item in the dataset.

    Returns the item ids and an array of shape (n_items, n_layers, hidden_size).
    """
    data_dir = Path(data_dir)
    _, items = load(data_dir)

    item_ids: list[str] = []
    rows: list[np.ndarray] = []
    for item, image in iter_with_images(data_dir, items):
        item_ids.append(item.item_id)
        rows.append(np.asarray(model.hidden_states(image, item), dtype=np.float32))
    return item_ids, np.stack(rows)


def save_activations(path: Path, item_ids: list[str], features: np.ndarray) -> Path:
    """Write activations as a compressed ``.npz`` in half precision.

    Returns the path written, which gains a ``.npz`` suffix if it lacked one.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, item_ids=np.array(item_ids), features=features.astype(np.float16))
    return path


def load_activations(path: Path) -> tuple[list[str], np.ndarray]:
    """Read activations written by :func:`save_activations`."""
    with np.load(Path(path)) as data:
        return [str(item_id) for item_id in data["item_ids"]], data["features"].astype(np.float32)
