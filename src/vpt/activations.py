"""Cache a model's activations for the questions that probes look at."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vpt.dataset import iter_images, load
from vpt.models.base import Model
from vpt.questions import ARROW, Item


def is_probed(item: Item) -> bool:
    """Probes leave out the questions about the arrow and the ones in other words."""
    return item.frame != ARROW and item.wording == 1


def extract(model: Model, data_dir: Path) -> tuple[list[str], np.ndarray]:
    """Collect last-token activations for every question that probes look at.

    Returns the item ids and an array of shape (n_items, n_layers, hidden_size).
    """
    data_dir = Path(data_dir)
    _, items = load(data_dir)

    item_ids: list[str] = []
    rows: list[np.ndarray] = []
    for image, group in iter_images(data_dir, filter(is_probed, items)):
        replies = model.reply(image, group, activations=True)
        item_ids.extend(item.item_id for item in group)
        rows.extend(reply.activations for reply in replies)
    return item_ids, np.stack(rows)


def to_half(states: np.ndarray) -> np.ndarray:
    """The same numbers in half precision, which is plenty for probing."""
    states = np.asarray(states)
    if np.abs(states).max(initial=0.0) > np.finfo(np.float16).max:
        raise ValueError("activations are too large for half precision")
    return states.astype(np.float16)


def save_activations(path: Path, item_ids: list[str], features: np.ndarray) -> Path:
    """Write activations as a compressed ``.npz``, in the precision they come in.

    Returns the path written, which gains a ``.npz`` suffix if it lacked one.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, item_ids=np.array(item_ids), features=features)
    return path


def load_activations(path: Path) -> tuple[list[str], np.ndarray]:
    """Read activations written by :func:`save_activations`."""
    with np.load(Path(path)) as data:
        return [str(item_id) for item_id in data["item_ids"]], data["features"].astype(np.float32)
