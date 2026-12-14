"""Interface every system under test implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from PIL import Image

from vpt.questions import Item


class Model(ABC):
    """Something that answers a question about an image.

    A real model must answer from the image and ``item.question`` alone. The
    other fields on ``item`` are ground truth; only the reference baselines
    read them.
    """

    name: str = "model"

    @abstractmethod
    def answer(self, image: Image.Image, item: Item) -> str:
        """Return the model's raw text response."""

    def hidden_states(self, image: Image.Image, item: Item) -> Any:
        """Activations at the last prompt token, as an array of (n_layers, hidden_size).

        Only models that expose their internals implement this.
        """
        raise NotImplementedError(f"{self.name} does not expose activations")
