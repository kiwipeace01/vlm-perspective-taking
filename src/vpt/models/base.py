"""Interface every system under test implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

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
