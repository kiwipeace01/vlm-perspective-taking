"""Interface every system under test implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from vpt.questions import Item


@dataclass(frozen=True)
class Reply:
    """What a model gives back for one question."""

    text: str
    # How much more likely the second option is than the first, as a log ratio.
    # None when the model does not expose probabilities.
    lean: float | None = None
    # Activations at the last prompt token, as an array of (n_layers, hidden_size).
    activations: Any = None


class Model(ABC):
    """Something that answers a question about an image.

    A real model must answer from the image and ``item.question`` alone. It may
    use ``item.options`` to measure its lean. Only the reference baselines read
    anything else on ``item``.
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

    def reply(
        self, image: Image.Image, items: Sequence[Item], *, activations: bool = False
    ) -> list[Reply]:
        """Answer several questions about one image, each on its own."""
        return [
            Reply(
                self.answer(image, item),
                activations=self.hidden_states(image, item) if activations else None,
            )
            for item in items
        ]

    def describe(self) -> dict:
        """Facts about this run worth keeping next to the results."""
        return {}
