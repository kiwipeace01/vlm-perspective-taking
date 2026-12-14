"""Adapter for Hugging Face vision-language models. Not implemented yet."""

from __future__ import annotations

from PIL import Image

from vpt.models.base import Model
from vpt.questions import Item


class HFModel(Model):
    """Wraps an image-text-to-text model from the Hugging Face hub.

    TODO:
      * load the processor and model for ``model_id`` (needs the ``hf`` extra)
      * ``answer``: build a chat prompt from the image and ``item.question``,
        decode greedily with a small token budget, return the text
      * ``hidden_states``: return per-layer activations at the answer position,
        as input for ``vpt.probes``
    """

    def __init__(self, model_id: str, device: str | None = None) -> None:
        raise NotImplementedError("the Hugging Face adapter is not implemented yet")

    def answer(self, image: Image.Image, item: Item) -> str:
        raise NotImplementedError
