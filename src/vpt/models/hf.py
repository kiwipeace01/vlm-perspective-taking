"""Adapter for Hugging Face vision-language models. Requires the ``hf`` extra."""

from __future__ import annotations

from typing import Any

from PIL import Image

from vpt.models.base import Model
from vpt.questions import Item


def pick_device(torch: Any) -> str:
    """The best available device: CUDA, then Apple's MPS, then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFModel(Model):
    """A chat-style vision-language model loaded with ``transformers``.

    Works with models that load through ``AutoModelForImageTextToText`` and
    ship a chat template. ``model_id`` is a hub id or a local directory.
    """

    def __init__(self, model_id: str, device: str | None = None, max_new_tokens: int = 8) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = str(model_id)
        self.max_new_tokens = max_new_tokens
        self.device = device or pick_device(torch)
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(model_id).to(self.device).eval()

    def _encode(self, image: Image.Image, question: str) -> Any:
        """Tokenise one image and one question in the model's own chat format."""
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        ]
        prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(text=prompt, images=[image], return_tensors="pt")
        return inputs.to(self.device)

    def answer(self, image: Image.Image, item: Item) -> str:
        inputs = self._encode(image, item.question)
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens
            )
        # generate() returns the prompt followed by the new tokens.
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self._processor.decode(new_tokens, skip_special_tokens=True).strip()

    def hidden_states(self, image: Image.Image, item: Item) -> Any:
        """Activations at the last prompt token: the embedding output, then every layer.

        This is the position the model predicts its first answer token from.
        """
        inputs = self._encode(image, item.question)
        with self._torch.inference_mode():
            output = self._model(**inputs, output_hidden_states=True)
        last_token = [layer[0, -1] for layer in output.hidden_states]
        return self._torch.stack(last_token).float().cpu().numpy()
