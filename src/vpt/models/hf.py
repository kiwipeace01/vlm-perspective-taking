"""Adapter for Hugging Face vision-language models. Requires the ``hf`` extra."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from vpt.activations import to_half
from vpt.models.base import Model, Reply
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

    For models that load through ``AutoModelForImageTextToText``, ship a chat
    template, and mark the image with ``<image>`` in front of the question.
    ``model_id`` is a hub id or a local directory. With ``untrained``, the
    network gets random weights in place of its own. It then runs in full
    precision, so that nothing it carries is lost to rounding.
    """

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        max_new_tokens: int = 8,
        untrained: bool = False,
    ) -> None:
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
            DynamicCache,
        )

        self.name = f"untrained:{model_id}" if untrained else str(model_id)
        self._model_id = str(model_id)
        self.max_new_tokens = max_new_tokens
        self.device = device or pick_device(torch)
        self._torch = torch
        self._new_cache = DynamicCache
        self._processor = AutoProcessor.from_pretrained(model_id)
        if untrained:
            torch.manual_seed(0)
            config = AutoConfig.from_pretrained(model_id)
            model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
        else:
            model = AutoModelForImageTextToText.from_pretrained(model_id)
        self._model = model.to(self.device).eval()
        # transformers renamed this argument in version 5.
        arguments = inspect.signature(self._model.forward).parameters
        self._cache_argument = "cache" if "cache" in arguments else "past_key_values"

    def _prompt(self, question: str) -> str:
        """One image and one question in the model's own chat format."""
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        ]
        return self._processor.apply_chat_template(messages, add_generation_prompt=True)

    def _encode(self, image: Image.Image, question: str) -> Any:
        prompt = self._prompt(question)
        inputs = self._processor(text=prompt, images=[image], return_tensors="pt")
        return inputs.to(self.device)

    def _after_image(self, question: str) -> list[int]:
        """The tokens of a prompt that follow the image."""
        tokenizer = self._processor.tokenizer
        tokens = tokenizer(self._prompt(question)).input_ids
        image = tokenizer.convert_tokens_to_ids("<image>")
        if image not in tokens:
            raise ValueError(f"{self.name} does not mark the image with <image> in its prompt")
        return tokens[tokens.index(image) + 1 :]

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
        return self._last_token(output)

    def reply(
        self, image: Image.Image, items: Sequence[Item], *, activations: bool = False
    ) -> list[Reply]:
        """Answer several questions about one image, reading the image only once.

        The image comes first in every prompt. It goes through the model once,
        and each question then continues from that point on its own.
        """
        inputs = self._encode(image, items[0].question)
        questions = [self._after_image(item.question) for item in items]
        prompt = inputs["input_ids"]
        shared = prompt.shape[1] - len(questions[0])
        if prompt[0, shared:].tolist() != questions[0]:
            raise ValueError(f"{self.name} does not put the image before the question")
        start = {
            name: value[:, :shared] if value.shape == prompt.shape else value
            for name, value in inputs.items()
        }
        cache = self._new_cache()
        replies = []
        with self._torch.inference_mode():
            self._forward(cache, **start)
            for item, question in zip(items, questions, strict=True):
                replies.append(self._finish(cache, question, item, activations))
                cache.crop(shared - cache.get_seq_length())  # drops what this question added
        return replies

    def _forward(self, cache: Any, **inputs: Any) -> Any:
        """Read some tokens on top of what is in the cache, and add them to it."""
        return self._model(**inputs, **{self._cache_argument: cache}, use_cache=True)

    def _finish(self, cache: Any, question: list[int], item: Item, activations: bool) -> Reply:
        """Read a question on top of the cache and decode the answer greedily."""
        ids = self._torch.tensor([question], device=self.device)
        output = self._forward(cache, input_ids=ids, output_hidden_states=activations)
        lean = self._lean(output.logits[0, -1], item.options)
        states = self._last_token(output) if activations else None

        tokens: list[int] = []
        while len(tokens) < self.max_new_tokens:
            if tokens:
                last = self._torch.tensor([tokens[-1:]], device=self.device)
                output = self._forward(cache, input_ids=last)
            token = int(output.logits[0, -1].argmax())
            if token in self._stop_tokens():
                break
            tokens.append(token)
        text = self._processor.decode(tokens, skip_special_tokens=True).strip()
        return Reply(text, lean, states)

    def _last_token(self, output: Any) -> Any:
        last_token = [layer[0, -1] for layer in output.hidden_states]
        states = self._torch.stack(last_token).float().cpu().numpy()
        return states if self._model.dtype == self._torch.float32 else to_half(states)

    def _stop_tokens(self) -> set[int]:
        stop = self._model.generation_config.eos_token_id
        return set(stop) if isinstance(stop, (list, tuple)) else {stop}

    def _lean(self, logits: Any, options: Sequence[str]) -> float | None:
        """How much more likely the answer is to open with the second option than the first."""
        tokenizer = self._processor.tokenizer
        opening = []
        for option in options:
            forms = [option, option.capitalize()]
            forms += [" " + form for form in forms]
            opening.append({tokenizer(f, add_special_tokens=False).input_ids[0] for f in forms})
        first, second = opening[0] - opening[1], opening[1] - opening[0]
        if not first or not second:
            return None
        logits = logits.float()
        return float(logits[sorted(second)].logsumexp(0) - logits[sorted(first)].logsumexp(0))

    def describe(self) -> dict:
        import transformers
        from huggingface_hub import try_to_load_from_cache

        # Models from the hub are stored in a folder named after their revision.
        cached = (
            None
            if Path(self._model_id).exists()
            else try_to_load_from_cache(self._model_id, "config.json")
        )
        return {
            "revision": Path(cached).parent.name if isinstance(cached, str) else None,
            "dtype": str(self._model.dtype).removeprefix("torch."),
            "device": self.device,
            "torch": self._torch.__version__,
            "transformers": transformers.__version__,
        }
