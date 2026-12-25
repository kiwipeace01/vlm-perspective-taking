"""Reference baselines.

None of these look at the image. One guesses, the others read the ground truth
on the item. They show what particular answer strategies score, which gives
real models something to be compared against.
"""

from __future__ import annotations

import random

from PIL import Image

from vpt.models.base import Model
from vpt.questions import ARROW, Item

_IMAGE_TO_OBSERVER = {"above": "front", "below": "behind"}


class RandomModel(Model):
    """Picks one of the two options at random."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def answer(self, image: Image.Image, item: Item) -> str:
        return self._rng.choice(item.options)


class CameraFrameModel(Model):
    """Always answers from the image frame, whatever the question asks.

    This is what complete egocentric bias looks like: perfect on camera-frame
    questions and on congruent observer-frame questions, and wrong on every
    incongruent observer-frame question. It also sees where the arrow points.
    """

    name = "camera-frame"

    def answer(self, image: Image.Image, item: Item) -> str:
        if item.frame == ARROW:
            return item.answer
        if item.frame == "camera" or item.axis == "lateral":
            return item.camera_relation
        return _IMAGE_TO_OBSERVER[item.camera_relation]


class OracleModel(Model):
    """Returns the ground truth. Useful as a check on the pipeline."""

    name = "oracle"

    def answer(self, image: Image.Image, item: Item) -> str:
        return item.answer
