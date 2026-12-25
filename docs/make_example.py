"""Render the example scene shown in the README, in its four versions.

Run from the repository root:

    python docs/make_example.py
"""

from __future__ import annotations

from pathlib import Path

from vpt.geometry import Point
from vpt.render import render
from vpt.scenes import Placed, Scene, Shape

# The arrow points down the image, so the image and the observer's view
# disagree on every question about the blue square.
EXAMPLE = Scene(
    size=448,
    observer=Point(117.9, 320.4),
    heading=174.1,
    target=Placed(Shape("square", "blue"), Point(190.4, 381.9)),
    distractors=(Placed(Shape("circle", "green"), Point(243.0, 149.4)),),
)

if __name__ == "__main__":
    for version, scene in EXAMPLE.versions().items():
        out = Path(__file__).with_name(f"example-{version}.png")
        render(scene).save(out)
        print(f"wrote {out}")
