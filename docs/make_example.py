"""Render the example scene shown in the README.

Run from the repository root:

    python docs/make_example.py
"""

from __future__ import annotations

from pathlib import Path

from vpt.geometry import Point
from vpt.render import render
from vpt.scenes import Placed, Scene, Shape

# The arrow points down the image, so the camera frame and the observer frame
# disagree on every question about the green circle.
EXAMPLE = Scene(
    size=448,
    observer=Point(298.3, 216.9),
    heading=197.8,
    target=Placed(Shape("circle", "green"), Point(86.3, 62.7)),
    distractors=(Placed(Shape("square", "blue"), Point(153.2, 388.6)),),
)

if __name__ == "__main__":
    out = Path(__file__).with_name("example.png")
    render(EXAMPLE).save(out)
    print(f"wrote {out}")
