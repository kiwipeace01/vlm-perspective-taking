from __future__ import annotations

from vpt.geometry import Point
from vpt.render import ARROW_COLOR, BACKGROUND, PALETTE, render
from vpt.scenes import Placed, Scene, Shape


def _scene(heading: float = 0.0) -> Scene:
    return Scene(
        size=448,
        observer=Point(300.0, 300.0),
        heading=heading,
        target=Placed(Shape("circle", "red"), Point(120.0, 120.0)),
        distractors=(Placed(Shape("square", "blue"), Point(120.0, 320.0)),),
    )


def _close(pixel, color, tolerance=3):
    return all(abs(p - c) <= tolerance for p, c in zip(pixel, color, strict=True))


def test_image_size_and_mode():
    image = render(_scene())
    assert image.size == (448, 448)
    assert image.mode == "RGB"


def test_objects_are_drawn_where_the_scene_says():
    image = render(_scene())
    assert _close(image.getpixel((300, 300)), ARROW_COLOR)
    assert _close(image.getpixel((120, 120)), PALETTE["red"])
    assert _close(image.getpixel((120, 320)), PALETTE["blue"])
    assert _close(image.getpixel((10, 10)), BACKGROUND)


def test_arrow_head_is_on_the_side_it_points_to():
    # The head is wider than the shaft, so a pixel 10 px to the side of the
    # centre line is inked ahead of the observer and blank behind it.
    above, below = (310, 292), (310, 308)

    pointing_up = render(_scene(heading=0.0))
    assert _close(pointing_up.getpixel(above), ARROW_COLOR)
    assert _close(pointing_up.getpixel(below), BACKGROUND)

    pointing_down = render(_scene(heading=180.0))
    assert _close(pointing_down.getpixel(below), ARROW_COLOR)
    assert _close(pointing_down.getpixel(above), BACKGROUND)
