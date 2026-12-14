"""Draw a scene as a top-down image."""

from __future__ import annotations

from PIL import Image, ImageDraw

from vpt.geometry import Point, heading_vector
from vpt.scenes import Placed, Scene

BACKGROUND = (236, 236, 236)
ARROW_COLOR = (20, 20, 20)
PALETTE = {
    "red": (214, 39, 40),
    "blue": (31, 119, 180),
    "green": (44, 160, 44),
    "orange": (255, 127, 14),
    "purple": (148, 103, 189),
}

SHAPE_RADIUS = 22
ARROW_LENGTH = 32  # centre to tip and centre to tail, in pixels
_SUPERSAMPLE = 2  # draw large and shrink, for smooth edges


def _arrow_polygon(centre: Point, heading: float, scale: float) -> list[tuple[float, float]]:
    """A shaft with a triangular head, centred on the observer."""
    fx, fy = heading_vector(heading)
    rx, ry = -fy, fx  # the observer's right
    length = ARROW_LENGTH * scale
    cx, cy = centre.x * scale, centre.y * scale

    def at(forward: float, right: float) -> tuple[float, float]:
        return (cx + fx * forward + rx * right, cy + fy * forward + ry * right)

    neck = 0.1 * length  # where the shaft meets the head
    shaft = 0.16 * length  # half-width of the shaft
    head = 0.55 * length  # half-width of the head
    return [
        at(-length, -shaft),
        at(neck, -shaft),
        at(neck, -head),
        at(length, 0.0),
        at(neck, head),
        at(neck, shaft),
        at(-length, shaft),
    ]


def _draw_shape(draw: ImageDraw.ImageDraw, placed: Placed, scale: float) -> None:
    x, y = placed.position.x * scale, placed.position.y * scale
    r = SHAPE_RADIUS * scale
    fill = PALETTE[placed.shape.color]
    kind = placed.shape.kind
    if kind == "circle":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)
    elif kind == "square":
        h = 0.9 * r
        draw.rectangle((x - h, y - h, x + h, y + h), fill=fill)
    elif kind == "diamond":
        d = 1.2 * r
        draw.polygon([(x, y - d), (x + d, y), (x, y + d), (x - d, y)], fill=fill)
    else:
        raise ValueError(f"unknown shape kind: {kind!r}")


def render(scene: Scene) -> Image.Image:
    """Render a scene to an RGB image of ``scene.size`` pixels square."""
    scale = _SUPERSAMPLE
    canvas = Image.new("RGB", (scene.size * scale, scene.size * scale), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for distractor in scene.distractors:
        _draw_shape(draw, distractor, scale)
    _draw_shape(draw, scene.target, scale)
    draw.polygon(_arrow_polygon(scene.observer, scene.heading, scale), fill=ARROW_COLOR)
    return canvas.resize((scene.size, scene.size), Image.Resampling.LANCZOS)
