"""Reference frames and spatial relations on a top-down map.

Coordinates are image coordinates: x grows to the right, y grows downward.
Headings are in degrees, clockwise from "up" on the image:
0 = up, 90 = right, 180 = down, 270 = left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Frame(str, Enum):
    CAMERA = "camera"  # relations as they appear in the image
    OBSERVER = "observer"  # relations from the arrow's point of view


class Axis(str, Enum):
    LATERAL = "lateral"  # left / right
    SAGITTAL = "sagittal"  # above / below in the image, front / behind for the observer


@dataclass(frozen=True)
class Point:
    x: float
    y: float


OPTIONS: dict[tuple[Frame, Axis], tuple[str, str]] = {
    (Frame.CAMERA, Axis.LATERAL): ("left", "right"),
    (Frame.CAMERA, Axis.SAGITTAL): ("above", "below"),
    (Frame.OBSERVER, Axis.LATERAL): ("left", "right"),
    (Frame.OBSERVER, Axis.SAGITTAL): ("front", "behind"),
}


def heading_vector(heading: float) -> tuple[float, float]:
    """Unit vector for a heading. A heading of 0 points up the image (negative y)."""
    rad = math.radians(heading)
    return (math.sin(rad), -math.cos(rad))


def rightward_offset(observer: Point, heading: float, target: Point) -> float:
    """Signed distance of the target from the observer's line of sight.

    Positive means the target is on the observer's right, negative on the left.
    """
    fx, fy = heading_vector(heading)
    vx, vy = target.x - observer.x, target.y - observer.y
    return fx * vy - fy * vx


def forward_offset(observer: Point, heading: float, target: Point) -> float:
    """Signed distance of the target along the observer's heading.

    Positive means the target is in front of the observer, negative behind.
    """
    fx, fy = heading_vector(heading)
    vx, vy = target.x - observer.x, target.y - observer.y
    return fx * vx + fy * vy


def relation(frame: Frame, axis: Axis, observer: Point, heading: float, target: Point) -> str:
    """Where the target is relative to the observer, in the given frame."""
    if frame is Frame.CAMERA:
        if axis is Axis.LATERAL:
            return "left" if target.x < observer.x else "right"
        return "above" if target.y < observer.y else "below"
    if axis is Axis.LATERAL:
        return "left" if rightward_offset(observer, heading, target) < 0 else "right"
    return "front" if forward_offset(observer, heading, target) > 0 else "behind"


def is_congruent(axis: Axis, observer: Point, heading: float, target: Point) -> bool:
    """True when the camera frame and the observer frame agree on this axis.

    On the sagittal axis "above" in the image lines up with "front" for the
    observer, and "below" with "behind".
    """
    camera = relation(Frame.CAMERA, axis, observer, heading, target)
    own = relation(Frame.OBSERVER, axis, observer, heading, target)
    if axis is Axis.LATERAL:
        return camera == own
    return (camera, own) in {("above", "front"), ("below", "behind")}


def angular_disparity(heading: float) -> float:
    """Angle in [0, 180] between the observer's heading and "up" on the image."""
    h = heading % 360.0
    return min(h, 360.0 - h)


def pointing(axis: Axis, heading: float, margin: float = 20.0) -> str | None:
    """Which way an arrow with this heading points on the image, along one axis.

    None when the arrow is within ``margin`` degrees of pointing neither way.
    """
    sideways, up = math.sin(math.radians(heading)), math.cos(math.radians(heading))
    component = sideways if axis is Axis.LATERAL else up
    if abs(component) < math.sin(math.radians(margin)):
        return None
    if axis is Axis.LATERAL:
        return "right" if component > 0 else "left"
    return "up" if component > 0 else "down"


def opposite_point(point: Point, centre: Point) -> Point:
    """The point just as far from ``centre``, on the other side of it."""
    return Point(round(2 * centre.x - point.x, 1), round(2 * centre.y - point.y, 1))


def turn_heading(heading: float) -> float:
    """The opposite heading."""
    return (heading + 180.0) % 360.0


def mirror_point(point: Point, width: float) -> Point:
    """Reflect a point across the vertical centre line of an image of this width."""
    return Point(width - point.x, point.y)


def mirror_heading(heading: float) -> float:
    return (360.0 - heading) % 360.0
