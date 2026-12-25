from __future__ import annotations

import pytest

from vpt.geometry import (
    Axis,
    Frame,
    Point,
    angular_disparity,
    forward_offset,
    heading_vector,
    is_congruent,
    mirror_heading,
    mirror_point,
    opposite_point,
    pointing,
    relation,
    rightward_offset,
    turn_heading,
)

OBSERVER = Point(100.0, 100.0)
# Right of the observer and above it in the image.
TARGET = Point(150.0, 60.0)


@pytest.mark.parametrize(
    ("heading", "expected"),
    [(0, (0, -1)), (90, (1, 0)), (180, (0, 1)), (270, (-1, 0))],
)
def test_heading_vector(heading, expected):
    assert heading_vector(heading) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("heading", "rightward", "forward"),
    [(0, 50, 40), (90, -40, 50), (180, -50, -40), (270, 40, -50)],
)
def test_offsets_in_the_observer_frame(heading, rightward, forward):
    assert rightward_offset(OBSERVER, heading, TARGET) == pytest.approx(rightward)
    assert forward_offset(OBSERVER, heading, TARGET) == pytest.approx(forward)


@pytest.mark.parametrize("heading", [0, 90, 180, 270])
def test_camera_frame_ignores_heading(heading):
    assert relation(Frame.CAMERA, Axis.LATERAL, OBSERVER, heading, TARGET) == "right"
    assert relation(Frame.CAMERA, Axis.SAGITTAL, OBSERVER, heading, TARGET) == "above"


@pytest.mark.parametrize(
    ("heading", "lateral", "sagittal"),
    [
        (0, "right", "front"),  # facing up the image: same as the camera
        (90, "left", "front"),  # facing right: image-up is on the left hand
        (180, "left", "behind"),  # facing down: everything is reversed
        (270, "right", "behind"),
    ],
)
def test_observer_frame(heading, lateral, sagittal):
    assert relation(Frame.OBSERVER, Axis.LATERAL, OBSERVER, heading, TARGET) == lateral
    assert relation(Frame.OBSERVER, Axis.SAGITTAL, OBSERVER, heading, TARGET) == sagittal


@pytest.mark.parametrize(
    ("heading", "lateral", "sagittal"),
    [(0, True, True), (90, False, True), (180, False, False), (270, True, False)],
)
def test_congruence(heading, lateral, sagittal):
    assert is_congruent(Axis.LATERAL, OBSERVER, heading, TARGET) is lateral
    assert is_congruent(Axis.SAGITTAL, OBSERVER, heading, TARGET) is sagittal


@pytest.mark.parametrize(
    ("heading", "expected"),
    [(0, 0), (90, 90), (180, 180), (270, 90), (350, 10), (360, 0)],
)
def test_angular_disparity(heading, expected):
    assert angular_disparity(heading) == pytest.approx(expected)


def test_mirroring():
    assert mirror_point(Point(100.0, 60.0), width=448) == Point(348.0, 60.0)
    assert mirror_heading(90.0) == 270.0
    assert mirror_heading(0.0) == 0.0
    assert mirror_heading(180.0) == 180.0


@pytest.mark.parametrize(
    ("heading", "lateral", "sagittal"),
    [
        (0, None, "up"),
        (45, "right", "up"),
        (90, "right", None),
        (180, None, "down"),
        (225, "left", "down"),
        (341, None, "up"),  # within 20 degrees of straight up
        (339, "left", "up"),
    ],
)
def test_pointing(heading, lateral, sagittal):
    assert pointing(Axis.LATERAL, heading) == lateral
    assert pointing(Axis.SAGITTAL, heading) == sagittal


def test_the_other_side():
    assert opposite_point(Point(100.0, 60.0), centre=Point(120.0, 90.0)) == Point(140.0, 120.0)
    assert turn_heading(30.0) == 210.0
    assert turn_heading(200.0) == 20.0
