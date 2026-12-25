"""Scene description and random sampling."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from vpt.geometry import (
    Point,
    forward_offset,
    mirror_heading,
    mirror_point,
    opposite_point,
    rightward_offset,
    turn_heading,
)

COLORS = ("red", "blue", "green", "orange", "purple")
KINDS = ("circle", "square", "diamond")

_SCENE_ATTEMPTS = 10_000
_PLACEMENT_ATTEMPTS = 200


@dataclass(frozen=True)
class Shape:
    kind: str
    color: str

    @property
    def label(self) -> str:
        return f"{self.color} {self.kind}"


@dataclass(frozen=True)
class Placed:
    """A shape at a position."""

    shape: Shape
    position: Point

    def mirrored(self, width: float) -> Placed:
        return Placed(self.shape, mirror_point(self.position, width))

    def to_dict(self) -> dict:
        return {
            "kind": self.shape.kind,
            "color": self.shape.color,
            "x": self.position.x,
            "y": self.position.y,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Placed:
        return cls(Shape(data["kind"], data["color"]), Point(data["x"], data["y"]))


@dataclass(frozen=True)
class Scene:
    """A top-down map: an observer with a heading, a target and distractors."""

    size: int
    observer: Point
    heading: float
    target: Placed
    distractors: tuple[Placed, ...] = ()

    def mirrored(self) -> Scene:
        """The same scene flipped left to right."""
        return Scene(
            size=self.size,
            observer=mirror_point(self.observer, self.size),
            heading=mirror_heading(self.heading),
            target=self.target.mirrored(self.size),
            distractors=tuple(d.mirrored(self.size) for d in self.distractors),
        )

    def layout(self) -> tuple[bool, bool, bool] | None:
        """Where the target and the arrow are, in terms that no version of the scene changes.

        None unless the arrow and both places of the target are in the same
        quarter of the picture. Then: whether that is on the right, whether it
        is at the bottom, and which way the line from one place to the other
        slants.
        """
        centre = self.size / 2
        places = (self.observer, self.target.position, self.with_target_moved().target.position)
        quarters = {(place.x > centre, place.y > centre) for place in places}
        if len(quarters) > 1:
            return None
        across = self.target.position.x - self.observer.x
        down = self.target.position.y - self.observer.y
        return (*quarters.pop(), across * down > 0)

    def with_arrow_turned(self) -> Scene:
        """The observer faces the other way. Nothing else moves.

        Every observer-frame answer flips and every camera-frame answer stays.
        """
        return replace(self, heading=turn_heading(self.heading))

    def with_target_moved(self) -> Scene:
        """The target is just as far away, but on the other side of the arrow.

        Every answer flips, in both frames.
        """
        moved = opposite_point(self.target.position, self.observer)
        return replace(self, target=replace(self.target, position=moved))

    def versions(self) -> dict[str, Scene]:
        """This scene and three others that change only the arrow, the target, or both.

        Together they pair both camera-frame answers with both observer-frame
        answers on each axis. The same arrow comes with both answers, and so
        does the same place of the target.
        """
        return {
            "original": self,
            "arrow-turned": self.with_arrow_turned(),
            "target-moved": self.with_target_moved(),
            "both": self.with_target_moved().with_arrow_turned(),
        }

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "observer": {"x": self.observer.x, "y": self.observer.y},
            "heading": self.heading,
            "target": self.target.to_dict(),
            "distractors": [d.to_dict() for d in self.distractors],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Scene:
        return cls(
            size=data["size"],
            observer=Point(data["observer"]["x"], data["observer"]["y"]),
            heading=data["heading"],
            target=Placed.from_dict(data["target"]),
            distractors=tuple(Placed.from_dict(d) for d in data["distractors"]),
        )


@dataclass(frozen=True)
class SceneConfig:
    size: int = 448
    border: int = 56  # keep object centres this far from the image edge
    min_distance: int = 120  # between any two objects, centre to centre
    min_gap: int = 36  # smallest offset allowed on any axis a question asks about
    n_distractors: int = 1
    headings: tuple[float, ...] | None = None  # None samples uniformly from [0, 360)


# A balanced scene has to fit on both sides of the arrow in one quarter of the image.
BALANCED = SceneConfig(border=40, min_distance=72)


def is_unambiguous(observer: Point, heading: float, target: Point, gap: float) -> bool:
    """True when every question about this pair has a clear answer.

    The target has to be at least ``gap`` pixels off the observer on both image
    axes and on both of the observer's own axes.
    """
    return (
        abs(target.x - observer.x) >= gap
        and abs(target.y - observer.y) >= gap
        and abs(rightward_offset(observer, heading, target)) >= gap
        and abs(forward_offset(observer, heading, target)) >= gap
    )


def sample_scene(
    rng: random.Random,
    cfg: SceneConfig | None = None,
    layout: tuple[bool, bool, bool] | None = None,
) -> Scene:
    """Draw one scene by rejection sampling, with a given :meth:`Scene.layout` if asked.

    With a layout, all of :meth:`Scene.versions` respect the config.
    """
    cfg = cfg or SceneConfig()
    target_shape, distractor_shapes = _sample_shapes(rng, cfg.n_distractors)

    quarter = layout[:2] if layout else None
    for _ in range(_SCENE_ATTEMPTS):
        observer = _random_point(rng, cfg, quarter)
        target = _random_point(rng, cfg, quarter)
        heading = _random_heading(rng, cfg)

        if not _clear_of(target, [observer], cfg.min_distance):
            continue
        if not is_unambiguous(observer, heading, target, cfg.min_gap):
            continue
        scene = Scene(cfg.size, observer, heading, Placed(target_shape, target))
        occupied = [observer, target]
        if layout is not None:
            moved = scene.with_target_moved().target.position
            if scene.layout() != layout or not _inside(moved, cfg):
                continue
            occupied.append(moved)
        spots = _place_distractors(rng, cfg, occupied, len(distractor_shapes))
        if spots is None:
            continue

        distractors = tuple(
            Placed(shape, spot) for shape, spot in zip(distractor_shapes, spots, strict=True)
        )
        return replace(scene, distractors=distractors)

    raise RuntimeError("could not place a scene; the config is probably too tight")


def _sample_shapes(rng: random.Random, n_distractors: int) -> tuple[Shape, list[Shape]]:
    target = Shape(rng.choice(KINDS), rng.choice(COLORS))
    # Distractors differ from the target in both colour and kind, so the
    # target's name picks out exactly one object.
    pool = [Shape(k, c) for k in KINDS for c in COLORS if k != target.kind and c != target.color]
    if n_distractors > len(pool):
        raise ValueError(f"at most {len(pool)} distractors are supported")
    return target, rng.sample(pool, n_distractors)


def _random_point(
    rng: random.Random, cfg: SceneConfig, quarter: tuple[bool, bool] | None = None
) -> Point:
    """A place in the image, or in one quarter of it, given as (on the right, at the bottom)."""
    lo, middle, hi = cfg.border, cfg.size / 2, cfg.size - cfg.border
    spans = [(lo, hi), (lo, hi)]
    if quarter is not None:
        spans = [(middle, hi) if far else (lo, middle) for far in quarter]
    return Point(*(round(rng.uniform(*span), 1) for span in spans))


def _inside(point: Point, cfg: SceneConfig) -> bool:
    lo, hi = cfg.border, cfg.size - cfg.border
    return lo <= point.x <= hi and lo <= point.y <= hi


def _random_heading(rng: random.Random, cfg: SceneConfig) -> float:
    if cfg.headings is None:
        return round(rng.uniform(0.0, 360.0), 1) % 360.0
    return float(rng.choice(cfg.headings))


def _clear_of(point: Point, others: list[Point], distance: float) -> bool:
    return all(math.hypot(point.x - o.x, point.y - o.y) >= distance for o in others)


def _place_distractors(
    rng: random.Random, cfg: SceneConfig, occupied: list[Point], count: int
) -> list[Point] | None:
    """Positions for ``count`` distractors, or None if one could not be placed."""
    spots: list[Point] = []
    for _ in range(count):
        for _ in range(_PLACEMENT_ATTEMPTS):
            candidate = _random_point(rng, cfg)
            if _clear_of(candidate, occupied + spots, cfg.min_distance):
                spots.append(candidate)
                break
        else:
            return None
    return spots
