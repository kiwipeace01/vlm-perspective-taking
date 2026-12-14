"""Scene description and random sampling."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from vpt.geometry import (
    Point,
    forward_offset,
    mirror_heading,
    mirror_point,
    rightward_offset,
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


def sample_scene(rng: random.Random, cfg: SceneConfig | None = None) -> Scene:
    """Draw one scene by rejection sampling."""
    cfg = cfg or SceneConfig()
    target_shape, distractor_shapes = _sample_shapes(rng, cfg.n_distractors)

    for _ in range(_SCENE_ATTEMPTS):
        observer = _random_point(rng, cfg)
        target = _random_point(rng, cfg)
        heading = _random_heading(rng, cfg)

        if not _clear_of(target, [observer], cfg.min_distance):
            continue
        if not is_unambiguous(observer, heading, target, cfg.min_gap):
            continue
        spots = _place_distractors(rng, cfg, [observer, target], len(distractor_shapes))
        if spots is None:
            continue

        return Scene(
            size=cfg.size,
            observer=observer,
            heading=heading,
            target=Placed(target_shape, target),
            distractors=tuple(
                Placed(shape, spot) for shape, spot in zip(distractor_shapes, spots, strict=True)
            ),
        )

    raise RuntimeError("could not place a scene; the config is probably too tight")


def _sample_shapes(rng: random.Random, n_distractors: int) -> tuple[Shape, list[Shape]]:
    target = Shape(rng.choice(KINDS), rng.choice(COLORS))
    # Distractors differ from the target in both colour and kind, so the
    # target's name picks out exactly one object.
    pool = [Shape(k, c) for k in KINDS for c in COLORS if k != target.kind and c != target.color]
    if n_distractors > len(pool):
        raise ValueError(f"at most {len(pool)} distractors are supported")
    return target, rng.sample(pool, n_distractors)


def _random_point(rng: random.Random, cfg: SceneConfig) -> Point:
    lo, hi = cfg.border, cfg.size - cfg.border
    return Point(round(rng.uniform(lo, hi), 1), round(rng.uniform(lo, hi), 1))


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
