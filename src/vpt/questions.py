"""Question templates and the items built from a scene."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from vpt.geometry import (
    OPTIONS,
    Axis,
    Frame,
    angular_disparity,
    is_congruent,
    pointing,
    relation,
)
from vpt.scenes import Scene

OBSERVER_NAME = "black arrow"
ARROW = "arrow"  # stands in for the frame in the control questions about the arrow itself


@dataclass(frozen=True)
class Template:
    """A question with two possible answers."""

    options: tuple[str, str]
    choices: tuple[str, str]  # how the question words each option
    text: str

    def ask(self, target: str, swapped: bool = False) -> str:
        """The question about one target. ``swapped`` names the second option first."""
        step = -1 if swapped else 1
        first, second = self.choices[::step]
        a, b = self.options[::step]
        question = self.text.format(
            observer=OBSERVER_NAME, target=target, first=first, second=second
        )
        return f"{question} Answer with one word: {a} or {b}."


_MAP = (
    "The image is a top-down map. Imagine you are standing at the {observer} "
    "and facing the way it points. "
)
_PERSON = (
    "The {observer} on this map shows where a person is standing and which way they are "
    "facing. From that person's point of view, "
)

TEMPLATES: dict[tuple[str, Axis], Template] = {
    (Frame.CAMERA.value, Axis.LATERAL): Template(
        OPTIONS[Frame.CAMERA, Axis.LATERAL],
        ("to the left", "to the right"),
        "In the image, is the {target} {first} or {second} of the {observer}?",
    ),
    (Frame.CAMERA.value, Axis.SAGITTAL): Template(
        OPTIONS[Frame.CAMERA, Axis.SAGITTAL],
        ("above", "below"),
        "In the image, is the {target} {first} or {second} the {observer}?",
    ),
    (Frame.OBSERVER.value, Axis.LATERAL): Template(
        OPTIONS[Frame.OBSERVER, Axis.LATERAL],
        ("on your left", "on your right"),
        _MAP + "Is the {target} {first} or {second}?",
    ),
    (Frame.OBSERVER.value, Axis.SAGITTAL): Template(
        OPTIONS[Frame.OBSERVER, Axis.SAGITTAL],
        ("in front of you", "behind you"),
        _MAP + "Is the {target} {first} or {second}?",
    ),
    # Control questions: can the model see which way the arrow points at all?
    (ARROW, Axis.LATERAL): Template(
        ("left", "right"),
        ("to the left", "to the right"),
        "In the image, does the {observer} point more {first} or more {second}?",
    ),
    (ARROW, Axis.SAGITTAL): Template(
        ("up", "down"),
        ("up", "down"),
        "In the image, does the {observer} point more {first} or more {second}?",
    ),
}

# The observer questions in other words, to see whether the answers hang on one phrasing.
REWORDED: dict[Axis, Template] = {
    Axis.LATERAL: Template(
        OPTIONS[Frame.OBSERVER, Axis.LATERAL],
        ("on their left", "on their right"),
        _PERSON + "is the {target} {first} or {second}?",
    ),
    Axis.SAGITTAL: Template(
        OPTIONS[Frame.OBSERVER, Axis.SAGITTAL],
        ("in front of them", "behind them"),
        _PERSON + "is the {target} {first} or {second}?",
    ),
}


@dataclass(frozen=True)
class Item:
    """One question about one scene, with its ground truth."""

    item_id: str
    scene_id: str
    image: str  # path relative to the dataset directory
    frame: str  # "camera", "observer", or "arrow" for the control questions
    axis: str
    question: str
    options: tuple[str, str]
    answer: str
    camera_relation: str  # the camera-frame answer on this axis
    observer_relation: str  # the observer-frame answer on this axis
    congruent: bool  # whether the two frames agree on this axis
    heading: float
    disparity: float  # degrees between the observer's heading and image "up"
    base_id: str = ""  # the scene this one is a version of
    version: str = "original"  # see Scene.versions
    wording: int = 1  # 2 for the observer questions in other words
    swapped: bool = False  # whether the question names the second option first

    @property
    def group(self) -> str:
        """Items with the same group show versions of one scene."""
        return self.base_id or self.scene_id

    def to_dict(self) -> dict:
        data = asdict(self)
        data["options"] = list(self.options)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Item:
        return cls(**{**data, "options": tuple(data["options"])})


def build_items(
    scene_id: str,
    image: str,
    scene: Scene,
    *,
    base_id: str = "",
    version: str = "original",
    swapped: bool = False,
    controls: bool = False,
) -> list[Item]:
    """The four questions for a scene, two frames x two axes.

    With ``controls``, also the observer questions in other words, and which way
    the arrow points wherever that is clear.
    """
    observer, heading, target = scene.observer, scene.heading, scene.target.position
    items = []
    for axis in Axis:
        camera = relation(Frame.CAMERA, axis, observer, heading, target)
        own = relation(Frame.OBSERVER, axis, observer, heading, target)
        asked = [
            (Frame.CAMERA.value, TEMPLATES[Frame.CAMERA.value, axis], camera, 1),
            (Frame.OBSERVER.value, TEMPLATES[Frame.OBSERVER.value, axis], own, 1),
        ]
        if controls:
            asked.append((Frame.OBSERVER.value, REWORDED[axis], own, 2))
            direction = pointing(axis, heading)
            if direction is not None:
                asked.append((ARROW, TEMPLATES[ARROW, axis], direction, 1))
        for frame, template, answer, wording in asked:
            suffix = "" if wording == 1 else f"-wording{wording}"
            items.append(
                Item(
                    item_id=f"{scene_id}-{frame}-{axis.value}{suffix}",
                    scene_id=scene_id,
                    image=image,
                    frame=frame,
                    axis=axis.value,
                    question=template.ask(scene.target.shape.label, swapped),
                    options=template.options,
                    answer=answer,
                    camera_relation=camera,
                    observer_relation=own,
                    congruent=is_congruent(axis, observer, heading, target),
                    heading=heading,
                    disparity=round(angular_disparity(heading), 1),
                    base_id=base_id,
                    version=version,
                    wording=wording,
                    swapped=swapped,
                )
            )
    return items
