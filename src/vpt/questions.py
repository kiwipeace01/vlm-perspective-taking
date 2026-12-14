"""Question templates and the items built from a scene."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from vpt.geometry import OPTIONS, Axis, Frame, angular_disparity, is_congruent, relation
from vpt.scenes import Scene

OBSERVER_NAME = "black arrow"

_MAP_PREAMBLE = (
    "The image is a top-down map. Imagine you are standing at the {observer} "
    "and facing the way it points. "
)

TEMPLATES: dict[tuple[Frame, Axis], str] = {
    (Frame.CAMERA, Axis.LATERAL): (
        "In the image, is the {target} to the left or to the right of the {observer}? "
        "Answer with one word: left or right."
    ),
    (Frame.CAMERA, Axis.SAGITTAL): (
        "In the image, is the {target} above or below the {observer}? "
        "Answer with one word: above or below."
    ),
    (Frame.OBSERVER, Axis.LATERAL): (
        _MAP_PREAMBLE + "Is the {target} on your left or on your right? "
        "Answer with one word: left or right."
    ),
    (Frame.OBSERVER, Axis.SAGITTAL): (
        _MAP_PREAMBLE + "Is the {target} in front of you or behind you? "
        "Answer with one word: front or behind."
    ),
}


@dataclass(frozen=True)
class Item:
    """One question about one scene, with its ground truth."""

    item_id: str
    scene_id: str
    image: str  # path relative to the dataset directory
    frame: str
    axis: str
    question: str
    options: tuple[str, str]
    answer: str
    camera_relation: str  # the camera-frame answer on this axis
    observer_relation: str  # the observer-frame answer on this axis
    congruent: bool  # whether the two frames agree on this axis
    heading: float
    disparity: float  # degrees between the observer's heading and image "up"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["options"] = list(self.options)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Item:
        return cls(**{**data, "options": tuple(data["options"])})


def build_items(scene_id: str, image: str, scene: Scene) -> list[Item]:
    """All four questions (two frames x two axes) for a scene."""
    observer, heading, target = scene.observer, scene.heading, scene.target.position
    items = []
    for axis in Axis:
        camera = relation(Frame.CAMERA, axis, observer, heading, target)
        own = relation(Frame.OBSERVER, axis, observer, heading, target)
        congruent = is_congruent(axis, observer, heading, target)
        for frame in Frame:
            items.append(
                Item(
                    item_id=f"{scene_id}-{frame.value}-{axis.value}",
                    scene_id=scene_id,
                    image=image,
                    frame=frame.value,
                    axis=axis.value,
                    question=TEMPLATES[frame, axis].format(
                        target=scene.target.shape.label, observer=OBSERVER_NAME
                    ),
                    options=OPTIONS[frame, axis],
                    answer=camera if frame is Frame.CAMERA else own,
                    camera_relation=camera,
                    observer_relation=own,
                    congruent=congruent,
                    heading=heading,
                    disparity=round(angular_disparity(heading), 1),
                )
            )
    return items
