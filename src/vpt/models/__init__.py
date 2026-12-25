"""Systems under test: reference baselines and model adapters."""

from __future__ import annotations

from vpt.models.base import Model
from vpt.models.baselines import CameraFrameModel, OracleModel, RandomModel

__all__ = ["CameraFrameModel", "Model", "OracleModel", "RandomModel", "build_model"]


def build_model(spec: str) -> Model:
    """Build a model from a short spec string.

    ``random``, ``camera-frame`` and ``oracle`` are reference baselines.
    ``hf:<model id>`` loads a Hugging Face model, and ``untrained:<model id>``
    the same network with random weights.
    """
    if spec == "random":
        return RandomModel()
    if spec == "camera-frame":
        return CameraFrameModel()
    if spec == "oracle":
        return OracleModel()
    if spec.startswith(("hf:", "untrained:")):
        from vpt.models.hf import HFModel

        kind, _, model_id = spec.partition(":")
        return HFModel(model_id, untrained=kind == "untrained")
    raise ValueError(f"unknown model spec: {spec!r}")
