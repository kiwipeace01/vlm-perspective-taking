from __future__ import annotations

import pytest

from vpt.dataset import generate


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory):
    """A small generated dataset shared by the tests that need one."""
    out = tmp_path_factory.mktemp("dataset")
    generate(out, n_scenes=120, seed=7)
    return out


@pytest.fixture(scope="session")
def balanced_dir(tmp_path_factory):
    """A small balanced dataset: 32 scenes in four versions each."""
    out = tmp_path_factory.mktemp("balanced")
    generate(out, n_scenes=32, seed=3, balanced=True)
    return out


@pytest.fixture(scope="session")
def tiny_vlm(tmp_path_factory):
    """Path to a tiny random vision-language model. Skips without the ``hf`` extra."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tiny_vlm import build_tiny_vlm

    path = tmp_path_factory.mktemp("tiny-vlm")
    build_tiny_vlm(path)
    return path
