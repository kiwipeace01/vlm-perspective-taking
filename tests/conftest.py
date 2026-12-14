from __future__ import annotations

import pytest

from vpt.dataset import generate


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory):
    """A small generated dataset shared by the tests that need one."""
    out = tmp_path_factory.mktemp("dataset")
    generate(out, n_scenes=120, seed=7)
    return out
