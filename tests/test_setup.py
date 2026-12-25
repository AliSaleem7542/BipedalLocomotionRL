"""M0: the project environment is isolated, complete and CPU-only."""
import importlib
import sys

import pytest


def test_running_inside_a_virtualenv():
    assert sys.prefix != sys.base_prefix


@pytest.mark.parametrize(
    "name",
    ["mujoco", "gymnasium", "stable_baselines3", "torch", "numpy",
     "matplotlib", "tensorboard", "yaml", "psutil"],
)
def test_dependency_imports(name):
    importlib.import_module(name)


def test_torch_is_cpu_build():
    import torch

    assert torch.version.cuda is None
