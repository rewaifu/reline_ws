"""What this runner runs on: the first question of anyone debugging a failure.

Half of "it works for me" is a different torch, a different reline or a machine
without a GPU, so the answer travels with every failed run (`failure.env`) and is
on `/health` — nobody has to ask the user for `pip list`.
"""

from __future__ import annotations

import platform
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from . import __version__

PACKAGES = ("reline", "resselt", "pepeline", "torch")


def _version_of(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "missing"


@cache
def cuda_available() -> bool:
    # imported here, not at the top: torch takes seconds to load, and the parts
    # of the package that never touch a model should not pay for it
    import torch

    return torch.cuda.is_available()


@cache
def environment() -> dict[str, str]:
    """Versions and the device. Blocking on the first call (it imports torch)."""
    return {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{package: _version_of(package) for package in PACKAGES},
        "device": "cuda" if cuda_available() else "cpu",
    }
