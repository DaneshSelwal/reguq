"""Stand-in for ``optunahub`` with the one module notebook 1 loads, served from the vendored copy.

``optunahub.load_module("samplers/auto_sampler")`` downloads the sampler from the OptunaHub registry
at run time, so its code can change between runs. reguq ships the version notebook 1 ran with
(optunahub-registry commit c6f1e05, 2026-09-08; see VENDORED.md) and returns it here instead.
"""

from __future__ import annotations

import importlib
from types import ModuleType

_VENDORED = {"samplers/auto_sampler": "reguq._vendor.optunahub_auto_sampler"}


def load_module(package: str, *args: object, **kwargs: object) -> ModuleType:
    try:
        return importlib.import_module(_VENDORED[package])
    except KeyError:
        raise KeyError(f"{package!r} is not vendored in reguq; vendored: {sorted(_VENDORED)}") from None
