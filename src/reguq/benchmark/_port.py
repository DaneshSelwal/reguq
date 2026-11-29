"""Settings of the ported notebook modules that follow the test-set size.

The notebooks compute ``N_BINS = max(2, min(10, n_test // 10))`` and
``COP_T_BURNIN = min(50, n_test // 2)`` before defining their functions, so
those values are baked into default arguments. :func:`configure` sets the
module constant and the matching defaults (parameters ``n_bins``,
``num_bins``, ``T_burnin``) for a given test size.
"""

from __future__ import annotations

import inspect
from types import ModuleType

DEFAULT_PARAMS = {"N_BINS": ("n_bins", "num_bins"), "COP_T_BURNIN": ("T_burnin",)}


def settings(n_test: int) -> dict[str, int]:
    return {"N_BINS": max(2, min(10, n_test // 10)), "COP_T_BURNIN": min(50, n_test // 2)}


def configure(module: ModuleType, n_test: int, target_label: str | None = None) -> None:
    values = settings(n_test)
    for const, value in values.items():
        if hasattr(module, const):
            setattr(module, const, value)
    if target_label is not None and hasattr(module, "TARGET_LABEL"):
        module.TARGET_LABEL = target_label  # type: ignore[attr-defined]
    for obj in list(vars(module).values()):
        funcs = (
            [obj]
            if inspect.isfunction(obj)
            else (
                [f for f in vars(obj).values() if inspect.isfunction(getattr(f, "__func__", f))]
                if inspect.isclass(obj) and obj.__module__ == module.__name__
                else []
            )
        )
        for f in funcs:
            f = getattr(f, "__func__", f)
            if f.__module__ != module.__name__ or not f.__defaults__:
                continue
            names = [
                p.name
                for p in inspect.signature(f).parameters.values()
                if p.default is not inspect.Parameter.empty
            ]
            defaults = list(f.__defaults__)
            for const, params in DEFAULT_PARAMS.items():
                for p in params:
                    if p in names:
                        defaults[names.index(p) - (len(names) - len(defaults))] = values[const]
            f.__defaults__ = tuple(defaults)
