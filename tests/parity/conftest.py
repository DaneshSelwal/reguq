"""Notebook-parity tests are opt-in: they need the pinned ``reguq[benchmark]`` environment.

They run only when asked for (``pytest -m parity``), and are not even collected when the benchmark
packages are missing, so a plain ``pip install reguq[dev]`` test run stays green.
"""

from __future__ import annotations

import importlib.util

import pytest

_BENCHMARK_DEPS = ("lightgbm", "matplotlib", "openpyxl", "seaborn", "properscoring")

if any(importlib.util.find_spec(m) is None for m in _BENCHMARK_DEPS):
    collect_ignore_glob = ["test_*.py"]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if "parity" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="notebook parity test: run with `pytest -m parity`")
    for item in items:
        if item.get_closest_marker("parity"):
            item.add_marker(skip)
