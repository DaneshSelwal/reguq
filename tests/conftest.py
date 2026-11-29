import numpy as np
import pytest


def make_linear(n, rng, hetero=False, d=3):
    X = rng.uniform(-2, 2, size=(n, d))
    beta = np.arange(1, d + 1, dtype=float)
    noise_sd = 0.5 + np.abs(X[:, 0]) if hetero else 1.0
    y = X @ beta + noise_sd * rng.standard_normal(n)
    return X, y


@pytest.fixture
def linear_data():
    return make_linear


# ---- notebook-parity tests (tests/parity) are opt-in -------------------------------------------
# They need the pinned ``reguq[benchmark]`` environment: they run only with ``pytest -m parity`` and
# are not even collected when the benchmark packages are missing, so a plain ``reguq[dev]`` run
# stays green. (This lives here, not in tests/parity/conftest.py, because test modules import
# helpers with ``from conftest import ...``.)
import importlib.util  # noqa: E402

_BENCHMARK_DEPS = ("lightgbm", "matplotlib", "openpyxl", "seaborn", "properscoring")

if any(importlib.util.find_spec(m) is None for m in _BENCHMARK_DEPS):
    collect_ignore_glob = ["parity/test_*.py"]


def pytest_collection_modifyitems(config, items):
    if "parity" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="notebook parity test: run with `pytest -m parity`")
    for item in items:
        if item.get_closest_marker("parity"):
            item.add_marker(skip)
