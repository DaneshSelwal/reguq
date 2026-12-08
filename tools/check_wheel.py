"""Check an installed reguq wheel: the compiled IBUG tree parsers are present and load.

Used as cibuildwheel's test command (pyproject.toml). The extension modules are loaded directly from their files,
so the check needs only numpy and not the optional packages that reguq._vendor.ibug imports at package level.
"""
from __future__ import annotations

import glob
import importlib.machinery
import importlib.util
import os
import sys

import reguq

parsers = os.path.join(os.path.dirname(reguq.__file__), "_vendor", "ibug", "parsers")
suffixes = importlib.machinery.EXTENSION_SUFFIXES
for name in ("_tree32", "_tree64"):
    files = [f for s in suffixes for f in glob.glob(os.path.join(parsers, name + s))]
    if not files:
        sys.exit(f"missing compiled extension {name} in {parsers}")
    spec = importlib.util.spec_from_file_location(f"reguq._vendor.ibug.parsers.{name}", files[0])
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    print(f"{name}: {os.path.basename(files[0])} loads")
print("reguq", reguq.__version__)
