"""Build hook for the vendored IBUG tree parsers (everything else is configured in pyproject.toml).

IBUG (Apache-2.0, see src/reguq/_vendor/VENDORED.md) needs two small C extensions. Its repository
ships the Cython-generated C sources, so no Cython is needed here, only a C compiler and numpy's
headers. The extensions are optional: without a compiler reguq still installs, and only
``reguq._vendor.ibug`` (notebook 3's IBUG stage) is unavailable.
"""

from __future__ import annotations

import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _OptionalBuildExt(build_ext):
    def run(self) -> None:
        try:
            super().run()
        except Exception as e:  # pragma: no cover - only without a C toolchain
            print(f"warning: vendored IBUG extensions not built ({e}); IBUG will be unavailable")

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as e:  # pragma: no cover
            print(f"warning: could not build {ext.name} ({e}); IBUG will be unavailable")

    def finalize_options(self) -> None:
        super().finalize_options()
        import numpy

        for ext in self.extensions:
            ext.include_dirs.append(numpy.get_include())


_SRC = os.path.join("src", "reguq", "_vendor", "ibug", "parsers")
ext_modules = [
    Extension(
        f"reguq._vendor.ibug.parsers.{name}",
        sources=[os.path.join(_SRC, f"{name}.c")],
        libraries=["m"] if os.name == "posix" else [],
        extra_compile_args=["-O3"] if os.name == "posix" else [],
        optional=True,
    )
    for name in ("_tree32", "_tree64")
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": _OptionalBuildExt})
