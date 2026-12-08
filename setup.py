"""Build hook for the vendored IBUG tree parsers (everything else is configured in pyproject.toml).

IBUG (Apache-2.0, see src/reguq/_vendor/VENDORED.md) needs two small C extensions. They are compiled
from IBUG's Cython sources (.pyx) at build time, so that the generated C matches the numpy headers of the
build (C generated against one numpy release does not compile against an older one). Without Cython the
shipped, pre-generated C sources are used. The extensions are optional: without a compiler reguq still installs, and only
``reguq._vendor.ibug`` (notebook 3's IBUG stage) is unavailable. Set REGUQ_REQUIRE_EXTENSIONS=1 (as the
release wheel builds do) to make a failed compilation an error instead of a warning.
"""

from __future__ import annotations

import os

_STRICT = os.environ.get("REGUQ_REQUIRE_EXTENSIONS") == "1"

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _OptionalBuildExt(build_ext):
    def run(self) -> None:
        try:
            super().run()
        except Exception as e:  # pragma: no cover - only without a C toolchain
            if _STRICT:
                raise
            print(f"warning: vendored IBUG extensions not built ({e}); IBUG will be unavailable")

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as e:  # pragma: no cover
            if _STRICT:
                raise
            print(f"warning: could not build {ext.name} ({e}); IBUG will be unavailable")

    def finalize_options(self) -> None:
        super().finalize_options()
        import numpy

        for ext in self.extensions:
            ext.include_dirs.append(numpy.get_include())


_SRC = os.path.join("src", "reguq", "_vendor", "ibug", "parsers")
try:
    from Cython.Build import cythonize

    _EXT = "pyx"
except ImportError:  # pragma: no cover - Cython is a build requirement; fallback for manual builds
    cythonize = None
    _EXT = "c"

ext_modules = [
    Extension(
        f"reguq._vendor.ibug.parsers.{name}",
        sources=[os.path.join(_SRC, f"{name}.{_EXT}")],
        libraries=["m"] if os.name == "posix" else [],
        extra_compile_args=["-O3"] if os.name == "posix" else [],
        optional=not _STRICT,
    )
    for name in ("_tree32", "_tree64")
]

if cythonize is not None:
    ext_modules = cythonize(ext_modules, compiler_directives={"language_level": "3"}, quiet=True)

setup(ext_modules=ext_modules, cmdclass={"build_ext": _OptionalBuildExt})
