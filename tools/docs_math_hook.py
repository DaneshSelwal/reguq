r"""MkDocs hook: show the maths of the docstrings as formulas in the API reference.

The docstrings write maths the Sphinx way, ``:math:`x``` inline and ``.. math::`` for displayed
formulas. mkdocstrings passes both through as plain text, so readers would see raw LaTeX. This hook
wraps them in the ``arithmatex`` elements that MathJax typesets on every other page.
"""

from __future__ import annotations

import re

_INLINE = re.compile(r":math:<code>(.+?)</code>", re.S)
_BLOCK = re.compile(r"<p>\.\. math::\s*(.+?)</p>", re.S)


def on_page_content(html: str, **_: object) -> str:
    # Functions as replacements: LaTeX backslashes must not be read as regex escapes.
    html = _BLOCK.sub(lambda m: f'<div class="arithmatex">\\[{m.group(1).strip()}\\]</div>', html)
    return _INLINE.sub(lambda m: f'<span class="arithmatex">\\({m.group(1)}\\)</span>', html)
