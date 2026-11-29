"""Excel output in the notebooks' layout.

The notebooks append to one workbook per model and stage: a file is created
with an empty ``Sheet1`` (``pd.DataFrame().to_excel``), then each function
adds its sheets; a name already taken gets ``_1``, ``_2``... and tables are
written row by row with ``dataframe_to_rows`` (header + values, no index).
:class:`NotebookWorkbook` does the same, so a reguq workbook has the same sheet
names, order and cells as the notebook's.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd


class NotebookWorkbook:
    """An openpyxl workbook opened (or created like the notebooks do) at ``path``."""

    def __init__(self, path: str | Path, fresh_name: str = "Sheet1") -> None:
        from openpyxl import Workbook, load_workbook

        self.path = Path(path)
        if self.path.exists():
            self.wb = load_workbook(self.path)
        else:
            self.wb = Workbook()
            self.wb.active.title = fresh_name

    # ------------------------------------------------------------ names
    def unique(self, name: str, style: str = "_{i}") -> str:
        """``name`` or ``name_1``, ``name_2``... (``style`` as used by the calling notebook)."""
        cand, i = name, 1
        while cand in self.wb.sheetnames:
            cand = name + style.format(i=i)
            i += 1
        return cand

    # ----------------------------------------------------------- sheets
    def table(
        self, name: str, df: pd.DataFrame, index: int | None = None, style: str = "_{i}"
    ) -> str:
        from openpyxl.utils.dataframe import dataframe_to_rows

        sn = self.unique(name, style)
        ws = self.wb.create_sheet(sn, index) if index is not None else self.wb.create_sheet(sn)
        for r, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
            for c, val in enumerate(row, 1):
                ws.cell(row=r, column=c, value=_cell(val))
        return sn

    def rows(self, name: str, rows: list[list[Any]], style: str = "_{i}") -> str:
        sn = self.unique(name, style)
        ws = self.wb.create_sheet(sn)
        for row in rows:
            ws.append([_cell(v) for v in row])
        return sn

    def image(self, name: str, fig: Any, anchor: str = "A1", style: str = "_{i}") -> str:
        """A sheet holding one matplotlib figure as PNG (the notebooks' plot sheets)."""
        from openpyxl.drawing.image import Image

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        sn = self.unique(name, style)
        ws = self.wb.create_sheet(sn)
        ws.add_image(Image(buf), anchor)
        _close(fig)
        return sn

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wb.save(self.path)
        return self.path


def _cell(v: Any) -> Any:
    try:
        import numpy as np

        if isinstance(v, np.generic):
            return v.item()
    except ImportError:  # pragma: no cover
        pass
    return v


def _close(fig: Any) -> None:
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except ImportError:  # pragma: no cover
        pass
