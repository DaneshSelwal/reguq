"""Figures of the sediment-load use case (docs/use-cases/sediment-load.md).

The numbers are read from the page's own "Results by method" table, so the figures and the table always agree.
Usage: python tools/use_case_figures.py        (needs matplotlib)
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "use-cases" / "sediment-load.md"
OUT = ROOT / "docs" / "figures" / "use-cases"
N_TEST = 365
THRESHOLD = 0.9 - 1.645 * math.sqrt(0.09 / N_TEST)  # lowest coverage consistent with 90 % on 365 points

FAMILY = {  # colour by method family
    "split": "conformal", "normalized": "conformal", "cqr": "conformal", "cv_plus": "conformal", "jab": "conformal",
    "nexcp": "conformal", "aci": "online", "dtaci": "online", "sf_ogd": "online", "saocp": "online",
    "nexcp_online": "online", "acp": "online", "multi_quantile": "model", "ngboost": "model", "ibug": "model",
    "card": "model", "hcm": "model", "treeffuser": "model",
}
COLOR = {"conformal": "#2a78d6", "online": "#1baf7a", "model": "#eb6834"}
LABEL = {"conformal": "split and resampling conformal", "online": "online and adaptive conformal",
         "model": "quantile and probabilistic models"}
GREEN, ORANGE, INK = "#1baf7a", "#eb6834", "#333333"

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.titleweight": "normal", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 11})


def num(s: str) -> float:
    return float(s.replace(",", "").strip())


def read_table() -> list[dict]:
    text = PAGE.read_text(encoding="utf-8")
    block = text.split("## Results by method", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in block.splitlines():
        m = re.match(r"\|\s*`(\w+)`\s*\|(.+)\|\s*$", line)
        if m:
            c = [x.strip() for x in m.group(2).split("|")]
            lo, hi = (num(x) for x in c[2].split("–"))
            rows.append({"method": m.group(1), "models": int(c[0]), "coverage": num(c[1]), "lo": lo, "hi": hi,
                         "width": num(c[3]), "score": num(c[4])})
    return rows


def coverage_figure(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["coverage"])
    fig, ax = plt.subplots(figsize=(13, 7.2))
    y = range(len(rows))
    cols = [GREEN if r["coverage"] >= THRESHOLD else ORANGE for r in rows]
    ax.axvspan(THRESHOLD * 100, 100, color=GREEN, alpha=0.10, lw=0)
    ax.barh(y, [100 * r["coverage"] for r in rows], color=cols, height=0.62)
    ax.errorbar([100 * r["coverage"] for r in rows], y,
                xerr=[[100 * (r["coverage"] - r["lo"]) for r in rows], [100 * (r["hi"] - r["coverage"]) for r in rows]],
                fmt="none", ecolor=INK, elinewidth=1.1, capsize=3)
    for i, r in enumerate(rows):  # value at the start of the bar, clear of the range line
        ax.text(60.4, i, f"{100 * r['coverage']:.1f}%", va="center", ha="left", fontsize=10, color="white",
                fontweight="bold")
    ax.axvline(90, color=INK, ls="--", lw=1.2)
    ax.text(90.3, len(rows) - 0.4, "90% target", fontsize=10, color=INK)
    ax.set_yticks(list(y), [f"{r['method']}  ({r['models']})" for r in rows])
    ax.set_xlim(60, 100)
    ax.set_xlabel("coverage of the 90% interval on the 365 test days (%): mean over the models, line = range")
    ax.set_title(f"Coverage by method · green bars reach the validity threshold of {100 * THRESHOLD:.1f}%",
                 loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "sediment_coverage.png", dpi=150)
    plt.close(fig)


def width_score_figure(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: -r["score"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True)
    y = list(range(len(rows)))
    cols = [COLOR[FAMILY[r["method"]]] for r in rows]
    for ax, key, title, xl in [
        (axs[0], "width", "Median width of the interval", "median width (target units): narrower is sharper"),
        (axs[1], "score", "Median interval (Winkler) score", "median interval score (target units): lower is better"),
    ]:
        b = ax.barh(y, [r[key] for r in rows], color=cols, height=0.62)
        ax.bar_label(b, labels=[f"{r[key]:,.0f}" for r in rows], padding=3, fontsize=10)
        ax.set_xlim(0, 1.17 * max(r[key] for r in rows))
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(xl)
    axs[0].set_yticks(y, [r["method"] for r in rows])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[f]) for f in COLOR]
    fig.legend(handles, [LABEL[f] for f in COLOR], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "sediment_width_score.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_table()
    assert len(rows) == 18, f"expected 18 methods, read {len(rows)}"
    coverage_figure(rows)
    width_score_figure(rows)
    print(f"{len(rows)} methods -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
