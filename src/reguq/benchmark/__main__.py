"""``python -m reguq.benchmark DATA_DIR OUT_DIR [--stages ...] [--models ...]``"""

from __future__ import annotations

import argparse
import logging

from .run import ALL_STAGES, CORE_MODELS, STAGES, run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m reguq.benchmark", description=__doc__)
    ap.add_argument("data_dir", help="folder with train.csv, test.csv and best_params.pkl/.json")
    ap.add_argument("out_dir", help="output folder (one sub-folder per notebook)")
    ap.add_argument(
        "--stages",
        default=",".join(STAGES),
        help=f"comma list of {ALL_STAGES} (default: all but nb1, which tunes for ~100 min and needs no best_params file)",
    )
    ap.add_argument(
        "--models", default=",".join(CORE_MODELS), help="comma list of notebook model names"
    )
    ap.add_argument(
        "--target-label", default=None, help="axis label for the target (default: CSV column name)"
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(a.data_dir, a.out_dir, a.stages.split(","), a.models.split(","), a.target_label)


if __name__ == "__main__":
    main()
