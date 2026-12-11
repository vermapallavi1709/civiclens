"""Evaluate the final model on one split (the Mac version of notebook 07).

    bash scripts/mac_run.sh scripts/evaluate.py val            # rehearsal, repeat as often as needed
    bash scripts/mac_run.sh scripts/evaluate.py test --final   # the real one: works ONCE
    bash scripts/mac_run.sh scripts/evaluate.py ext_own        # your own phone photos
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # save charts to files, no windows

import pandas as pd  # noqa: E402

from civiclens.config import load_config  # noqa: E402
from civiclens.evaluation import SPLITS, run_evaluation, summary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=SPLITS)
    ap.add_argument("--final", action="store_true", help="needed for the one-time test run")
    args = ap.parse_args()
    cfg = load_config()
    result = run_evaluation(args.split, cfg, final=args.final)
    out = cfg["resolved"]["reports_root"] / "evaluation" / args.split
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(f"{args.split}: {result['images']} images, {result['checkpoint']}\n")
    print(summary(result).to_string())
    print("\n95% range at the app threshold:", result["confidence_95"])
    print("Quality gate would ask for a new photo:", result["quality_gate"], "\n")
    print(pd.read_csv(out / "slices.csv").to_string(index=False))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
