"""Run the current model on the newly added images, as a first guess for the human review.

Run on the Mac:  bash scripts/mac_run.sh scripts/prelabel_model.py [--checkpoint <file in models/>]

Images a person has already reviewed (or rejected) are skipped. The previous guesses file is kept
as ``model_prelabels.<old checkpoint>.csv``.

Writes ``data/model_prelabels.csv`` (next to master.csv): image_id, the model's damaged
probability and label at the app's threshold, the dataset folder label, and whether they agree.
The review page reads this file to show the model's guess and to put disagreements first.
master.csv is not changed. The model is not tuned on these images; it only proposes labels.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from civiclens.config import load_config
from civiclens.data import master
from civiclens.inference import load_predictor

NEW_SOURCES = ["zenodo_normal_pothole", "mendeley_water_potholes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="checkpoint file name in models/ (default: the app's model)")
    args = ap.parse_args()
    cfg = load_config()
    if args.checkpoint:
        cfg["inference"]["checkpoint"] = args.checkpoint
    R = cfg["resolved"]
    df = master.load_master(R["master_csv"])
    todo = df[df["source"].isin(NEW_SOURCES) & ~df["label_status"].isin(["reviewed", "rejected"])]
    todo = todo.reset_index(drop=True)
    P = load_predictor(cfg)
    di = P.label_keys.index("damaged")
    thr = P.thresholds["damaged"]
    print(f"{len(todo):,} images; model {P.info['checkpoint']}, damaged threshold {thr}")

    probs = []
    batch = 64
    root = R["review_images_root"]
    for i in tqdm(range(0, len(todo), batch), desc="Predicting"):
        ims = [np.array(ImageOps.exif_transpose(Image.open(root / p)).convert("RGB"))
               for p in todo["filepath"].iloc[i:i + batch]]
        probs.append(P.probabilities(ims)[:, di])
    p = np.concatenate(probs)

    out = pd.DataFrame({
        "image_id": todo["image_id"],
        "source": todo["source"],
        "split": todo["split"],
        "folder_label": np.where(todo["damaged"] == 1, "damaged", "normal"),
        "model_p_damaged": p.round(4),
        "model_label": np.where(p >= thr, "damaged", "normal"),
        "threshold": thr,
        "checkpoint": P.info["checkpoint"],
    })
    out["agree"] = out["folder_label"] == out["model_label"]
    path = R["data_root"] / "model_prelabels.csv"
    if path.exists():
        old = pd.read_csv(path, usecols=["checkpoint"], nrows=1)["checkpoint"].iloc[0]
        shutil.copy2(path, path.with_name(f"model_prelabels.{Path(old).stem}.csv"))
    out.to_csv(path, index=False)
    print("Saved", path)

    print("\nFolder label vs model label (rows = folder, columns = model):")
    print(pd.crosstab([out["source"], out["folder_label"]], out["model_label"], margins=True))
    print("\nAgreement per split (val/test: images the model did not train on):")
    print(out.groupby(out["split"].replace("", "none"))["agree"].agg(["mean", "size"]).round(3))
    print(f"\nAgree: {out['agree'].mean():.1%} ({int(out['agree'].sum()):,} of {len(out):,}); "
          f"disagree: {int((~out['agree']).sum()):,} to look at first")


if __name__ == "__main__":
    main()
