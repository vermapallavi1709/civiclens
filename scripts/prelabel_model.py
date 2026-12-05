"""Run the current model on the newly added images, as a first guess for the human review.

Run on the Mac:  bash scripts/mac_run.sh scripts/prelabel_model.py

Writes ``data/model_prelabels.csv`` (next to master.csv): image_id, the model's damaged
probability and label at the app's threshold, the dataset folder label, and whether they agree.
The review page reads this file to show the model's guess and to put disagreements first.
master.csv is not changed. The model is not tuned on these images; it only proposes labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from civiclens.config import load_config
from civiclens.data import master
from civiclens.inference import load_predictor

NEW_SOURCES = ["zenodo_normal_pothole", "mendeley_water_potholes"]


def main() -> None:
    cfg = load_config()
    R = cfg["resolved"]
    df = master.load_master(R["master_csv"])
    todo = df[df["source"].isin(NEW_SOURCES) & (df["label_status"] != "rejected")].reset_index(drop=True)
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
        "folder_label": np.where(todo["damaged"] == 1, "damaged", "normal"),
        "model_p_damaged": p.round(4),
        "model_label": np.where(p >= thr, "damaged", "normal"),
        "threshold": thr,
        "checkpoint": P.info["checkpoint"],
    })
    out["agree"] = out["folder_label"] == out["model_label"]
    path = R["data_root"] / "model_prelabels.csv"
    out.to_csv(path, index=False)
    print("Saved", path)

    print("\nFolder label vs model label (rows = folder, columns = model):")
    print(pd.crosstab([out["source"], out["folder_label"]], out["model_label"], margins=True))
    print(f"\nAgree: {out['agree'].mean():.1%} ({int(out['agree'].sum()):,} of {len(out):,}); "
          f"disagree: {int((~out['agree']).sum()):,} to look at first")


if __name__ == "__main__":
    main()
