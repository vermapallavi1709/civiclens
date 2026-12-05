"""Compare two checkpoints on val only (the test set is never loaded).

Run on the Mac:  bash scripts/mac_run.sh scripts/compare_models.py <old checkpoint> <new checkpoint>

Three val groups, reported separately:
- "val 3 Dec": the original frozen val split (dashcam photos, reviewed labels). Unchanged since 3 Dec.
- "val new: <source>": val rows added on 5 Dec. Phone-photo labels are the dataset folder labels
  until a person reviews them, so those numbers are approximate.
Each model uses its own damaged threshold from its checkpoint.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from civiclens.config import load_config
from civiclens.data import master
from civiclens.inference.predictor import _cached_predictor


def probs(P, paths: list, batch: int = 64) -> np.ndarray:
    di = P.label_keys.index("damaged")
    out = []
    for i in range(0, len(paths), batch):
        ims = [np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for p in paths[i:i + batch]]
        out.append(P.probabilities(ims)[:, di])
    return np.concatenate(out) if out else np.zeros(0)


def main() -> None:
    old_ck, new_ck = sys.argv[1], sys.argv[2]
    cfg = load_config()
    R = cfg["resolved"]
    df = master.load_master(R["master_csv"])
    backups = sorted(R["master_csv"].parent.glob("master.csv.before_new_splits_*"))
    old_val_ids = set(master.load_master(backups[0]).query("split == 'val'")["image_id"])
    val = df[(df["split"] == "val") & (df["label_status"] != "rejected")].copy()
    val["group"] = np.where(val["image_id"].isin(old_val_ids), "val 3 Dec (dashcam, reviewed)",
                            "val new: " + val["source"])
    paths = [R["review_images_root"] / p for p in val["filepath"]]
    y = val["damaged"].to_numpy()

    rows = []
    for name, ck in [("old", old_ck), ("new", new_ck)]:
        P = _cached_predictor(str(R["models_root"] / ck), "cpu")
        thr = P.thresholds["damaged"]
        p = probs(P, paths)
        val[f"p_{name}"] = p
        for g, idx in val.groupby("group").indices.items():
            yt, pp = y[idx], p[idx] >= thr
            pr, rc, f1, _ = precision_recall_fscore_support(yt, pp, average="binary", zero_division=0)
            rows.append({"model": name, "group": g, "n": len(idx), "damaged": int(yt.sum()),
                         "threshold": thr, "accuracy": round(float((yt == pp).mean()), 3),
                         "damaged_recall": round(rc, 3), "damaged_precision": round(pr, 3),
                         "normal_correct": round(float((~pp[yt == 0]).mean()), 3) if (yt == 0).any() else None,
                         "auc": round(roc_auc_score(yt, p[idx]), 3) if 0 < yt.sum() < len(yt) else None})
    res = pd.DataFrame(rows).sort_values(["group", "model"])
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    out = R["reports_root"] / f"compare_{old_ck.removesuffix('.pt')}_vs_{new_ck.removesuffix('.pt')}.csv"
    res.to_csv(out, index=False)
    val[["image_id", "group", "damaged", "p_old", "p_new"]].to_csv(out.with_suffix(".per_image.csv"), index=False)
    print("Saved", out.name)

    ups = sorted((R["review_images_root"] / "uploads").glob("*"))
    if ups:
        print("\nPhotos uploaded in the app (damaged probability):")
        for name, ck in [("old", old_ck), ("new", new_ck)]:
            P = _cached_predictor(str(R["models_root"] / ck), "cpu")
            print(f"  {name} (threshold {P.thresholds['damaged']}):",
                  {u.name: round(float(v), 2) for u, v in zip(ups, probs(P, ups))})


if __name__ == "__main__":
    main()
