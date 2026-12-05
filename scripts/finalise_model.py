"""Choose the final model and its decision threshold, using the validation set only.

The training run tunes each threshold for the best F1 on val. For the final app we may prefer a
different operating point, e.g. a lower ``damaged`` threshold so fewer hazards are missed
(CLAUDE.md §13: a missed hazard costs more than a false alarm). This script:

1. loads a trained checkpoint and re-predicts the **val** images (the test set is never loaded),
2. prints the recall / precision trade-off for a range of thresholds,
3. saves a copy of the checkpoint with the chosen thresholds and the reason
   (``<original name>_<suffix>.pt``; the original file is left untouched),
4. writes ``reports/final_model.json`` so the report can quote the decision.

Usage:

    bash scripts/mac_run.sh scripts/finalise_model.py \
        --checkpoint civiclens_mnv4_20261203_0025_input320_unfreeze_all.pt \
        --set damaged=0.30 --suffix t030 --reason "Damaged recall ~0.90 on val"
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from civiclens.config import load_config
from civiclens.data import master, splits
from civiclens.data.dataset import RoadDataset, build_transforms
from civiclens.model import builder
from civiclens.model.thresholds import final_labels, metrics
from civiclens.model.train import predict

SWEEP = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="file name under models_root")
    ap.add_argument("--set", action="append", default=[], help="label=threshold, e.g. damaged=0.30")
    ap.add_argument("--suffix", required=True, help="added to the new checkpoint's file name")
    ap.add_argument("--reason", required=True, help="why this threshold was chosen (saved in the checkpoint)")
    args = ap.parse_args()

    cfg = load_config()
    R = cfg["resolved"]
    src = R["models_root"] / args.checkpoint
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    keys = ckpt["label_keys"]

    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(keys))
    model.load_state_dict(ckpt["state_dict"])
    device = builder.best_device()
    model.to(device)

    df = master.load_master(R["master_csv"])
    df = df[splits.trainable(df, cfg)]
    val_df = df[df["split"] == "val"].reset_index(drop=True)  # test is never loaded here
    tf = build_transforms(ckpt["input_size"], ckpt["mean"], ckpt["std"], train=False)
    loader = DataLoader(RoadDataset(val_df, R["review_images_root"], keys, tf), batch_size=64, num_workers=4)
    probs, targets = predict(model, loader, device)

    tuned = dict(ckpt["thresholds"])
    print(f"{args.checkpoint}: {len(val_df)} val images, tuned thresholds {tuned}")
    print("\nthreshold  damaged_recall  damaged_precision  normal_recall  macro_f1")
    for t in SWEEP:
        m = metrics(final_labels(probs, {**tuned, "damaged": t}, keys), targets, keys)
        print(f"{t:9.2f}  {m['damaged_recall']:14.3f}  {m['damaged_precision']:17.3f}  "
              f"{m['normal_recall']:13.3f}  {m['macro_f1']:8.4f}")

    chosen = dict(tuned)
    for item in args.set:
        k, v = item.split("=", 1)
        if k not in keys:
            raise KeyError(f"Unknown label: {k}")
        chosen[k] = float(v)
    val_tuned = metrics(final_labels(probs, tuned, keys), targets, keys)
    val_chosen = metrics(final_labels(probs, chosen, keys), targets, keys)

    out = dict(ckpt)
    out.update({
        "thresholds": chosen,
        "val_metrics": val_chosen,
        "threshold_choice": {
            "tuned_on_val": tuned, "chosen": chosen, "reason": args.reason,
            "val_metrics_at_tuned": val_tuned, "source_checkpoint": args.checkpoint,
            "chosen_at": datetime.now().isoformat(timespec="seconds"),
        },
    })
    dst = src.with_name(f"{src.stem}_{args.suffix}.pt")
    torch.save(out, dst)

    summary = {"checkpoint": dst.name, "source_checkpoint": args.checkpoint, "model_name": ckpt["model_name"],
               "input_size": ckpt["input_size"], "thresholds": chosen, "tuned_thresholds": tuned,
               "reason": args.reason, "val_images": len(val_df), "val_metrics": val_chosen,
               "val_metrics_at_tuned": val_tuned}
    (R["reports_root"] / "final_model.json").write_text(json.dumps(summary, indent=2))
    print(f"\nChosen thresholds {chosen}")
    print(f"val at chosen: macro F1 {val_chosen['macro_f1']}, damaged recall {val_chosen['damaged_recall']}, "
          f"damaged precision {val_chosen['damaged_precision']}, normal recall {val_chosen['normal_recall']}")
    print(f"Saved {dst.name} and reports/final_model.json")
    assert np.isfinite(probs).all()


if __name__ == "__main__":
    main()
