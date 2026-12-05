"""Train on the Mac (Apple GPU) with the same code as notebook 06.

Labels and splits come from master.csv on Google Drive; images from the local copy in ./data.
Checkpoints go to Drive (models/) and every run is appended to Drive reports/runs.csv, exactly as
in Colab, so Mac and Colab runs can be compared in one table (the ``device`` column says which).

Usage (one change per experiment):

    bash scripts/train_local.sh --note input320 --set model.input_size=320
    bash scripts/train_local.sh --note unfreeze_all --set train.phase2.unfreeze_blocks=5
"""

from __future__ import annotations

import argparse

import yaml
from torch.utils.data import DataLoader

from civiclens.config import load_config, set_seed
from civiclens.data import master, splits
from civiclens.data.dataset import RoadDataset, build_transforms
from civiclens.model import builder
from civiclens.model.train import finish_run, train_model


def apply_override(cfg: dict, item: str) -> None:
    """``a.b.c=value`` → cfg["a"]["b"]["c"] = value (value parsed as YAML: numbers stay numbers)."""
    key, value = item.split("=", 1)
    *path, last = key.split(".")
    node = cfg
    for p in path:
        node = node[p]
    if last not in node:
        raise KeyError(f"Unknown setting: {key}")
    node[last] = yaml.safe_load(value)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", required=True, help="short description, used in the checkpoint name")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. model.input_size=320")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config()
    for item in args.set:
        apply_override(cfg, item)
    cfg["train"]["num_workers"] = args.workers
    set_seed(cfg["seed"])
    R = cfg["resolved"]
    device = builder.best_device()
    label_keys = splits.active_labels(cfg)

    df = master.load_master(R["master_csv"])
    df = df[splits.trainable(df, cfg)]
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)  # test is never loaded here
    print(f"{args.note}: device {device}, train {len(train_df)}, val {len(val_df)}, overrides {args.set}")

    model = builder.build_model(cfg, num_labels=len(label_keys))
    mean, std = builder.normalisation(model)
    size, tc = cfg["model"]["input_size"], cfg["train"]
    root = R["review_images_root"]
    train_ds = RoadDataset(train_df, root, label_keys,
                           build_transforms(size, mean, std, train=True, strength=tc["augmentation"]))
    val_ds = RoadDataset(val_df, root, label_keys, build_transforms(size, mean, std, train=False))
    kw = dict(batch_size=tc["batch_size"], num_workers=tc["num_workers"], persistent_workers=tc["num_workers"] > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)

    model, history = train_model(model, train_loader, val_loader, label_keys, cfg, device, train_ds.targets)
    thresholds, val, ckpt = finish_run(model, val_loader, label_keys, cfg, device, history, args.note, mean, std)
    print(f"RESULT {args.note}: val macro F1 {val['macro_f1']}  damaged recall {val['damaged_recall']}  "
          f"damaged precision {val['damaged_precision']}  thresholds {thresholds}  -> {ckpt.name}")


if __name__ == "__main__":
    main()
