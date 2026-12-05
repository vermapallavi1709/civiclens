"""Give the rows added on 5 Dec 2026 their own frozen 70/15/15 split (old splits stay as they are).

Run on the Mac:  bash scripts/mac_run.sh scripts/split_new_rows.py [--write]

New rows = the two phone-photo sources, plus reviewed RDD India normal photos that had no split
yet. The split is fixed per image *now*, before the review is finished, so a test image can never
drift into training in a later round. Labels used for stratifying are the folder labels; whether a
row is actually used for training is decided at training time (``splits.trainable``).

Without ``--write`` it only prints what it would do. With ``--write`` it backs up master.csv first.
"""

from __future__ import annotations

import copy
import shutil
import sys
from datetime import datetime

import pandas as pd

from civiclens.config import load_config
from civiclens.data import master, splits
from civiclens.labelling.reviews import merge_into_master

NEW_SOURCES = ["zenodo_normal_pothole", "mendeley_water_potholes"]


def main() -> None:
    write = "--write" in sys.argv
    cfg = load_config()
    path = cfg["resolved"]["master_csv"]
    if write:
        merge_into_master(cfg)
    df = master.load_master(path)
    unsplit = (df["split"] == "") & (df["label_status"] != "rejected")
    new = unsplit & (df["source"].isin(NEW_SOURCES)
                     | ((df["source"] == "rdd2022_india") & (df["label_status"] == "reviewed")))
    old_groups = set(df.loc[df["split"].isin(["train", "val", "test"]), "group_id"])
    clash = new & df["group_id"].isin(old_groups)
    print(f"{int(new.sum()):,} new rows; {int(clash.sum())} share a group with split rows (left out)")
    new_ids = set(df.loc[new & ~clash, "image_id"])

    # Folder labels are only used to stratify here, so every new row's label counts as trusted.
    c = copy.deepcopy(cfg)
    c["labels"]["trusted_statuses"] = {k: ["auto", "reviewed"] for k in splits.active_labels(cfg)}
    out = splits.assign_splits_to_new(df, new_ids, c)

    changed = out[df["split"] != out["split"]]
    lab = changed["damaged"].map({1: "damaged", 0: "normal"})
    print(pd.crosstab([changed["source"], lab], changed["split"], margins=True))
    print(f"{len(new_ids) - len(changed):,} new rows left without a split (category cap)")
    table, problems = splits.split_report(out, c)
    print("\nWhole split (new and old):\n", table)
    print("Problems:", problems or "none")
    if (df.loc[df["split"] != "", "split"] != out.loc[df["split"] != "", "split"]).any():
        raise RuntimeError("An existing split changed; not saving.")
    if write:
        backup = path.with_name(f"master.csv.before_new_splits_{datetime.now():%Y%m%d_%H%M%S}")
        shutil.copy2(path, backup)
        master.save_master(out, path)
        print("Saved; backup", backup.name)
    else:
        print("\nDry run: nothing saved. Add --write to save.")


if __name__ == "__main__":
    main()
