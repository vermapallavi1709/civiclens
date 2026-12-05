"""Register the extra sources (5 Dec 2026) in master.csv, clean them and group near-duplicates.

Run on the Mac:  bash scripts/mac_run.sh scripts/add_sources.py

Safe to run again: existing image_ids are never overwritten, copies are skipped, and rejections
already in the review log are not repeated. A dated backup of master.csv is made first.
Splits are NOT assigned here; that happens after the human review (see README).
"""

from __future__ import annotations

import shutil
from datetime import datetime

import pandas as pd

from civiclens.config import load_config
from civiclens.data import master
from civiclens.data.extra_sources import clean_new_rows, register_source
from civiclens.labelling.reviews import merge_into_master

NEW_SOURCES = ["zenodo_normal_pothole", "mendeley_water_potholes"]


def main() -> None:
    cfg = load_config()
    R = cfg["resolved"]
    path = R["master_csv"]
    backup = path.with_name(f"master.csv.before_extra_sources_{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copy2(path, backup)
    print("Backup:", backup.name)

    merge_into_master(cfg)
    df = master.load_master(path)
    before = len(df)
    rows = []
    for name in NEW_SOURCES:
        r = register_source(name, cfg)
        print(f"{name}: {len(r):,} images found")
        rows += r
    df = master.add_rows(df, rows)
    new_ids = {r["image_id"] for r in rows} & set(df["image_id"])
    new_ids -= set(df.loc[(df["phash"] != "") & df["image_id"].isin(new_ids), "image_id"])  # already cleaned
    print(f"Added {len(df) - before:,} rows; {len(new_ids):,} to clean")
    master.save_master(df, path)

    if new_ids:
        df, counts = clean_new_rows(df, new_ids, cfg)
        master.save_master(df, path)
        merge_into_master(cfg)
        for k, v in counts.items():
            print(f"  {k}: {v:,}")

    df = master.load_master(path)
    new = df[df["source"].isin(NEW_SOURCES)]
    print("\nNew sources: count per source × label × status")
    lab = new["damaged"].map({1: "damaged", 0: "normal"})
    print(pd.crosstab([new["source"], lab], new["label_status"], margins=True))
    print("\nWhole sheet (category × source × status):")
    print(master.summary_table(df).to_string())
    problems = master.validate(df)
    print("\nValidation:", "OK" if not problems else problems)


if __name__ == "__main__":
    main()
