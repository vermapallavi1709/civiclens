"""Extra image sources added on 5 Dec 2026 to widen the training data beyond RDD2022 dashcam views.

RDD2022 India photos are all taken from a car looking ahead. Citizens upload close-up phone photos,
often of water-filled potholes, which the first model had never seen. Two CC BY 4.0 sources are
added (settings in ``config.yaml`` → ``sources``):

- ``zenodo_normal_pothole``: 2,500 pothole + 2,500 normal-road photos (Neha Tanwar, VIT-AP
  University). Labels come from the dataset's folders, so every image is reviewed by a person
  before training (some are web images with stock watermarks, or not road photos at all).
- ``mendeley_water_potholes``: 713 phone photos of water-filled and dry potholes from the UK
  (Dib, Sirlantzis, Howells 2023), each with pothole boxes, so ``damaged`` is trusted (``auto``).

Steps, mirroring the RDD2022 pipeline:

1. ``register_source`` copies each image from ``data/raw/<source>/extracted`` to ``images/`` with a
   new ``image_id`` (into data_root and into the local review copy) and builds master rows.
2. ``clean_new_rows`` scans size + phash, rejects unusable images and exact copies, rejects images
   that are near-duplicates of rows already in a frozen split (so nothing leaks into test), and
   groups the remaining near-duplicates. Rejections go through the review log like notebook 04.

Splitting the new rows happens later, after the human review (``splits.assign_splits_to_new``).
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

from civiclens.data import clean
from civiclens.data.master import LABEL_KEYS
from civiclens.labelling.reviews import append_review


def _boxes(xml_path: Path) -> list[tuple[str, float]]:
    """``(class name, box area in px)`` for each object in a Pascal VOC file."""
    out = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append(((obj.findtext("name") or "").strip().lower(), max(0.0, x2 - x1) * max(0.0, y2 - y1)))
    return out


def register_source(name: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy one source's images into ``images/`` and return their master rows (not yet saved)."""
    s = cfg["sources"][name]
    R = cfg["resolved"]
    raw = Path(R["review_images_root"]) / "raw" / name / "extracted"
    dests = [Path(R["images_dir"]), Path(R["review_images_root"]) / "images"]
    for d in dests:
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for folder, lab in s["folders"].items():
        files = sorted((raw / folder).glob("*.jpg"), key=lambda p: (len(p.stem), p.stem))
        for f in files:
            image_id = f"{s['id_prefix']}_{lab['tag']}_{f.stem.lower().replace('-', '_')}"
            for d in dests:
                target = d / f"{image_id}.jpg"
                if not target.exists():
                    shutil.copy2(f, target)
            notes = f"folder={folder}; file={f.name}"
            if lab.get("xml_dir"):
                boxes = _boxes(raw / lab["xml_dir"] / f"{f.stem}.xml")
                notes += f"; boxes={len(boxes)}"
            rows.append({
                "image_id": image_id,
                "filepath": f"images/{image_id}.jpg",
                "source": name,
                "source_url": s["source_url"],
                "licence": s["licence"],
                "group_id": image_id,
                "damaged": int(lab["damaged"]),
                "normal": int(lab["normal"]),
                "damage_level": lab.get("damage_level", ""),
                "label_status": lab["label_status"],
                "notes": notes,
            })
    return rows


def clean_new_rows(df: pd.DataFrame, new_ids: set[str], cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Scan the new rows, log rejections, group near-duplicates. Returns ``(df, counts)``.

    ``df`` must already contain the new rows. Rejections are written to the review log; call
    ``merge_into_master`` afterwards so they are applied to the sheet.
    """
    R = cfg["resolved"]
    thr = cfg["cleaning"]["phash_hamming_threshold"]
    new_mask = df["image_id"].isin(new_ids)
    scan = clean.scan_images(df[new_mask], R["review_images_root"], cfg["cleaning"]["min_short_side"])
    df = clean.apply_scan(df, scan)
    counts = {"too small / unreadable": clean.reject_problems(scan, df, R["reviews_csv"])}
    bad = set(scan.loc[scan["problem"] != "", "image_id"])

    def reject(iid: str, why: str) -> None:
        r = df.loc[df["image_id"] == iid].iloc[0]
        append_review(R["reviews_csv"], iid, "reject", {k: int(r[k]) for k in LABEL_KEYS},
                      r["damage_level"], r["water_level"], notes=f"{clean.CLEAN_NOTE}: {why}")

    # Near-duplicates of rows already in a frozen split: reject (they would leak across splits).
    split_rows = df[df["split"].isin(["train", "val", "test"]) & (df["phash"] != "")]
    cand = df[new_mask & (df["phash"] != "") & ~df["image_id"].isin(bad)]
    both = pd.concat([split_rows, cand])
    pairs = clean.hamming_pairs(both["phash"].tolist(), thr)
    ids = both["image_id"].tolist()
    n_split = len(split_rows)
    leak = {ids[j]: ids[i] for i, j, _ in pairs if i < n_split <= j}
    for iid, twin in leak.items():
        reject(iid, f"near-duplicate of {twin} (already in a split)")
    counts["near-duplicate of an already-split image"] = len(leak)

    # Exact copies among the new rows (distance 0): keep the first, reject the rest.
    cand = cand[~cand["image_id"].isin(leak)]
    first: dict[str, str] = {}
    copies = 0
    for iid, ph in zip(cand["image_id"], cand["phash"]):
        if ph in first:
            reject(iid, f"exact copy of {first[ph]}")
            copies += 1
        else:
            first[ph] = iid
    counts["exact copy within the new images"] = copies

    # Remaining near-duplicates among the new rows share one group_id (kept in one split later).
    keep = df["image_id"].isin(set(first.values()))
    gid, pairs_df = clean.near_duplicate_groups(df[keep].copy(), thr)
    df.loc[gid.index, "group_id"] = gid
    counts["near-duplicate pairs grouped"] = len(pairs_df)
    return df, counts
