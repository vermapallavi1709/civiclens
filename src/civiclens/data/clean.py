"""Cleaning and near-duplicate grouping (CLAUDE.md §6 step 5, notebook 04).

Three steps:

1. ``scan_images`` opens every image once: checks it decodes, records width / height and a
   perceptual hash (``phash``). Images that fail are reported with a reason.
2. ``reject_problems`` marks unusable images (corrupt, unreadable, short side < 224 px) as
   ``rejected``. It does this through the review log, so the rejection survives every later
   replay of the log, and the rows stay in the sheet for the report.
3. ``near_duplicate_groups`` finds images whose hashes differ by at most a few bits (the same
   photo re-saved, resized, or a nearly identical frame) and gives them one shared ``group_id``.
   Nothing is deleted: the split step keeps a group together, so a near-copy can never be in
   train while its twin is in test.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from civiclens.data.master import LABEL_KEYS
from civiclens.labelling.reviews import append_review

CLEAN_NOTE = "auto-clean"


def inspect_image(path: str | Path, min_short_side: int) -> dict[str, Any]:
    """Open one image and return ``width``, ``height``, ``phash`` and ``problem`` ("" if usable)."""
    try:
        with Image.open(path) as im:
            im.verify()  # catches truncated / broken files cheaply
        with Image.open(path) as im:
            width, height = im.size
            im.draft("RGB", (256, 256))  # faster JPEG decode; the hash only needs a small image
            phash = str(imagehash.phash(im.convert("RGB")))
    except FileNotFoundError:
        return {"width": 0, "height": 0, "phash": "", "problem": "missing file"}
    except Exception as e:  # noqa: BLE001 - any decode error means the image is unusable
        return {"width": 0, "height": 0, "phash": "", "problem": f"unreadable ({type(e).__name__})"}
    problem = f"too small (short side {min(width, height)} px)" if min(width, height) < min_short_side else ""
    return {"width": width, "height": height, "phash": phash, "problem": problem}


def scan_images(df: pd.DataFrame, images_root: str | Path, min_short_side: int,
                workers: int = 16, progress: bool = True) -> pd.DataFrame:
    """Inspect every image in ``df`` in parallel. Returns one row per image_id.

    ``images_root`` is the folder that ``filepath`` is relative to (``data_root``).
    """
    if df.empty:
        return pd.DataFrame(columns=["image_id", "width", "height", "phash", "problem"])
    root = Path(images_root)
    paths = [root / p for p in df["filepath"]]

    def run(p: Path) -> dict[str, Any]:
        return inspect_image(p, min_short_side)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        it = pool.map(run, paths)
        if progress:
            from tqdm.auto import tqdm

            it = tqdm(it, total=len(paths), desc="Scanning images")
        results = list(it)
    out = pd.DataFrame(results)
    out.insert(0, "image_id", df["image_id"].to_numpy())
    return out


def apply_scan(df: pd.DataFrame, scan: pd.DataFrame) -> pd.DataFrame:
    """Copy width, height and phash from a scan into the sheet (problem rows keep their old values)."""
    df = df.copy()
    ok = scan[scan["phash"] != ""].set_index("image_id")
    if ok.empty:
        return df
    mask = df["image_id"].isin(ok.index)
    ids = df.loc[mask, "image_id"]
    for col in ["width", "height", "phash"]:
        df.loc[mask, col] = ids.map(ok[col]).to_numpy()
    return df


def reject_problems(scan: pd.DataFrame, df: pd.DataFrame, log_path: str | Path) -> int:
    """Log a ``reject`` for every image with a problem that is not rejected yet. Returns the count.

    The note starts with ``auto-clean:`` so the report can tell these apart from human rejections.
    """
    bad = scan[scan["problem"] != ""].set_index("image_id")
    rows = df.set_index("image_id")
    n = 0
    for image_id, problem in bad["problem"].items():
        r = rows.loc[image_id]
        if r["label_status"] == "rejected":
            continue
        append_review(log_path, image_id, "reject", {k: int(r[k]) for k in LABEL_KEYS},
                      r["damage_level"], r["water_level"], notes=f"{CLEAN_NOTE}: {problem}")
        n += 1
    return n


def hamming_pairs(phashes: list[str], threshold: int, chunk: int = 512) -> list[tuple[int, int, int]]:
    """All index pairs ``(i, j, distance)`` with ``i < j`` and Hamming distance ≤ ``threshold``.

    Hashes are 64-bit, so the comparison is a XOR plus a bit count, done in blocks to limit memory.
    """
    h = np.array([int(p, 16) for p in phashes], dtype=np.uint64)
    pairs: list[tuple[int, int, int]] = []
    for start in range(0, len(h), chunk):
        block = h[start:start + chunk]
        dist = _popcount(block[:, None] ^ h[None, :])
        ii, jj = np.nonzero(dist <= threshold)
        ii = ii + start
        keep = ii < jj
        for i, j in zip(ii[keep], jj[keep]):
            pairs.append((int(i), int(j), int(dist[i - start, j])))
    return pairs


def near_duplicate_groups(df: pd.DataFrame, threshold: int) -> tuple[pd.Series, pd.DataFrame]:
    """Merge ``group_id`` of near-duplicate images.

    Images already sharing a ``group_id`` stay together; near-duplicates join their groups. Each
    merged group takes the alphabetically smallest of its old ``group_id`` values, so running this
    again gives the same result. Only rows with a ``phash`` take part.

    Returns ``(new_group_id per row (index aligned with df), pairs table)``.
    """
    has = df[df["phash"] != ""]
    pos = {iid: k for k, iid in enumerate(df["image_id"])}
    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # keep existing groups together
    first_of_group: dict[str, int] = {}
    for k, g in enumerate(df["group_id"]):
        if g in first_of_group:
            union(first_of_group[g], k)
        else:
            first_of_group[g] = k

    raw = hamming_pairs(has["phash"].tolist(), threshold)
    ids = has["image_id"].tolist()
    records = []
    for i, j, d in raw:
        a, b = pos[ids[i]], pos[ids[j]]
        union(a, b)
        records.append((ids[i], ids[j], d))
    pairs = pd.DataFrame(records, columns=["image_a", "image_b", "distance"])

    roots = pd.Series([find(k) for k in range(len(df))], index=df.index)
    new_gid = df["group_id"].groupby(roots).transform("min")
    return new_gid, pairs


def group_label_conflicts(df: pd.DataFrame, group_ids: pd.Series) -> pd.DataFrame:
    """Groups of 2+ usable images whose labels disagree (e.g. one copy ``damaged``, one ``normal``).

    These are worth a look in the review page: two copies of one photo should carry one label.
    """
    usable = df[df["label_status"] != "rejected"].assign(gid=group_ids)
    lab = usable[LABEL_KEYS].astype(str).agg("".join, axis=1)
    usable = usable.assign(lab=lab)
    sizes = usable.groupby("gid")["image_id"].transform("size")
    nlab = usable.groupby("gid")["lab"].transform("nunique")
    out = usable[(sizes > 1) & (nlab > 1)]
    return out[["gid", "image_id", "source", "label_status", *LABEL_KEYS]].sort_values(["gid", "image_id"])


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of 1-bits per uint64 element."""
    if hasattr(np, "bitwise_count"):  # NumPy 2.0+
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(b, axis=-1).sum(axis=-1)
