"""The master sheet (``data/master.csv``): one row per image, the single source of truth.

Functions here create, load, validate, extend and summarise the sheet. Saving always keeps a
``.bak`` copy of the previous file, and adding rows never overwrites an existing ``image_id``,
so labels cannot be lost by accident (CLAUDE.md §4, §15).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

LABEL_KEYS = ["damaged", "waterlogged", "obstruction", "missing_road", "normal"]
ISSUE_KEYS = LABEL_KEYS[:4]

COLUMNS = [
    "image_id",
    "filepath",
    "source",
    "source_url",
    "licence",
    "group_id",
    *LABEL_KEYS,
    "damage_level",
    "water_level",
    "label_status",
    "clip_scores",
    "width",
    "height",
    "phash",
    "split",
    "notes",
]

_INT_COLS = [*LABEL_KEYS, "width", "height"]
_VALID = {
    "damage_level": {"", "minor", "severe"},
    "water_level": {"", "partial", "most", "full"},
    "label_status": {"auto", "clip", "reviewed", "rejected"},
    "split": {"", "train", "val", "test", "ext_video", "ext_own"},
}


def empty_master() -> pd.DataFrame:
    """Return an empty sheet with the right columns."""
    return pd.DataFrame(columns=COLUMNS)


def load_master(path: str | Path) -> pd.DataFrame:
    """Load the sheet, or return an empty one if the file does not exist yet."""
    path = Path(path)
    if not path.exists():
        return empty_master()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"master.csv is missing columns: {missing}")
    return _coerce(df[COLUMNS])


def save_master(df: pd.DataFrame, path: str | Path) -> None:
    """Validate, then write the sheet. The previous version is kept as ``master.csv.bak``."""
    path = Path(path)
    problems = validate(df)
    if problems:
        raise ValueError("Refusing to save invalid master sheet:\n- " + "\n- ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    tmp = path.with_suffix(".tmp")
    df[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)


def add_rows(df: pd.DataFrame, rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Append new image rows. Rows whose ``image_id`` already exists are skipped, not overwritten.

    Missing columns are filled with empty values (labels default to 0).
    """
    new = pd.DataFrame(list(rows))
    if new.empty:
        return df
    for c in COLUMNS:
        if c not in new.columns:
            new[c] = 0 if c in LABEL_KEYS else ""
    new = new[COLUMNS]
    existing = set(df["image_id"])
    new = new[~new["image_id"].isin(existing)]
    new = new.drop_duplicates(subset="image_id")
    if df.empty:
        return _coerce(new.reset_index(drop=True))
    return _coerce(pd.concat([df, new], ignore_index=True))


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of rule violations (empty list means the sheet is valid)."""
    problems: list[str] = []
    if df["image_id"].duplicated().any():
        dups = df.loc[df["image_id"].duplicated(), "image_id"].head(5).tolist()
        problems.append(f"duplicate image_id values, e.g. {dups}")
    for col, allowed in _VALID.items():
        bad = ~df[col].astype(str).isin(allowed)
        if bad.any():
            problems.append(f"{col}: invalid values {sorted(df.loc[bad, col].astype(str).unique())[:5]}")
    for col in LABEL_KEYS:
        if not df[col].isin([0, 1]).all():
            problems.append(f"{col}: labels must be 0 or 1")
    active = df[df["label_status"] != "rejected"]
    issue_sum = active[ISSUE_KEYS].sum(axis=1)
    both = (active["normal"] == 1) & (issue_sum > 0)
    if both.any():
        problems.append(f"{int(both.sum())} rows have normal=1 together with an issue label")
    none = (active["normal"] == 0) & (issue_sum == 0)
    if none.any():
        problems.append(f"{int(none.sum())} rows have no label at all (need an issue or normal=1)")
    return problems


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Count images per category × source × status (CLAUDE.md §6: print after every step).

    An image with two issues counts once in each category.
    """
    if df.empty:
        return pd.DataFrame()
    long = df.melt(
        id_vars=["source", "label_status"], value_vars=LABEL_KEYS, var_name="category", value_name="v"
    )
    long = long[long["v"] == 1]
    table = long.pivot_table(
        index=["category", "source"], columns="label_status", values="v", aggfunc="sum", fill_value=0
    )
    table["total"] = table.sum(axis=1)
    return table


def category_counts(df: pd.DataFrame, usable_only: bool = True) -> pd.Series:
    """Images per category. ``usable_only`` keeps rows that may be trained on (reviewed or auto)."""
    if usable_only:
        df = df[df["label_status"].isin(["reviewed", "auto"])]
    return df[LABEL_KEYS].sum().astype(int)


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _INT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", 0), errors="coerce").fillna(0).astype(int)
    for c in COLUMNS:
        if c not in _INT_COLS:
            df[c] = df[c].fillna("").astype(str)
    return df
