"""Choose the training images and make the frozen train / val / test split (CLAUDE.md §5, §7).

Two steps:

1. ``select_images`` picks which images the model may use: only trusted labels
   (``labels.trusted_statuses``), only the active categories, at most ``per_category_cap`` per
   category, preferring Indian images and (for ``damaged``) minor damage first.
2. ``assign_splits`` divides the selected images 70 / 15 / 15, keeping every ``group_id``
   (near-duplicates, same capture) inside one split and keeping the share of each class similar
   across splits.

Once written, the ``split`` column is frozen: ``assign_splits`` refuses to run again unless it is
explicitly forced.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS = 20  # 20 folds of 5% each, so 70/15/15 = 14/3/3 folds


def active_labels(cfg: dict[str, Any]) -> list[str]:
    """Labels the model is trained on: the active issue keys, then ``normal``."""
    return [*cfg["labels"]["active_issue_keys"], cfg["labels"]["normal_key"]]


def stratum(row: pd.Series, cfg: dict[str, Any]) -> str:
    """A short class name per image, used to keep class shares equal across splits."""
    if row["normal"] == 1:
        return "normal"
    parts = []
    for k in cfg["labels"]["active_issue_keys"]:
        if row[k] == 1:
            parts.append(f"{k}_{row['damage_level']}" if k == "damaged" and row["damage_level"] else k)
    return "+".join(parts)


def select_images(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return the rows to train / validate / test on, with a ``stratum`` column added.

    For each active category: keep rows with a trusted status, sort by source priority, then
    damage level priority, then reviewed before auto, then a fixed random order, and take the
    first ``per_category_cap``.
    """
    cap = cfg["targets"]["per_category_cap"]
    trusted = cfg["labels"]["trusted_statuses"]
    s = cfg["sampling"]
    src_rank = {src: i for i, src in enumerate(s["source_priority"])}
    lvl_rank = {lvl: i for i, lvl in enumerate(s["damage_level_priority"])}
    rng = np.random.default_rng(cfg["seed"])
    df = df.assign(_rand=rng.random(len(df)))

    chosen = []
    for k in active_labels(cfg):
        cand = df[(df[k] == 1) & df["label_status"].isin(trusted[k])]
        cand = cand.assign(
            _src=cand["source"].map(src_rank).fillna(len(src_rank)),
            _lvl=cand["damage_level"].map(lvl_rank).fillna(len(lvl_rank)),
            _rev=(cand["label_status"] != "reviewed").astype(int),
        ).sort_values(["_src", "_lvl", "_rev", "_rand"])
        chosen.append(cand.head(cap))
    sel = pd.concat(chosen).drop_duplicates("image_id")
    sel = sel.drop(columns=["_rand", "_src", "_lvl", "_rev"])
    return sel.assign(stratum=sel.apply(stratum, axis=1, cfg=cfg))


def assign_splits(df: pd.DataFrame, selected: pd.DataFrame, cfg: dict[str, Any],
                  force: bool = False) -> pd.DataFrame:
    """Return a copy of ``df`` with ``split`` set for the selected rows (others stay empty).

    Raises if train/val/test splits already exist, unless ``force=True`` (CLAUDE.md §7: the split
    is frozen and only regenerated when explicitly asked).
    """
    if df["split"].isin(["train", "val", "test"]).any() and not force:
        raise RuntimeError("Splits already exist and are frozen. Pass force=True only if you were "
                           "explicitly asked to regenerate them.")
    ratios = cfg["split"]
    n_test = round(ratios["test"] * N_FOLDS)
    n_val = round(ratios["val"] * N_FOLDS)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=cfg["seed"])
    fold = pd.Series(-1, index=selected.index)
    for f, (_, idx) in enumerate(sgkf.split(selected, selected["stratum"], groups=selected["group_id"])):
        fold.iloc[idx] = f
    split = np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))

    out = df.copy()
    out.loc[out["split"].isin(["train", "val", "test"]), "split"] = ""
    out.loc[selected.index, "split"] = split
    return out


def split_report(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Counts per stratum × split, plus a list of problems (empty list = all checks passed)."""
    used = df[df["split"].isin(["train", "val", "test"])]
    used = used.assign(stratum=used.apply(stratum, axis=1, cfg=cfg))
    table = pd.crosstab(used["stratum"], used["split"], margins=True, margins_name="total")
    table = table[[c for c in ["train", "val", "test", "total"] if c in table.columns]]
    problems = []
    per_group = used.groupby("group_id")["split"].nunique()
    if (per_group > 1).any():
        problems.append(f"{int((per_group > 1).sum())} groups appear in more than one split (leakage)")
    if (used["label_status"] == "rejected").any():
        problems.append("rejected images are in a split")
    for k in active_labels(cfg):
        bad = used[(used[k] == 1) & ~used["label_status"].isin(cfg["labels"]["trusted_statuses"][k])]
        if len(bad):
            problems.append(f"{len(bad)} {k} images with an untrusted label_status")
    return table, problems
