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


def select_images(df: pd.DataFrame, cfg: dict[str, Any],
                  caps: dict[str, int] | None = None) -> pd.DataFrame:
    """Return the rows to train / validate / test on, with a ``stratum`` column added.

    For each active category: keep rows with a trusted status, sort by source priority, then
    damage level priority, then reviewed before auto, then a fixed random order, and take the
    first ``per_category_cap`` (or ``caps[category]`` when given).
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
        chosen.append(cand.head((caps or {}).get(k, cap)))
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


def trainable(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """True for rows whose labels may be used to train or validate.

    A split is fixed per image, but its label can change later (a review can reject or relabel
    it). So training filters again: not rejected, every active positive label has a trusted
    ``label_status`` (or the row comes from ``labels.folder_trusted_sources``), and rows from
    ``labels.review_required_sources`` only once reviewed.
    """
    lab = cfg["labels"]
    ok = df["label_status"] != "rejected"
    folder_ok = df["source"].isin(lab.get("folder_trusted_sources", []))
    for k in active_labels(cfg):
        ok &= (df[k] != 1) | df["label_status"].isin(lab["trusted_statuses"][k]) | folder_ok
    needs_review = df["source"].isin(lab.get("review_required_sources", []))
    return ok & (~needs_review | (df["label_status"] == "reviewed"))


def assign_splits_to_new(df: pd.DataFrame, new_ids: set[str], cfg: dict[str, Any]) -> pd.DataFrame:
    """Split only rows added later (``new_ids``) 70 / 15 / 15; every existing split stays frozen.

    Used when a new source is added after the first split (5 Dec 2026). The new rows are split
    among themselves with the same grouped, stratified method and seed, so no group spans splits.
    Raises if any new row already has a split, or if a new row shares a ``group_id`` with an
    existing split row (that would leak a near-duplicate across splits).
    """
    new = df[df["image_id"].isin(new_ids) & (df["label_status"] != "rejected")]
    if (new["split"] != "").any():
        raise RuntimeError("Some of the new rows already have a split; refusing to change it.")
    old_groups = set(df.loc[df["split"].isin(["train", "val", "test"]), "group_id"])
    shared = new["group_id"].isin(old_groups)
    if shared.any():
        raise RuntimeError(f"{int(shared.sum())} new rows share a group with already-split rows; "
                           "reject them as duplicates first.")
    # per_category_cap counts TRAINING images (CLAUDE.md §5): leave room for what train already has.
    cap = cfg["targets"]["per_category_cap"]
    old_train = df[df["split"] == "train"]
    caps = {k: max(0, int((cap - int((old_train[k] == 1).sum())) / cfg["split"]["train"]))
            for k in active_labels(cfg)}
    sel = select_images(new, cfg, caps=caps)
    ratios = cfg["split"]
    n_test, n_val = round(ratios["test"] * N_FOLDS), round(ratios["val"] * N_FOLDS)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=cfg["seed"])
    fold = pd.Series(-1, index=sel.index)
    for f, (_, idx) in enumerate(sgkf.split(sel, sel["stratum"], groups=sel["group_id"])):
        fold.iloc[idx] = f
    out = df.copy()
    out.loc[sel.index, "split"] = np.where(fold < n_test, "test",
                                           np.where(fold < n_test + n_val, "val", "train"))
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
