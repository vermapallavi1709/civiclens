"""Human review decisions: an append-only log, merged into the master sheet.

Every click in the review page appends one line to ``data/reviews.csv`` straight away, so no
decision is lost if the browser closes. ``merge_into_master`` replays the whole log onto
``master.csv`` (the latest decision per image wins). Replaying is idempotent: running it twice,
or after a notebook re-saves the master sheet, gives the same result.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from civiclens.data.master import ISSUE_KEYS, LABEL_KEYS, load_master, save_master

LOG_COLUMNS = ["timestamp", "image_id", "action", *LABEL_KEYS, "damage_level", "water_level", "notes"]
ACTIONS = {"accept", "reject"}


def append_review(
    log_path: str | Path,
    image_id: str,
    action: str,
    labels: dict[str, int],
    damage_level: str = "",
    water_level: str = "",
    notes: str = "",
) -> None:
    """Append one decision to the log.

    ``action`` is ``accept`` (labels confirmed or corrected) or ``reject`` (image removed from
    the dataset, e.g. no road visible). Labels are normalised so ``normal`` is 1 only when no
    issue is set, and sub-levels are cleared when their category is off.
    """
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    labels = normalise_labels(labels)
    if action == "accept" and sum(labels.values()) == 0:
        raise ValueError("An accepted image needs at least one label")
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image_id": image_id,
        "action": action,
        **labels,
        "damage_level": damage_level if labels["damaged"] else "",
        "water_level": water_level if labels["waterlogged"] else "",
        "notes": notes,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def normalise_labels(labels: dict[str, Any]) -> dict[str, int]:
    """Return all five labels as 0/1, enforcing: ``normal`` never combined with an issue."""
    out = {k: int(bool(labels.get(k, 0))) for k in LABEL_KEYS}
    if any(out[k] for k in ISSUE_KEYS):
        out["normal"] = 0
    return out


def load_reviews(log_path: str | Path) -> pd.DataFrame:
    """Load the log (empty frame if it does not exist yet)."""
    log_path = Path(log_path)
    if not log_path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(log_path, dtype=str, keep_default_na=False)


def latest_decisions(reviews: pd.DataFrame) -> pd.DataFrame:
    """One row per image: its most recent decision."""
    if reviews.empty:
        return reviews
    return reviews.drop_duplicates(subset="image_id", keep="last").set_index("image_id")


def apply_reviews(master: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``master`` with the latest review decision applied to each image.

    Accepted images get the reviewer's labels and ``label_status=reviewed``. Rejected images keep
    their labels and get ``label_status=rejected`` (they stay in the sheet for the report).
    Image ids in the log that are not in the sheet are ignored.
    """
    df = master.copy()
    latest = latest_decisions(reviews)
    if latest.empty:
        return df
    idx = df.reset_index().set_index("image_id")["index"]
    latest = latest[latest.index.isin(idx.index)]
    for image_id, r in latest.iterrows():
        i = idx[image_id]
        if r["action"] == "reject":
            df.at[i, "label_status"] = "rejected"
        else:
            for k in LABEL_KEYS:
                df.at[i, k] = int(r[k])
            df.at[i, "damage_level"] = r["damage_level"]
            df.at[i, "water_level"] = r["water_level"]
            df.at[i, "label_status"] = "reviewed"
        if r["notes"]:
            df.at[i, "notes"] = r["notes"]
    return df


def merge_into_master(cfg: dict[str, Any]) -> int:
    """Replay the review log onto ``master.csv`` and save it. Returns the number of images updated."""
    master_path = cfg["resolved"]["master_csv"]
    reviews = load_reviews(cfg["resolved"]["reviews_csv"])
    if reviews.empty:
        return 0
    master = load_master(master_path)
    save_master(apply_reviews(master, reviews), master_path)
    return int(latest_decisions(reviews).index.isin(master["image_id"]).sum())
