"""Final evaluation of the chosen model (CLAUDE.md §13). Used by notebook 07 and scripts/evaluate.py.

``run_evaluation("val")`` is a rehearsal: val was already used to choose the model, so it can be
run as often as needed. ``run_evaluation("test", final=True)`` is the real one. The test set is
used **once**: the first run writes ``TEST_USED.json`` and later runs refuse to start.

Every image goes through the same code as the app (``Predictor``), so the numbers describe what a
citizen would get. The quality gate is only *reported* here; metrics use all images, so hard
images are never removed from the score.

Outputs, in ``reports/evaluation/<split>/``: ``metrics.json``, ``slices.csv``,
``predictions.csv``, ``confusion_matrix.png``, ``pr_curve.png`` and ``errors_*.png``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from civiclens.data import master, splits
from civiclens.inference.predictor import Predictor, load_image, load_predictor
from civiclens.inference.quality import check_quality
from civiclens.model.thresholds import final_labels, metrics
from civiclens.model.train import git_commit, versions

SPLITS = ("val", "test", "ext_own", "ext_video")
LOCK_NAME = "TEST_USED.json"
CLASS_NAMES = ["normal", "damaged"]


def load_split(split: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """Rows of one split whose labels are trusted (rejected images are left out)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    df = master.load_master(cfg["resolved"]["master_csv"])
    return df[splits.trainable(df, cfg) & (df["split"] == split)].reset_index(drop=True)


def whatsapp_copy(rgb: np.ndarray, long_side: int, jpeg_quality: int) -> np.ndarray:
    """Imitate sending a photo on WhatsApp: shrink it, then compress it as a JPEG."""
    scale = long_side / max(rgb.shape[:2])
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG compression failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def predict_rows(df: pd.DataFrame, images_root: str | Path, predictor: Predictor,
                 cfg: dict[str, Any], batch_size: int = 32) -> pd.DataFrame:
    """Add probabilities (original and WhatsApp-style copy) and quality measurements to ``df``."""
    wa = cfg["evaluation"]["whatsapp"]
    keys = predictor.label_keys
    parts = []
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start + batch_size]
        images = [load_image(Path(images_root) / p)[0] for p in chunk["filepath"]]
        original = predictor.probabilities(images)
        compressed = predictor.probabilities(
            [whatsapp_copy(im, wa["long_side"], wa["jpeg_quality"]) for im in images])
        quality = [check_quality(im, cfg) for im in images]
        parts.append(chunk.assign(
            **{f"p_{k}": original[:, j] for j, k in enumerate(keys)},
            **{f"wa_p_{k}": compressed[:, j] for j, k in enumerate(keys)},
            gate_ok=[q["ok"] for q in quality],
            gate_problems=[";".join(q["problems"]) for q in quality],
            sharpness=[q["metrics"]["sharpness"] for q in quality],
            brightness=[q["metrics"]["brightness"] for q in quality],
        ))
    return pd.concat(parts, ignore_index=True)


def score(rows: pd.DataFrame, thresholds: dict[str, float], keys: list[str],
          prefix: str = "p_") -> dict[str, float]:
    """Precision / recall / F1 per label, macro F1 and accuracy at the given thresholds."""
    probs = rows[[f"{prefix}{k}" for k in keys]].to_numpy()
    return metrics(final_labels(probs, thresholds, keys), rows[keys].to_numpy(), keys)


def confidence_intervals(rows: pd.DataFrame, thresholds: dict[str, float], keys: list[str],
                         n: int, seed: int) -> dict[str, list[float]]:
    """95% bootstrap ranges: how much the scores could move with a different sample of photos.

    Whole ``group_id`` groups are resampled, because near-duplicate photos are not independent.
    """
    names = ["macro_f1", "damaged_recall", "damaged_precision", "normal_recall", "accuracy"]
    groups = list(rows.groupby("group_id").indices.values())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        m = score(rows.iloc[idx], thresholds, keys)
        draws.append([m[k] for k in names])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {k: [round(float(a), 4), round(float(b), 4)] for k, a, b in zip(names, low, high)}


def slice_table(rows: pd.DataFrame, thresholds: dict[str, float], keys: list[str],
                cfg: dict[str, Any]) -> pd.DataFrame:
    """The same metrics on parts of the split: per source, dark, soft focus, WhatsApp copies.

    A slice holding only one class has no meaningful precision or macro F1, so those stay empty.
    """
    ev = cfg["evaluation"]
    slices = [("all", rows, "p_")]
    slices += [(f"source: {s}", g, "p_") for s, g in rows.groupby("source")]
    slices += [
        (f"darker (brightness < {ev['dark_below']})", rows[rows["brightness"] < ev["dark_below"]], "p_"),
        (f"softer (sharpness < {ev['soft_below']})", rows[rows["sharpness"] < ev["soft_below"]], "p_"),
        ("all, as WhatsApp copies", rows, "wa_p_"),
    ]
    out = []
    for name, g, prefix in slices:
        if g.empty:
            continue
        m = score(g, thresholds, keys, prefix)
        n_dam, n_norm = m["damaged_support"], m["normal_support"]
        both = n_dam > 0 and n_norm > 0
        out.append({"slice": name, "images": len(g), "damaged": n_dam, "normal": n_norm,
                    "macro_f1": m["macro_f1"] if both else None,
                    "damaged_recall": m["damaged_recall"] if n_dam else None,
                    "damaged_precision": m["damaged_precision"] if both else None,
                    "normal_recall": m["normal_recall"] if n_norm else None,
                    "accuracy": m["accuracy"]})
    return pd.DataFrame(out)


def plot_confusion(rows: pd.DataFrame, title: str, path: Path) -> None:
    """2×2 table of true label against predicted label."""
    cm = confusion_matrix(rows["damaged"], rows["pred_damaged"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({v / max(cm[i].sum(), 1):.0%})", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Model says", ylabel="True label", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr(rows: pd.DataFrame, points: dict[str, dict[str, float]], title: str, path: Path) -> None:
    """Precision–recall curve for ``damaged`` with the reported operating points marked."""
    y, p = rows["damaged"].to_numpy(), rows["p_damaged"].to_numpy()
    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(recall, precision, label=f"average precision {average_precision_score(y, p):.3f}")
    for (name, t), marker in zip(points.items(), "os^"):
        m = score(rows, t, list(t))
        ax.plot(m["damaged_recall"], m["damaged_precision"], marker, markersize=8,
                label=f"{name}: threshold {t['damaged']:.2f}")
    ax.set(xlabel="Recall (damaged roads caught)", ylabel="Precision (damaged calls that are right)",
           xlim=(0, 1.02), ylim=(0, 1.02), title=title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(rows: pd.DataFrame, images_root: str | Path, title: str, path: Path, n: int) -> None:
    """Contact sheet of the ``n`` most confident mistakes (``rows`` is already sorted)."""
    cols = 4
    shown = rows.head(n)
    n_rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 3, n_rows * 3.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, shown.iterrows()):
        ax.imshow(load_image(Path(images_root) / r["filepath"])[0])
        ax.set_title(f"{r['image_id']}\np(damaged) = {r['p_damaged']:.2f}", fontsize=8)
    fig.suptitle(f"{title} ({len(shown)} of {len(rows)} shown)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _claim_test(lock: Path, final: bool, info: dict[str, Any]) -> None:
    """Allow the test set to be used once, and only when asked for explicitly."""
    if not final:
        raise RuntimeError("The test set is used once, at the very end. Rehearse on 'val'; for the "
                           "real run pass final=True (script: --final).")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(lock, "x", encoding="utf-8") as f:  # "x" fails if the file already exists
            json.dump(info, f, indent=2)
    except FileExistsError:
        raise RuntimeError(f"The test set was already used: {lock.read_text(encoding='utf-8')}\n"
                           "Use the saved results next to that file.") from None


def run_evaluation(split: str, cfg: dict[str, Any], final: bool = False,
                   images_root: str | Path | None = None) -> dict[str, Any]:
    """Evaluate the model named in ``config.yaml`` on one split, save everything, return the metrics."""
    R, ev = cfg["resolved"], cfg["evaluation"]
    images_root = Path(images_root or R["review_images_root"])
    out = Path(R["reports_root"]) / "evaluation" / split
    predictor = load_predictor(cfg)
    keys = predictor.label_keys
    df = load_split(split, cfg)
    if df.empty:
        raise ValueError(f"There are no images in split {split!r} yet.")
    # Check everything that could fail BEFORE the one-time test run is claimed.
    missing = [p for p in df["filepath"] if not (images_root / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are missing under {images_root}, e.g. {missing[0]}")

    stamp = {"split": split, "checkpoint": predictor.info["checkpoint"], "git_commit": git_commit(),
             "run_at": datetime.now().isoformat(timespec="seconds")}
    if split == "test":
        _claim_test(out / LOCK_NAME, final, stamp)
    out.mkdir(parents=True, exist_ok=True)

    rows = predict_rows(df, images_root, predictor, cfg)
    chosen = predictor.thresholds
    points = {"app": chosen}
    choice = predictor.info.get("threshold_choice") or {}
    if choice.get("tuned_on_val"):
        points["best F1 on val"] = choice["tuned_on_val"]
    rows["pred_damaged"] = final_labels(rows[[f"p_{k}" for k in keys]].to_numpy(), chosen,
                                        keys)[:, keys.index("damaged")]
    # Save the predictions first: if a later step fails, the one-time run is not lost.
    cols = ["image_id", "filepath", "source", "group_id", "label_status", "damage_level", *keys,
            *[f"p_{k}" for k in keys], *[f"wa_p_{k}" for k in keys], "pred_damaged",
            "gate_ok", "gate_problems", "sharpness", "brightness"]
    rows[cols].to_csv(out / "predictions.csv", index=False)

    result = {
        **stamp,
        "images": len(rows),
        "operating_points": {name: {"thresholds": t, "metrics": score(rows, t, keys)}
                             for name, t in points.items()},
        "confidence_95": confidence_intervals(rows, chosen, keys, ev["bootstrap_samples"], cfg["seed"]),
        "quality_gate": {"would_ask_reupload": int((~rows["gate_ok"]).sum()),
                         "share": round(float((~rows["gate_ok"]).mean()), 4)},
        "versions": versions(),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    slice_table(rows, chosen, keys, cfg).to_csv(out / "slices.csv", index=False)

    plot_confusion(rows, f"{split}: {len(rows)} images", out / "confusion_matrix.png")
    if rows["damaged"].nunique() == 2:
        plot_pr(rows, points, f"{split}: damaged roads", out / "pr_curve.png")
    missed = rows[(rows["damaged"] == 1) & (rows["pred_damaged"] == 0)].sort_values("p_damaged")
    alarms = rows[(rows["damaged"] == 0) & (rows["pred_damaged"] == 1)].sort_values("p_damaged", ascending=False)
    for name, errs, title in [("missed", missed, "Missed damage"), ("false_alarms", alarms, "False alarms")]:
        if len(errs):
            plot_errors(errs, images_root, f"{split}: {title}", out / f"errors_{name}.png", ev["gallery_size"])
    return result


def summary(result: dict[str, Any]) -> pd.DataFrame:
    """One row per operating point with the headline numbers, for printing."""
    show = ["macro_f1", "damaged_recall", "damaged_precision", "damaged_f1", "normal_recall", "accuracy"]
    return pd.DataFrame({f"{name} (damaged ≥ {p['thresholds']['damaged']})": {k: p["metrics"][k] for k in show}
                         for name, p in result["operating_points"].items()}).T
