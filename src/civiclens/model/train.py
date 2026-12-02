"""Training loop, checkpoints and the run log (CLAUDE.md §8).

``train_model`` runs both phases:

- **Phase 1:** the pretrained backbone is frozen; only the new 2-output head learns (higher lr).
- **Phase 2:** the last stages are unfrozen and fine-tuned with a lower lr (AdamW, cosine
  schedule). After every epoch the val macro F1 is measured; training stops early when it has
  not improved for ``patience`` epochs, and the best epoch's weights are kept.

Then thresholds are tuned on val, and ``save_checkpoint`` / ``log_run`` record everything needed
to reuse and compare the run.
"""

from __future__ import annotations

import copy
import csv
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from civiclens.config import REPO_ROOT
from civiclens.model import builder
from civiclens.model.thresholds import final_labels, metrics, tune_thresholds


def pos_weight(train_targets: np.ndarray) -> torch.Tensor:
    """negatives / positives per label, so rare labels count as much as common ones in the loss."""
    pos = train_targets.sum(axis=0)
    neg = len(train_targets) - pos
    return torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Sigmoid probabilities and targets for every image in ``loader``."""
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def _run_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    model.train()
    builder.freeze_bn_of_frozen(model)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(n, 1)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                label_keys: Sequence[str], cfg: dict[str, Any], device: torch.device,
                train_targets: np.ndarray) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Phase 1 + phase 2 with early stopping. Returns the best model and the per-epoch history."""
    tc = cfg["train"]
    model.to(device)
    pw = pos_weight(train_targets).to(device) if tc["class_weighting"] == "pos_weight" else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    thr05 = {k: 0.5 for k in label_keys}

    def evaluate(phase: str, epoch: int, train_loss: float, lr: float, t0: float) -> float:
        probs, targets = predict(model, val_loader, device)
        m = metrics(final_labels(probs, thr05, list(label_keys)), targets, label_keys)
        history.append({"phase": phase, "epoch": epoch, "train_loss": round(train_loss, 4), "lr": lr,
                        "val_macro_f1@0.5": m["macro_f1"], "seconds": round(time.time() - t0, 1),
                        **{f"val_{k}_recall@0.5": m[f"{k}_recall"] for k in label_keys}})
        print(f"[{phase}] epoch {epoch:2d}  loss {train_loss:.4f}  val macro F1 {m['macro_f1']:.4f}  "
              f"({history[-1]['seconds']} s)")
        return m["macro_f1"]

    # Phase 1: head only
    n = builder.set_trainable(model, builder.head_modules(model))
    print(f"Phase 1: {n:,} trainable parameters")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["phase1"]["lr"])
    for ep in range(1, tc["phase1"]["epochs"] + 1):
        t0 = time.time()
        loss = _run_epoch(model, train_loader, criterion, opt, scaler, device)
        evaluate("phase1", ep, loss, tc["phase1"]["lr"], t0)

    # Phase 2: last stages + head, cosine schedule, early stopping on val macro F1
    p2 = tc["phase2"]
    n = builder.set_trainable(model, builder.trainable_tail(model, p2["unfreeze_blocks"]))
    print(f"Phase 2: {n:,} trainable parameters")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=p2["lr"],
                            weight_decay=p2["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p2["epochs"])
    best_f1, best_state, best_epoch, waited = -1.0, None, 0, 0
    for ep in range(1, p2["epochs"] + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        loss = _run_epoch(model, train_loader, criterion, opt, scaler, device)
        sched.step()
        f1 = evaluate("phase2", ep, loss, round(lr, 7), t0)
        if f1 > best_f1:
            best_f1, best_state, best_epoch, waited = f1, copy.deepcopy(model.state_dict()), ep, 0
        else:
            waited += 1
            if waited >= p2["patience"]:
                print(f"Early stop: no improvement for {waited} epochs")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best phase-2 epoch: {best_epoch} (val macro F1 @0.5 = {best_f1:.4f})")
    for h in history:
        h["best"] = h["phase"] == "phase2" and h["epoch"] == best_epoch
    return model, history


def git_commit() -> str:
    """Short hash of the code that produced a run ("unknown" outside a git checkout)."""
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def versions() -> dict[str, str]:
    """Library versions logged with every run (CLAUDE.md §15)."""
    import albumentations
    import sklearn

    return {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
            "albumentations": albumentations.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__}


def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict[str, Any], label_keys: Sequence[str],
                    thresholds: dict[str, float], mean, std, val_metrics: dict[str, float]) -> Path:
    """Everything needed to run the model later: weights, labels, thresholds, preprocessing, versions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "model_name": cfg["model"]["name"],
        "label_keys": list(label_keys),
        "thresholds": thresholds,
        "input_size": cfg["model"]["input_size"],
        "mean": list(mean),
        "std": list(std),
        "versions": versions(),
        "git_commit": git_commit(),
        "config": {k: v for k, v in cfg.items() if k != "resolved"},
        "val_metrics": val_metrics,
        "created": datetime.now().isoformat(timespec="seconds"),
    }, path)
    return path


def checkpoint_name(note: str) -> str:
    """``civiclens_mnv4_<date>_<short_note>.pt`` (CLAUDE.md §8)."""
    safe = "".join(c if c.isalnum() else "_" for c in note.lower()).strip("_")
    return f"civiclens_mnv4_{datetime.now():%Y%m%d_%H%M}_{safe}.pt"


def log_run(runs_csv: str | Path, row: dict[str, Any]) -> pd.DataFrame:
    """Append one run to ``reports/runs.csv`` (new columns are added as needed) and return the log."""
    runs_csv = Path(runs_csv)
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(runs_csv) if runs_csv.exists() else pd.DataFrame()
    log = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    log.to_csv(runs_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    return log


def finish_run(model: nn.Module, val_loader: DataLoader, label_keys: Sequence[str], cfg: dict[str, Any],
               device: torch.device, history: list[dict[str, Any]], note: str, mean, std
               ) -> tuple[dict[str, float], dict[str, float], Path]:
    """Tune thresholds on val, compute val metrics, save the checkpoint and log the run."""
    probs, targets = predict(model, val_loader, device)
    thresholds = tune_thresholds(probs, targets, label_keys, cfg["train"]["threshold_grid_step"])
    val = metrics(final_labels(probs, thresholds, list(label_keys)), targets, label_keys)
    R = cfg["resolved"]
    ckpt = save_checkpoint(R["models_root"] / checkpoint_name(note), model, cfg, label_keys,
                           thresholds, mean, std, val)
    best = next((h for h in history if h.get("best")), history[-1])
    log_run(R["reports_root"] / "runs.csv", {
        "run": ckpt.stem, "note": note, "git_commit": git_commit(),
        "model": cfg["model"]["name"], "input_size": cfg["model"]["input_size"],
        "augmentation": cfg["train"]["augmentation"], "class_weighting": cfg["train"]["class_weighting"],
        "phase1_epochs": cfg["train"]["phase1"]["epochs"], "phase2_lr": cfg["train"]["phase2"]["lr"],
        "unfreeze_blocks": cfg["train"]["phase2"]["unfreeze_blocks"],
        "best_epoch": best["epoch"], "epochs_run": sum(h["phase"] == "phase2" for h in history),
        **{f"threshold_{k}": v for k, v in thresholds.items()},
        **{f"val_{k}": v for k, v in val.items()},
        **{f"v_{k}": v for k, v in versions().items()},
        "device": str(device),
    })
    return thresholds, val, ckpt
