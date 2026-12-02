"""Load configs/config.yaml, resolve paths, and set random seeds.

Every other module gets its settings from here, so the same code runs locally and in Colab.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config and add resolved absolute paths under ``cfg["resolved"]``.

    Environment variables ``CIVICLENS_DATA_ROOT``, ``CIVICLENS_MODELS_ROOT`` and
    ``CIVICLENS_REPORTS_ROOT`` override the config (used in Colab to point at Google Drive).
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p = cfg["paths"]
    data_root = _resolve(os.environ.get("CIVICLENS_DATA_ROOT", p["data_root"]))
    models_root = _resolve(os.environ.get("CIVICLENS_MODELS_ROOT", p["models_root"]))
    cfg["resolved"] = {
        "data_root": data_root,
        "models_root": models_root,
        "reports_root": _resolve(os.environ.get("CIVICLENS_REPORTS_ROOT", p["reports_root"])),
        "raw_dir": data_root / p["raw_dir"],
        "images_dir": data_root / p["images_dir"],
        "own_photos_dir": data_root / p["own_photos_dir"],
        "master_csv": data_root / p["master_csv"],
        "reviews_csv": data_root / p["reviews_csv"],
        # The review page can read images from a faster local copy (same relative filepaths)
        # while master.csv and reviews.csv stay in data_root (e.g. Google Drive).
        "review_images_root": _resolve(os.environ.get("CIVICLENS_REVIEW_IMAGES_ROOT", data_root)),
    }
    return cfg


def all_label_keys(cfg: dict[str, Any]) -> list[str]:
    """The five label keys in fixed order: four issues, then ``normal``."""
    return [*cfg["labels"]["issue_keys"], cfg["labels"]["normal_key"]]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)
