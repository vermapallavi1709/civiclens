"""Run the trained model on one photo (CLAUDE.md §9).

``predict_image`` is what the app and notebook 07 call:

1. load the photo and turn it the right way up (phones store rotation in EXIF),
2. read the GPS location from EXIF if there is one,
3. run the quality gate; a photo that is too poor to judge is **not classified** and the
   citizen is asked to re-upload,
4. otherwise apply the same resize + centre crop + normalisation as validation, run the model on
   CPU, and apply the per-label thresholds and the prediction rule stored in the checkpoint.

The checkpoint is chosen in ``config.yaml`` (``inference.checkpoint``) and carries everything
needed: weights, label keys, thresholds, input size and normalisation.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Sequence

import numpy as np
import timm
import torch
from PIL import Image, ImageOps

from civiclens.config import load_config
from civiclens.data.dataset import build_transforms
from civiclens.inference.gps import read_gps
from civiclens.inference.quality import check_quality
from civiclens.model.thresholds import final_labels

ImageInput = str | Path | bytes | IO[bytes] | Image.Image | np.ndarray


class Predictor:
    """A trained checkpoint ready for inference (CPU by default)."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu", normal_key: str = "normal"):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.label_keys: list[str] = list(ckpt["label_keys"])
        self.thresholds: dict[str, float] = dict(ckpt["thresholds"])
        self.input_size: int = ckpt["input_size"]
        self.normal_key = normal_key
        self.device = torch.device(device)
        self.model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(self.label_keys))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)
        self.transform = build_transforms(self.input_size, ckpt["mean"], ckpt["std"], train=False)
        self.info = {"checkpoint": Path(checkpoint_path).name, "model_name": ckpt["model_name"],
                     "input_size": self.input_size, "thresholds": self.thresholds,
                     "created": ckpt.get("created"), "threshold_choice": ckpt.get("threshold_choice")}

    @torch.no_grad()
    def probabilities(self, images: Sequence[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Sigmoid probabilities, shape (len(images), len(label_keys)), for RGB uint8 images."""
        out = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self.transform(image=im)["image"] for im in images[i:i + batch_size]])
            out.append(torch.sigmoid(self.model(x.to(self.device)).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.label_keys)), np.float32)

    def decide(self, probs: np.ndarray) -> np.ndarray:
        """0/1 labels after the thresholds and the prediction rule (normal only when no issue)."""
        return final_labels(probs, self.thresholds, self.label_keys, self.normal_key)


@lru_cache(maxsize=2)
def _cached_predictor(path: str, device: str) -> Predictor:
    return Predictor(path, device)


def load_predictor(cfg: dict[str, Any] | None = None, device: str = "cpu") -> Predictor:
    """The checkpoint named in ``config.yaml`` → ``inference.checkpoint`` (loaded once, then cached)."""
    cfg = cfg or load_config()
    path = Path(cfg["resolved"]["models_root"]) / cfg["inference"]["checkpoint"]
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}. Copy it from Google Drive 'models/'.")
    return _cached_predictor(str(path), device)


def load_image(source: ImageInput) -> tuple[np.ndarray, tuple[float, float] | None]:
    """RGB uint8 array (turned upright using EXIF) and the EXIF GPS location (or ``None``)."""
    if isinstance(source, np.ndarray):
        return np.ascontiguousarray(source[..., :3]).astype(np.uint8), None
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    img = source if isinstance(source, Image.Image) else Image.open(source)
    gps = read_gps(img)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img), gps


def predict_image(source: ImageInput, cfg: dict[str, Any] | None = None,
                  predictor: Predictor | None = None, quality_gate: bool = True) -> dict[str, Any]:
    """Classify one photo.

    Returns a dict with:

    - ``status``: ``"ok"``, or ``"reupload"`` when the quality gate rejects the photo
    - ``quality``: the gate's result (``ok``, ``problems``, plain-English ``messages``, ``metrics``)
    - ``probabilities``: model probability per label (``None`` when not classified)
    - ``labels``: final detected labels, e.g. ``["damaged"]`` or ``["normal"]``
    - ``confidence``: probability of each detected label
    - ``thresholds``: the thresholds used
    - ``gps``: ``(lat, lon)`` from EXIF, or ``None``
    - ``size``: ``(width, height)`` of the upright image

    ``quality_gate=False`` classifies every photo (used in evaluation, where metrics are computed
    on all test images and the gate is reported separately).
    """
    cfg = cfg or load_config()
    predictor = predictor or load_predictor(cfg)
    rgb, gps = load_image(source)
    quality = check_quality(rgb, cfg)
    result: dict[str, Any] = {"status": "ok", "quality": quality, "probabilities": None, "labels": [],
                              "confidence": {}, "thresholds": predictor.thresholds, "gps": gps,
                              "size": (rgb.shape[1], rgb.shape[0])}
    if quality_gate and not quality["ok"]:
        result["status"] = "reupload"
        return result
    probs = predictor.probabilities([rgb])
    flags = predictor.decide(probs)[0]
    keys = predictor.label_keys
    result["probabilities"] = {k: round(float(p), 4) for k, p in zip(keys, probs[0])}
    result["labels"] = [k for k, f in zip(keys, flags) if f]
    result["confidence"] = {k: result["probabilities"][k] for k in result["labels"]}
    return result
