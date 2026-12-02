"""Image quality gate: ask the citizen to re-upload a photo that is too poor to judge.

Runs **before** the model. Simple, explainable measurements, each with a limit in
``config.yaml`` (``quality:``):

- **too small**: short side below ``min_short_side`` pixels
- **blurry**: low sharpness (variance of the Laplacian, i.e. how strong the edges are)
- **too dark** / **too bright**: average brightness outside the allowed range
- **washed out**: very low contrast (e.g. thick fog, lens covered, photo of a blank surface)

Measurements are made on a copy resized to a fixed short side, so a phone photo and a
WhatsApp-compressed copy of it give similar numbers. The limits were calibrated on the training
images (all accepted road photos) so that only a very small share of good photos is flagged.
This is a rule-based check, not part of the trained model.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

ANALYSIS_SHORT_SIDE = 512

MESSAGES = {
    "too_small": "The image resolution is too low ({short_side} px). Please upload a larger photo.",
    "blurry": "The image is blurry. Please hold the phone steady and take the photo again.",
    "too_dark": "The image is too dark. Please retake it in better light.",
    "too_bright": "The image is overexposed (too bright). Please retake it without direct glare.",
    "washed_out": "The image has very little contrast (fog, glare or a covered lens). Please retake it.",
}


def measure(image_rgb: np.ndarray) -> dict[str, float]:
    """Quality measurements for one RGB image (H×W×3, uint8)."""
    h, w = image_rgb.shape[:2]
    scale = ANALYSIS_SHORT_SIDE / min(h, w)
    small = cv2.resize(image_rgb, (round(w * scale), round(h * scale)),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return {
        "short_side": int(min(h, w)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


def check_quality(image_rgb: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return ``{ok, problems: [keys], messages: [str], metrics}``.

    ``ok`` is False when any limit is broken; ``messages`` are plain-English reasons to show the
    citizen with a request to re-upload.
    """
    q = cfg["quality"]
    m = measure(image_rgb)
    problems = []
    if m["short_side"] < q["min_short_side"]:
        problems.append("too_small")
    if m["sharpness"] < q["min_sharpness"]:
        problems.append("blurry")
    if m["brightness"] < q["min_brightness"]:
        problems.append("too_dark")
    if m["brightness"] > q["max_brightness"]:
        problems.append("too_bright")
    if m["contrast"] < q["min_contrast"]:
        problems.append("washed_out")
    return {
        "ok": not problems,
        "problems": problems,
        "messages": [MESSAGES[p].format(**m) for p in problems],
        "metrics": {k: round(v, 2) for k, v in m.items()},
    }
