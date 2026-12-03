"""Run the trained model on a short video (CLAUDE.md §9).

A video is treated as many photos of the same place:

1. take frames at ``sample_fps`` (default 2 per second) from the first ``max_seconds`` (30 s),
2. run the quality gate on every frame and **skip** the poor ones (blurry, dark, ...); if fewer than
   ``quality.min_good_frame_share`` of the frames pass, ask the citizen to re-upload,
3. classify the good frames with the same model and thresholds as photos,
4. report an issue only when it appears in at least ``min_issue_frames`` frames (default 3), so a
   single odd frame cannot raise a report. If the video has fewer good frames than that, all of
   them must agree,
5. return frame counts, the share of frames affected, and the most confident frames for display.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from civiclens.config import load_config
from civiclens.inference.predictor import Predictor, load_predictor
from civiclens.inference.quality import MESSAGES, check_quality

DISPLAY_MAX_SIDE = 640  # key frames returned for display are shrunk to this size


def sample_frames(path: str | Path, sample_fps: float, max_seconds: float
                  ) -> tuple[list[tuple[float, np.ndarray]], dict[str, float]]:
    """``[(time_s, rgb_frame), ...]`` at ``sample_fps``, plus video info (fps, duration, truncated)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], {"fps": 0.0, "duration_s": 0.0, "truncated": False}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = fps if 1 <= fps <= 240 else 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = n / fps if n > 0 else 0.0
    frames, next_t, i = [], 0.0, 0
    while True:
        t = i / fps
        if t >= max_seconds:
            break
        ok, bgr = cap.read()
        if not ok:
            break
        if t + 1e-6 >= next_t:
            frames.append((round(t, 2), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            next_t += 1.0 / sample_fps
        i += 1
    cap.release()
    duration = max(duration, i / fps)
    return frames, {"fps": round(fps, 2), "duration_s": round(duration, 2),
                    "truncated": duration > max_seconds + 0.5}


def _shrink(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = DISPLAY_MAX_SIDE / max(h, w)
    return rgb if s >= 1 else cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def predict_video(path: str | Path, cfg: dict[str, Any] | None = None,
                  predictor: Predictor | None = None) -> dict[str, Any]:
    """Classify a short video.

    Returns a dict with:

    - ``status``: ``"ok"`` or ``"reupload"`` (unreadable video, or too few frames pass the quality gate)
    - ``messages``: plain-English reasons when ``status == "reupload"``
    - ``labels``: final detected labels, e.g. ``["damaged"]`` or ``["normal"]``
    - ``frame_counts`` / ``frame_share``: per label, how many / what share of the good frames show it
    - ``confidence``: per detected label, mean probability over the frames that show it
    - ``top_frames``: up to ``top_frames`` most confident frames ``{time_s, image, probabilities}``
    - ``frames``: per sampled frame ``{time_s, quality_ok, problems, probabilities}`` (for a timeline)
    - ``frames_sampled``, ``frames_good``, ``video`` (fps, duration, truncated), ``thresholds``
    """
    cfg = cfg or load_config()
    predictor = predictor or load_predictor(cfg)
    vc, q = cfg["inference"]["video"], cfg["quality"]
    keys, normal = predictor.label_keys, predictor.normal_key
    frames, info = sample_frames(path, vc["sample_fps"], vc["max_seconds"])
    result: dict[str, Any] = {
        "status": "ok", "messages": [], "labels": [], "frame_counts": {}, "frame_share": {},
        "confidence": {}, "top_frames": [], "frames": [], "frames_sampled": len(frames),
        "frames_good": 0, "video": info, "thresholds": predictor.thresholds,
    }
    if not frames:
        result["status"] = "reupload"
        result["messages"] = ["The video could not be read. Please upload an MP4 or MOV file of up to 30 seconds."]
        return result

    checks = [check_quality(rgb, cfg) for _, rgb in frames]
    good = [i for i, c in enumerate(checks) if c["ok"]]
    result["frames_good"] = len(good)
    result["frames"] = [{"time_s": t, "quality_ok": c["ok"], "problems": c["problems"], "probabilities": None}
                        for (t, _), c in zip(frames, checks)]
    if len(good) / len(frames) < q["min_good_frame_share"] or not good:
        common = Counter(p for c in checks for p in c["problems"]).most_common(2)
        result["status"] = "reupload"
        result["messages"] = [f"Only {len(good)} of {len(frames)} video frames are clear enough to judge."] + [
            MESSAGES[p].format(short_side=min(frames[0][1].shape[:2])) for p, _ in common]
        return result

    probs = predictor.probabilities([frames[i][1] for i in good])
    flags = predictor.decide(probs)
    for j, i in enumerate(good):
        result["frames"][i]["probabilities"] = {k: round(float(p), 4) for k, p in zip(keys, probs[j])}

    needed = min(vc["min_issue_frames"], len(good))
    counts = {k: int(flags[:, c].sum()) for c, k in enumerate(keys)}
    issues = [k for k in keys if k != normal and counts[k] >= needed]
    labels = issues or [normal]
    result["labels"] = labels
    result["frame_counts"] = counts
    result["frame_share"] = {k: round(counts[k] / len(good), 3) for k in keys}
    for k in labels:
        c = keys.index(k)
        rows = flags[:, c] == 1 if k != normal else np.ones(len(good), bool)
        result["confidence"][k] = round(float(probs[rows, c].mean()), 4) if rows.any() else 0.0

    # Most confident frames for the main label (the first detected issue, else normal)
    c = keys.index(labels[0])
    order = np.argsort(-probs[:, c])[: vc["top_frames"]]
    result["top_frames"] = [{"time_s": frames[good[j]][0], "image": _shrink(frames[good[j]][1]),
                             "probabilities": result["frames"][good[j]]["probabilities"]} for j in order]
    return result
