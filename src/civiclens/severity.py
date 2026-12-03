"""Rule-based severity score (CLAUDE.md §10).

Severity is not learned (no dataset labels it). It is a simple points system with every weight in
``config.yaml`` (``severity:``), and each point added comes with a plain-English reason that the
app shows to the citizen:

- **base points** for the worst detected issue (e.g. damaged minor 2, damaged severe 4),
- **context points**: highway / main road, school or hospital nearby, issue present for a long time,
- **model points**: very high model confidence (unless it was already used to estimate the
  damage level); more than one issue at once.

The total is mapped to ``Low`` / ``Medium`` / ``High`` / ``Critical`` with the bands in config.
A road with no issue gets level ``None`` and score 0.

The model does not output ``damage_level`` (minor / severe), so unless it is known it is
**estimated** from the damaged probability (for videos, also requiring the damage in most frames).
This is an approximation and the reason text says so.
"""

from __future__ import annotations

from typing import Any

from civiclens.config import load_config

ISSUE_NAMES = {"damaged": "Damaged road", "waterlogged": "Waterlogged road",
               "obstruction": "Obstruction on the road", "missing_road": "Missing road / road cut"}
ROAD_TYPE_NAMES = {"highway": "a highway", "main_road": "a main road", "lane": "a lane"}
WATER_NAMES = {"partial": "partly", "most": "mostly", "full": "fully"}
DURATION_NAMES = {"under_week": "less than a week", "one_to_four_weeks": "1 to 4 weeks",
                  "over_month": "more than a month"}


def estimate_damage_level(probability: float, frame_share: float | None,
                          cfg: dict[str, Any]) -> tuple[str, str]:
    """``("minor" | "severe", why)``: severe when the damaged probability is high.

    For a video the probability is the mean over the frames showing damage, and the damage must
    also be seen in at least ``severe_min_frame_share`` of the frames (a guard, so one very clear
    moment in a long video does not make it severe). Frame share alone never makes damage severe:
    a slow pan over a small crack also shows it in most frames.
    """
    e = cfg["severity"]["damage_level_estimate"]
    if probability < e["severe_min_probability"]:
        return "minor", f"model confidence {probability:.2f}"
    if frame_share is not None and frame_share < e["severe_min_frame_share"]:
        return "minor", f"damage seen in only {frame_share:.0%} of video frames"
    return "severe", f"high model confidence {probability:.2f}"


def _fmt(points: float) -> str:
    return f"+{points:g}"


def score_severity(report: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Severity for one report.

    ``report`` keys (all optional except ``labels``):

    - ``labels``: detected labels, e.g. ``["damaged"]`` or ``["normal"]``
    - ``confidence``: ``{label: probability}`` for the detected labels
    - ``frame_share``: ``{label: share of video frames}`` (videos only)
    - ``damage_level`` / ``water_level``: when known (otherwise damage level is estimated)
    - ``road_type``: ``highway`` / ``main_road`` / ``lane``
    - ``near_school_or_hospital``: bool
    - ``duration``: ``under_week`` / ``one_to_four_weeks`` / ``over_month``

    Returns ``{level, score, reasons, damage_level}``.
    """
    cfg = cfg or load_config()
    s = cfg["severity"]
    issues = [k for k in report.get("labels", []) if k in ISSUE_NAMES]
    if not issues:
        return {"level": "None", "score": 0.0, "reasons": ["No road issue was detected."], "damage_level": None}

    conf = report.get("confidence") or {}
    share = report.get("frame_share") or {}
    reasons: list[str] = []
    damage_level = None
    confidence_used = False  # don't count high confidence twice (estimate + bonus)

    # Base points: the worst detected issue
    base_options: list[tuple[float, str]] = []
    for k in issues:
        if k == "damaged":
            damage_level = report.get("damage_level")
            if damage_level in ("minor", "severe"):
                why = "reported"
            else:
                damage_level, why = estimate_damage_level(conf.get(k, 0.0), share.get(k), cfg)
                confidence_used = why.startswith("high model confidence")
                why = f"estimated from {why}"
            base_options.append((s["base"][f"damaged_{damage_level}"], f"{ISSUE_NAMES[k]}, {damage_level} ({why})"))
        elif k == "waterlogged":
            level = report.get("water_level") or "most"
            base_options.append((s["base"][f"waterlogged_{level}"], f"{ISSUE_NAMES[k]}, {WATER_NAMES[level]} under water"))
        else:
            base_options.append((s["base"][k], ISSUE_NAMES[k]))
    base, base_reason = max(base_options)
    score = float(base)
    reasons.append(f"{base_reason} ({_fmt(base)})")
    for pts, why in sorted(base_options, reverse=True)[1:]:
        reasons.append(f"Also detected: {why}")
    if len(issues) > 1:
        score += s["multiple_issues"]
        reasons.append(f"More than one issue at the same place ({_fmt(s['multiple_issues'])})")

    # Context from the citizen
    road = report.get("road_type")
    if road in s["road_type"] and s["road_type"][road] > 0:
        score += s["road_type"][road]
        reasons.append(f"On {ROAD_TYPE_NAMES[road]} with more traffic ({_fmt(s['road_type'][road])})")
    if report.get("near_school_or_hospital"):
        score += s["near_school_or_hospital"]
        reasons.append(f"Near a school or hospital ({_fmt(s['near_school_or_hospital'])})")
    dur = report.get("duration")
    if dur in s["duration"] and s["duration"][dur] > 0:
        score += s["duration"][dur]
        reasons.append(f"Present for {DURATION_NAMES[dur]} ({_fmt(s['duration'][dur])})")

    # Model confidence
    hc = s["high_confidence"]
    top = max((conf.get(k, 0.0) for k in issues), default=0.0)
    if top >= hc["min_probability"] and not confidence_used:
        score += hc["points"]
        reasons.append(f"The model is very confident ({top:.2f}) ({_fmt(hc['points'])})")

    level = "Low"
    for name, cut in sorted(s["levels"].items(), key=lambda kv: kv[1]):
        if score >= cut:
            level = name
    return {"level": level, "score": round(score, 2), "reasons": reasons, "damage_level": damage_level}
