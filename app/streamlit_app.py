"""CivicLens AI — the citizen-facing app (CLAUDE.md §12).

Snap. Detect. Report. Four screens:

1. **Report an issue (Snap):** upload a photo or short video, location (from the photo or typed),
   road type, school/hospital nearby, how long, optional description.
2. **Analysis result (Detect):** what our trained model found, with confidence, and the severity
   with plain-English reasons. Poor photos are sent back with a request to re-upload.
3. **Complaint (Report):** an editable formal complaint (English or Hindi), then Save.
4. **My reports:** every saved report from SQLite.

Run from the repository root:

    .venv/bin/streamlit run app/streamlit_app.py

Everything runs on this computer except the optional complaint-writing call to Claude.
"""

from __future__ import annotations

import io
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from civiclens import storage
from civiclens.complaint import LANGUAGES, generate_complaint_with_source
from civiclens.config import load_config
from civiclens.inference import load_image, load_predictor, predict_image, predict_video, read_gps
from civiclens.severity import score_severity

st.set_page_config(page_title="CivicLens AI", page_icon="🛣️", layout="wide")

PAGES = ["1 · Report an issue", "2 · Analysis result", "3 · Complaint", "4 · My reports"]
PHOTO_TYPES = ["jpg", "jpeg", "png", "webp"]
VIDEO_TYPES = ["mp4", "mov", "m4v", "avi"]
ROAD_TYPES = {"main_road": "Main road", "highway": "Highway", "lane": "Lane / local street"}
DURATIONS = {"under_week": "Less than a week", "one_to_four_weeks": "1 to 4 weeks", "over_month": "More than a month"}
LABEL_NAMES = {"damaged": "Damaged road", "normal": "Normal road", "waterlogged": "Waterlogged road",
               "obstruction": "Obstruction", "missing_road": "Missing road"}
SEVERITY_COLOURS = {"None": "#6b7280", "Low": "#15803d", "Medium": "#b45309", "High": "#c2410c",
                    "Critical": "#b91c1c"}
SOURCE_NAMES = {"openrouter": "Written by a free AI model (Gemma, via OpenRouter) from the verified facts",
                "ollama": "Written by a free local AI model (Ollama) from the verified facts",
                "anthropic": "Written by Claude from the verified facts",
                "template": "Written from the standard template",
                "none": ""}


# --------------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------------
@st.cache_resource
def get_config() -> dict:
    return load_config()


@st.cache_resource(show_spinner="Loading the CivicLens model…")
def get_predictor():
    return load_predictor(get_config())


cfg = get_config()
DB = storage.default_db_path(cfg)
ss = st.session_state
ss.setdefault("page", PAGES[0])
if "next_page" in ss:  # a screen asked to move on; apply it before the sidebar radio is drawn
    ss.page = ss.pop("next_page")


def go(page: str) -> None:
    """Button callback: switch screen (runs before the next rerun draws the sidebar)."""
    ss.page = page


def reset_report() -> None:
    for k in ["media", "analysis", "complaints", "saved_id", "context"]:
        ss.pop(k, None)
    ss.page = PAGES[0]


def severity_badge(level: str) -> str:
    colour = SEVERITY_COLOURS.get(level, "#6b7280")
    text = "No issue" if level == "None" else level
    return (f"<span style='background:{colour};color:white;padding:4px 14px;border-radius:14px;"
            f"font-weight:600;font-size:1.05rem'>{text}</span>")


def location_line(loc: dict) -> str:
    parts = []
    if loc.get("address"):
        parts.append(loc["address"])
    if loc.get("lat") is not None:
        parts.append(f"{loc['lat']:.5f}, {loc['lon']:.5f}")
    return " · ".join(parts) or "—"


# --------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------
with st.sidebar:
    st.title("🛣️ CivicLens AI")
    st.caption("Snap. Detect. Report.")
    st.radio("Screens", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    try:
        info = get_predictor().info
        st.caption(f"Model: MobileNetV4, input {info['input_size']} px, "
                   f"damaged threshold {info['thresholds'].get('damaged')}")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    st.caption("This version detects **damaged roads** (potholes, cracks). "
               "Waterlogging, obstructions and missing roads are planned for a later version.")
    if ss.get("analysis"):
        st.button("Start a new report", on_click=reset_report, width="stretch")


# --------------------------------------------------------------------------------------------
# Screen 1: Report an issue (Snap)
# --------------------------------------------------------------------------------------------
def screen_report() -> None:
    st.header("Report a road problem")
    st.write("Upload a clear photo, or a video of up to 30 seconds, of the road problem.")
    up = st.file_uploader("Photo or video", type=PHOTO_TYPES + VIDEO_TYPES)

    gps = None
    is_video = bool(up) and Path(up.name).suffix.lower().lstrip(".") in VIDEO_TYPES
    if up and not is_video:
        data = up.getvalue()
        gps = read_gps(io.BytesIO(data))
        c1, c2 = st.columns([1, 1])
        c1.image(load_image(data)[0], caption=up.name, width="stretch")
        with c2:
            if gps:
                st.success(f"📍 Location found in the photo: {gps[0]:.5f}, {gps[1]:.5f}")
                st.map(pd.DataFrame({"lat": [gps[0]], "lon": [gps[1]]}), zoom=15, height=220)
            else:
                st.info("This photo has no location data (common for WhatsApp photos). "
                        "Please type the address below.")
    elif up:
        st.video(up.getvalue())
        st.info("Videos carry no location here. Please type the address below.")

    st.subheader("Where and what")
    address = st.text_input("Address or landmark" + ("" if gps else " (required)"),
                            placeholder="e.g. MG Road, near Metro pillar 42, Bengaluru")
    c1, c2, c3 = st.columns(3)
    road = c1.selectbox("Road type", list(ROAD_TYPES), format_func=ROAD_TYPES.get)
    duration = c2.selectbox("How long has it been there?", list(DURATIONS), format_func=DURATIONS.get)
    near = c3.checkbox("School or hospital nearby")
    description = st.text_area("Description (optional, any language)", max_chars=1000,
                               placeholder="Anything that helps the authority find and fix it")

    if st.button("Analyse", type="primary", disabled=up is None):
        if not gps and not address.strip():
            st.error("Please add an address or landmark, so the authority can find the problem.")
            return
        data = up.getvalue()
        suffix = Path(up.name).suffix.lower()
        with st.spinner("Checking the image and running the model…"):
            if is_video:
                with tempfile.NamedTemporaryFile(suffix=suffix) as f:
                    f.write(data)
                    f.flush()
                    result = predict_video(f.name, cfg, get_predictor())
                messages = result["messages"]
            else:
                result = predict_image(data, cfg, get_predictor())
                messages = result["quality"]["messages"]
        if result["status"] == "reupload":
            st.error("**Please upload a clearer " + ("video" if is_video else "photo") + ".**")
            for m in messages:
                st.write(f"- {m}")
            return
        context = {"road_type": road, "near_school_or_hospital": near, "duration": duration,
                   "description": description.strip()}
        severity = score_severity({**result, **context}, cfg)
        ss.media = {"data": data, "suffix": suffix, "type": "video" if is_video else "photo", "name": up.name}
        ss.context = {**context, "location": {"lat": gps[0] if gps else None, "lon": gps[1] if gps else None,
                                              "address": address.strip() or None,
                                              "source": "exif" if gps else "manual"}}
        ss.analysis = {"result": result, "severity": severity}
        ss.pop("complaints", None)
        ss.pop("saved_id", None)
        ss.next_page = PAGES[1]
        st.rerun()


# --------------------------------------------------------------------------------------------
# Screen 2: Analysis result (Detect)
# --------------------------------------------------------------------------------------------
def screen_result() -> None:
    st.header("Analysis result")
    if not ss.get("analysis"):
        st.info("Nothing analysed yet.")
        st.button("Report an issue", on_click=go, args=(PAGES[0],))
        return
    r, sev, media = ss.analysis["result"], ss.analysis["severity"], ss.media
    issues = [k for k in r["labels"] if k != "normal"]

    left, right = st.columns([1.1, 1])
    with left:
        if media["type"] == "photo":
            st.image(load_image(media["data"])[0], width="stretch")
        else:
            st.caption(f"Most telling frames (of {r['frames_good']} clear frames, "
                       f"{r['video']['duration_s']:.0f} s video"
                       + (", first 30 s used" if r["video"]["truncated"] else "") + ")")
            cols = st.columns(len(r["top_frames"]) or 1)
            for col, fr in zip(cols, r["top_frames"]):
                col.image(fr["image"], caption=f"{fr['time_s']:.1f} s", width="stretch")
    with right:
        if issues:
            for k in issues:
                conf = r["confidence"].get(k, 0.0)
                st.subheader(f"⚠️ {LABEL_NAMES.get(k, k)}")
                st.progress(min(conf, 1.0), text=f"Model confidence {conf:.0%}")
                if conf < 0.5:
                    st.caption("The model is not sure about this one. It reports possible damage "
                               "so that a hazard is not missed; an inspector should confirm it.")
                if media["type"] == "video":
                    st.caption(f"Seen in {r['frame_counts'][k]} of {r['frames_good']} frames "
                               f"({r['frame_share'][k]:.0%})")
            if sev.get("damage_level"):
                st.caption(f"Estimated damage level: **{sev['damage_level']}** (an estimate from the "
                           "model's confidence, not a measurement)")
        else:
            st.subheader("✅ No road damage detected")
            st.write("The model sees a normal road here. If you think it is wrong, try a closer photo "
                     "of the problem.")
        st.markdown(f"**Severity** &nbsp; {severity_badge(sev['level'])} &nbsp; "
                    f"<span style='color:#6b7280'>score {sev['score']:g}</span>", unsafe_allow_html=True)
        for reason in sev["reasons"]:
            st.write(f"- {reason}")
        st.caption(f"📍 {location_line(ss.context['location'])}")

    with st.expander("How the model decided"):
        thr = r["thresholds"]
        if media["type"] == "photo":
            probs = r["probabilities"]
            st.write(pd.DataFrame({"probability": probs, "threshold": {k: thr[k] for k in probs}}))
            st.caption("A label is reported when its probability reaches its threshold. "
                       "'Normal' is reported only when no issue is found. Image quality: "
                       + ", ".join(f"{k} {v}" for k, v in r["quality"]["metrics"].items()))
        else:
            rows = [{"time (s)": f["time_s"], "clear": f["quality_ok"],
                     **({f"p({k})": v for k, v in f["probabilities"].items()} if f["probabilities"] else {})}
                    for f in r["frames"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"An issue is reported only when it appears in at least "
                       f"{cfg['inference']['video']['min_issue_frames']} frames. Thresholds: {thr}")

    c1, c2 = st.columns([1, 4])
    c1.button("← Back", on_click=go, args=(PAGES[0],))
    if issues:
        c2.button("Write the complaint →", type="primary", on_click=go, args=(PAGES[2],))


# --------------------------------------------------------------------------------------------
# Screen 3: Complaint (Report)
# --------------------------------------------------------------------------------------------
def build_report() -> dict:
    r, sev = ss.analysis["result"], ss.analysis["severity"]
    return {**ss.context, "labels": r["labels"], "confidence": r["confidence"], "severity": sev,
            "damage_level": sev.get("damage_level"), "date": date.today().isoformat()}


def screen_complaint() -> None:
    st.header("Your complaint")
    if not ss.get("analysis"):
        st.info("Nothing analysed yet.")
        st.button("Report an issue", on_click=go, args=(PAGES[0],))
        return
    if not [k for k in ss.analysis["result"]["labels"] if k != "normal"]:
        st.info("No road issue was detected, so there is nothing to complain about.")
        return
    if ss.get("saved_id"):
        st.success(f"Report #{ss.saved_id} is saved.")
        c1, c2 = st.columns([1, 4])
        c1.button("My reports", on_click=go, args=(PAGES[3],))
        c2.button("Report another issue", on_click=reset_report)
        return

    lang = st.radio("Language", list(cfg["complaint"]["languages"]), format_func=LANGUAGES.get,
                    horizontal=True)
    ss.setdefault("complaints", {})
    if lang not in ss.complaints:
        with st.spinner("Writing the complaint…"):
            ss.complaints[lang] = generate_complaint_with_source(build_report(), lang, cfg)
            ss[f"complaint_text_{lang}"] = ss.complaints[lang][0]
    source = ss.complaints[lang][1]
    note = SOURCE_NAMES.get(source, source)
    if source == "template" and cfg["complaint"]["provider"] != "template":
        note += {"openrouter": " (the AI writer was not reachable: no OPENROUTER_API_KEY set, "
                               "no internet, or the free daily limit was reached)",
                 "ollama": " (the local AI model was not reachable: is Ollama installed and running?)",
                 "anthropic": " (Claude was not reachable: no API key set, or no internet)"}.get(
                     cfg["complaint"]["provider"], " (the AI writer was not reachable)")
    st.caption(note + ". Please check it and edit anything before saving.")
    text = st.text_area("Complaint text", key=f"complaint_text_{lang}", height=260)
    c1, c2, c3 = st.columns([1, 1, 3])
    c1.button("← Back", on_click=go, args=(PAGES[1],))
    if c2.button("Rewrite"):
        ss.complaints.pop(lang, None)
        st.rerun()
    if c3.button("Save report", type="primary", disabled=not text.strip()):
        rep, media, r = build_report(), ss.media, ss.analysis["result"]
        loc = rep["location"]
        ss.saved_id = storage.save_report(DB, {
            "media_type": media["type"], "media_path": storage.save_media(media["data"], media["suffix"], cfg),
            "labels": r["labels"], "confidence": r["confidence"], "damage_level": rep["damage_level"],
            "severity_level": rep["severity"]["level"], "severity_score": rep["severity"]["score"],
            "severity_reasons": rep["severity"]["reasons"], "latitude": loc["lat"], "longitude": loc["lon"],
            "address": loc["address"], "location_source": loc["source"], "road_type": rep["road_type"],
            "near_school_or_hospital": rep["near_school_or_hospital"], "duration": rep["duration"],
            "description": rep["description"] or None, "complaint": text.strip(), "language": lang,
            "complaint_source": source, "model_checkpoint": cfg["inference"]["checkpoint"],
        })
        st.rerun()


# --------------------------------------------------------------------------------------------
# Screen 4: My reports
# --------------------------------------------------------------------------------------------
def screen_reports() -> None:
    st.header("My reports")
    reports = storage.list_reports(DB)
    if not reports:
        st.info("No reports saved yet.")
        st.button("Report an issue", on_click=go, args=(PAGES[0],))
        return
    table = pd.DataFrame([{
        "ID": r["id"], "Date": r["created_at"][:16].replace("T", " "),
        "Category": ", ".join(LABEL_NAMES.get(k, k) for k in r["labels"]),
        "Severity": r["severity_level"], "Location": location_line(
            {"address": r["address"], "lat": r["latitude"], "lon": r["longitude"]}),
        "Status": r["status"].replace("_", " "),
    } for r in reports])
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download as CSV", table.to_csv(index=False).encode(), "civiclens_reports.csv", "text/csv")

    st.subheader("Report details")
    pick = st.selectbox("Report", [r["id"] for r in reports], format_func=lambda i: f"#{i}")
    rep = next(r for r in reports if r["id"] == pick)
    c1, c2 = st.columns([1, 1.4])
    with c1:
        path = Path(cfg["resolved"]["data_root"]) / (rep["media_path"] or "")
        if rep["media_path"] and path.exists():
            if rep["media_type"] == "photo":
                st.image(load_image(path)[0], width="stretch")
            else:
                st.video(path.read_bytes())
        st.markdown(f"**Severity** &nbsp; {severity_badge(rep['severity_level'] or 'None')}",
                    unsafe_allow_html=True)
        for reason in rep["severity_reasons"] or []:
            st.write(f"- {reason}")
    with c2:
        st.text_area("Complaint", rep["complaint"] or "", height=240, disabled=True, key=f"view_{pick}")
        new = st.selectbox("Status", storage.STATUSES, index=storage.STATUSES.index(rep["status"]),
                           format_func=lambda s: s.replace("_", " "), key=f"status_{pick}")
        if new != rep["status"]:
            storage.update_status(DB, pick, new)
            st.rerun()


{PAGES[0]: screen_report, PAGES[1]: screen_result, PAGES[2]: screen_complaint, PAGES[3]: screen_reports}[ss.page]()
