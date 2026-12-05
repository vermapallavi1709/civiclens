"""CivicLens label review page (CLAUDE.md §6, step 4).

Run from the repository root:

    CIVICLENS_DATA_ROOT="<path to civiclens/data>" .venv/bin/streamlit run src/civiclens/labelling/review_app.py

Two modes:
- **Grid**: 24 thumbnails per page. Tick only the wrong ones, then confirm the page. Unticked
  images are accepted as labelled; ticked ones go to Single mode to be fixed.
- **Single**: one image, toggle labels with the keyboard, then accept / reject / skip.

Every decision is appended to ``data/reviews.csv`` immediately and copied into ``master.csv``
every ``review.autosave_every`` decisions (or with the Save button).
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from civiclens.config import load_config
from civiclens.data.master import ISSUE_KEYS, LABEL_KEYS, load_master
from civiclens.labelling.reviews import (
    append_review,
    apply_reviews,
    load_reviews,
    merge_into_master,
    normalise_labels,
)

LABEL_SHORTCUTS = {"damaged": "1", "waterlogged": "2", "obstruction": "3", "missing_road": "4", "normal": "5"}
DAMAGE_SHORTCUTS = {"minor": "q", "severe": "w"}
WATER_SHORTCUTS = {"partial": "7", "most": "8", "full": "9"}  # C and R are reserved by Streamlit

st.set_page_config(page_title="CivicLens · Label review", layout="wide")
cfg = load_config()
R = cfg["resolved"]
ss = st.session_state
ss.setdefault("fix_queue", [])
ss.setdefault("skipped", set())
ss.setdefault("unsaved", 0)
ss.setdefault("done_this_session", 0)
ss.setdefault("edit", None)


# ---------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading master sheet…")
def _load_master(path: str, mtime: float) -> pd.DataFrame:
    return load_master(path)


@st.cache_data(max_entries=2000, show_spinner=False)
def _thumbnail(path: str, size: int = 320) -> bytes | None:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _load_prelabels(path: str, mtime: float) -> pd.DataFrame:
    """The current model's first guesses (scripts/prelabel_model.py), indexed by image_id."""
    return pd.read_csv(path).set_index("image_id")


PRELABELS_PATH = R["data_root"] / "model_prelabels.csv"
prelabels = (_load_prelabels(str(PRELABELS_PATH), PRELABELS_PATH.stat().st_mtime)
             if PRELABELS_PATH.exists() else pd.DataFrame())


def model_text(image_id: str) -> str:
    """e.g. 'model: damaged 0.82' for images the model has guessed, else ''."""
    if image_id not in prelabels.index:
        return ""
    m = prelabels.loc[image_id]
    return f"model: {m['model_label']} {m['model_p_damaged']:.2f}"


def image_path(row: pd.Series) -> Path:
    return R["review_images_root"] / row["filepath"]


def label_text(row) -> str:
    parts = []
    for k in LABEL_KEYS:
        if int(row[k]):
            level = row["damage_level"] if k == "damaged" else row["water_level"] if k == "waterlogged" else ""
            parts.append(f"{k} ({level})" if level else k)
    return " + ".join(parts) or "no label"


def record(image_id: str, action: str, labels: dict, damage_level: str = "", water_level: str = "",
           notes: str = "") -> None:
    append_review(R["reviews_csv"], image_id, action, labels, damage_level, water_level, notes)
    ss.unsaved += 1
    ss.done_this_session += 1
    if ss.unsaved >= cfg["review"]["autosave_every"]:
        save_to_master()


def save_to_master() -> None:
    n = merge_into_master(cfg)
    ss.unsaved = 0
    st.toast(f"Saved {n} reviewed images to master.csv")


if not R["master_csv"].exists():
    st.error(f"No master sheet at {R['master_csv']}. Set CIVICLENS_DATA_ROOT to your civiclens/data folder.")
    st.stop()

master = _load_master(str(R["master_csv"]), R["master_csv"].stat().st_mtime)
reviews = load_reviews(R["reviews_csv"])
df = apply_reviews(master, reviews)  # current labels including decisions not yet saved
reviewed_ids = set(reviews["image_id"])

# ---------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Label review")
    mode = st.radio("Mode", ["Grid", "Single"], horizontal=True,
                    help="Grid: confirm many correct images fast. Single: fix or label one at a time.")
    st.subheader("Filter")
    sources = sorted(df["source"].unique())
    default_sources = (sorted(set(prelabels["source"]) & set(sources)) if not prelabels.empty
                       else [s for s in sources if "india" in s]) or sources
    sel_sources = st.multiselect("Source", sources, default=default_sources)
    split_options = ["train", "val", "test", "ext_video", "ext_own", "none"]
    sel_splits = st.multiselect("Split", split_options, default=split_options,
                                help="To judge the model, check 'val' only: it never trained on those images.")
    category = st.selectbox("Category (current label)", ["any", *LABEL_KEYS], index=LABEL_KEYS.index("normal") + 1)
    statuses = st.multiselect("Status", ["auto", "clip", "reviewed", "rejected"], default=["auto", "clip"])
    level = ""
    if category == "damaged":
        level = st.selectbox("Damage level", ["any", "minor", "severe"])
    model_filter = "any"
    show_model = False
    if not prelabels.empty:
        show_model = st.radio(
            "Labels shown", ["dataset folder", "model's guess"], horizontal=True,
            help="'model's guess': each image shows what the model decided. Tick only the images where "
                 "the model is WRONG; the rest are accepted with the model's label.") == "model's guess"
        model_filter = st.selectbox(
            "Model's guess vs label", ["any", "disagree", "agree"],
            help="The current model's first guess (only for the sources added on 5 Dec). "
                 "'disagree' shows images where the model and the dataset folder label differ.")
    hide_reviewed = st.checkbox("Hide images already reviewed", value=True)
    grid_cols = st.slider("Images per row (grid)", 3, 6, cfg["review"]["grid_columns"],
                          help="Fewer per row = bigger images, easier to spot small potholes.")

    st.subheader("Progress")
    usable = df[df["label_status"] != "rejected"]
    prog = pd.DataFrame({
        "reviewed": (usable[usable["label_status"] == "reviewed"][LABEL_KEYS].sum()),
        "auto": (usable[usable["label_status"] == "auto"][LABEL_KEYS].sum()),
        "clip": (usable[usable["label_status"] == "clip"][LABEL_KEYS].sum()),
    }).astype(int)
    st.dataframe(prog, width="stretch")
    st.caption(f"Rejected: {int((df['label_status'] == 'rejected').sum())} · "
               f"This session: {ss.done_this_session} decisions")
    st.button(f"Save to master.csv ({ss.unsaved} unsaved)", on_click=save_to_master,
              disabled=ss.unsaved == 0, width="stretch")
    st.caption("Decisions are logged to reviews.csv immediately; saving copies them into master.csv.")

# ---------------------------------------------------------------------------- queue
if show_model:  # unreviewed images take the model's label (damage level unknown unless already set)
    m = df["image_id"].isin(prelabels.index) & ~df["image_id"].isin(reviewed_ids)
    model_dam = df.loc[m, "image_id"].map(prelabels["model_label"]).eq("damaged").astype(int)
    df.loc[m, "damage_level"] = df.loc[m, "damage_level"].where(model_dam.eq(1) & df.loc[m, "damaged"].eq(1), "")
    df.loc[m, "damaged"], df.loc[m, "normal"] = model_dam, 1 - model_dam
q = df[df["source"].isin(sel_sources) & df["label_status"].isin(statuses)
       & df["split"].replace("", "none").isin(sel_splits)]
if category != "any":
    q = q[q[category] == 1]
if level and level != "any":
    q = q[q["damage_level"] == level]
if hide_reviewed:
    q = q[~q["image_id"].isin(reviewed_ids)]
q = q[~q["image_id"].isin(ss.skipped)]
if model_filter != "any":
    q = q[q["image_id"].isin(prelabels.index)]
    model_damaged = q["image_id"].map(prelabels["model_label"]).eq("damaged")
    agree = model_damaged == q["image_id"].map(prelabels["folder_label"]).eq("damaged")
    q = q[agree] if model_filter == "agree" else q[~agree]
q = q.sample(frac=1, random_state=cfg["seed"]) if len(q) else q  # fixed random order
ss.fix_queue = [i for i in ss.fix_queue if i not in reviewed_ids]
rows = df.set_index("image_id")

# ---------------------------------------------------------------------------- grid mode
if mode == "Grid":
    grid_q = q[~q["image_id"].isin(ss.fix_queue)]  # flagged images wait in Single mode
    whose = "the model's guess" if show_model else "the label"
    st.markdown(f"**{len(grid_q):,} images to check.** Tick only the images where {whose} is **wrong**, "
                "then confirm. Unticked images are accepted as shown.")
    if ss.fix_queue:
        st.info(f"{len(ss.fix_queue)} flagged images are waiting in **Single** mode.")
    page = grid_q.head(cfg["review"]["grid_size"])
    if page.empty:
        st.success("Nothing left to check with these filters.")
        st.stop()
    ncol = grid_cols
    for start in range(0, len(page), ncol):
        cols = st.columns(ncol)
        for col, (_, r) in zip(cols, page.iloc[start:start + ncol].iterrows()):
            with col:
                thumb = _thumbnail(str(image_path(r)))
                if thumb is None:
                    st.error("unreadable")
                else:
                    st.image(thumb, width="stretch")
                st.caption(" · ".join(t for t in (label_text(r), model_text(r["image_id"])) if t))
                st.checkbox("wrong", key=f"flag_{r['image_id']}")

    def confirm_page(ids: list[str]) -> None:
        for image_id in ids:
            if ss.get(f"flag_{image_id}"):
                if image_id not in ss.fix_queue:
                    ss.fix_queue.append(image_id)
            else:
                r = rows.loc[image_id]
                record(image_id, "accept", {k: int(r[k]) for k in LABEL_KEYS}, r["damage_level"], r["water_level"])

    st.button("✓ Confirm page  (Enter)", type="primary", shortcut="Enter", on_click=confirm_page,
              args=(page["image_id"].tolist(),), width="stretch")
    st.stop()

# ---------------------------------------------------------------------------- single mode
queue_ids = ss.fix_queue + [i for i in q["image_id"] if i not in ss.fix_queue]
if not queue_ids:
    st.success("Nothing left to review with these filters.")
    st.stop()
current = queue_ids[0]
r = rows.loc[current]
if ss.edit is None or ss.edit["id"] != current:
    ss.edit = {"id": current, "labels": {k: int(r[k]) for k in LABEL_KEYS},
               "damage_level": r["damage_level"], "water_level": r["water_level"], "notes": r["notes"]}
ed = ss.edit


def toggle(key: str) -> None:
    ed["labels"][key] = 1 - ed["labels"][key]
    if key == "normal" and ed["labels"]["normal"]:
        for k in ISSUE_KEYS:
            ed["labels"][k] = 0
    elif key != "normal" and ed["labels"][key]:
        ed["labels"]["normal"] = 0


def set_level(field: str, value: str) -> None:
    ed[field] = value


def decide(action: str) -> None:
    labels = normalise_labels(ed["labels"])
    if action == "accept":
        if sum(labels.values()) == 0:
            ss.warn = "Choose at least one label (or Reject)."
            return
        if labels["damaged"] and not ed["damage_level"]:
            ss.warn = "Choose a damage level: minor (Q) or severe (W)."
            return
        if labels["waterlogged"] and not ed["water_level"]:
            ss.warn = "Choose a water level: partial (7), most (8) or full (9)."
            return
    record(ed["id"], action, labels, ed["damage_level"], ed["water_level"], ss.get("notes_input", ""))
    if ed["id"] in ss.fix_queue:
        ss.fix_queue.remove(ed["id"])
    ss.edit = None


def skip() -> None:
    if ed["id"] in ss.fix_queue:
        ss.fix_queue.remove(ed["id"])
    ss.skipped.add(ed["id"])
    ss.edit = None


left, right = st.columns([3, 2])
with left:
    tag = " · flagged in grid" if current in ss.fix_queue else ""
    st.caption(f"{current} · {r['source']} · {r['width']}×{r['height']} · status: {r['label_status']}{tag} · "
               f"{len(queue_ids):,} left")
    if model_text(current):
        st.info(f"Label: **{label_text(r)}** · {model_text(current)}")
    try:
        st.image(str(image_path(r)), width="stretch")
    except Exception:
        st.error("Image could not be opened. Reject it (X).")

with right:
    st.markdown("**Labels** (press 1–5 to toggle)")
    for k in LABEL_KEYS:
        on = bool(ed["labels"][k])
        st.button(f"{'✅' if on else '⬜'} {k}  ({LABEL_SHORTCUTS[k]})", key=f"t_{k}", on_click=toggle, args=(k,),
                  type="primary" if on else "secondary", shortcut=LABEL_SHORTCUTS[k], width="stretch")
    if ed["labels"]["damaged"]:
        st.markdown("**Damage level**")
        cols = st.columns(2)
        for c, (lvl, sc) in zip(cols, DAMAGE_SHORTCUTS.items()):
            c.button(f"{lvl} ({sc.upper()})", key=f"d_{lvl}", on_click=set_level, args=("damage_level", lvl),
                     type="primary" if ed["damage_level"] == lvl else "secondary", shortcut=sc, width="stretch")
    if ed["labels"]["waterlogged"]:
        st.markdown("**Water level** (how much of the road is under water)")
        cols = st.columns(3)
        for c, (lvl, sc) in zip(cols, WATER_SHORTCUTS.items()):
            c.button(f"{lvl} ({sc.upper()})", key=f"w_{lvl}", on_click=set_level, args=("water_level", lvl),
                     type="primary" if ed["water_level"] == lvl else "secondary", shortcut=sc, width="stretch")
    st.text_input("Notes (optional)", value=ed["notes"], key="notes_input")
    if ss.get("warn"):
        st.warning(ss.pop("warn"))
    a, b, c = st.columns(3)
    a.button("✓ Accept (Enter)", type="primary", on_click=decide, args=("accept",), shortcut="Enter", width="stretch")
    b.button("✗ Reject (X)", on_click=decide, args=("reject",), shortcut="x", width="stretch",
             help="Remove from the dataset, e.g. no road visible, duplicate, unusable image.")
    c.button("→ Skip (S)", on_click=skip, shortcut="s", width="stretch")
    st.caption("Current: " + label_text({**ed["labels"], "damage_level": ed["damage_level"],
                                          "water_level": ed["water_level"]}))
