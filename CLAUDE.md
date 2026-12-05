# CivicLens AI — Project Guide for Claude Code

> **Snap. Detect. Report. Governance at your fingertips.**

CivicLens AI is an AI MasterClass (Cohort 1.0) capstone. A citizen uploads a photo or short video of a road problem. A **vision model that we train ourselves** identifies the issue, a **rule-based score** rates its severity, and an **LLM** writes a formal complaint.

The core of this project is **training and evaluating our own computer-vision model**. The app exists to show that model working. Never replace the trained model with a third-party vision API.

- **Team:** 1 person. They own data collection, labelling and review. Claude Code writes the code.
- **Deadline:** 15 December 2026 (project runs 28 Nov to 15 Dec).
- **Full design document:** https://claude.ai/artifact/LvLaty6ELNoWTa2V5M8Mpp (source of truth for decisions)

---

## 1. Scope

### The five categories (multi-label)

One image can contain more than one issue (for example a waterlogged pothole). Use these exact label keys everywhere: code, CSVs, folder names, config.

| Label key | Category | Includes | Sub-level |
|---|---|---|---|
| `damaged` | Damaged road | Potholes, cracks, broken surface | `minor` / `severe` |
| `waterlogged` | Waterlogged road | Standing water or flooding on the road | `partial` / `most` / `full` |
| `obstruction` | Obstruction | Fallen tree, boulders or landslide debris, dumped material, abandoned vehicle | none |
| `missing_road` | Missing road | Road cut or construction work, washout or cave-in | none |
| `normal` | Normal road | No issue, including look-alikes: speed breakers, manholes, patched repairs | none |

Rules:
- `normal` = 1 only when all four issue labels are 0. It is never combined with another label.
- Sub-levels are **metadata for severity scoring**, not extra model outputs.

> **Scope decision (2 Dec 2026 checkpoint): the model covers `damaged` and `normal` only.**
> `waterlogged`, `obstruction` and `missing_road` had 2, 46 and 23 reviewed images (minimum 400) and move to
> future scope. All five label keys stay in `master.csv` so reviewed labels are kept, but the active
> labels are set in `config.yaml` (`labels.active_issue_keys`). Images whose only issue is an inactive
> category are excluded from training (they are neither `damaged` nor `normal`). Sections below that
> mention the other three categories describe the future version; severity, the app and the complaint
> handle `damaged` only for now.

### Inputs
- Phone photos, including WhatsApp-compressed images (low resolution, no GPS data)
- Short videos up to 30 seconds
- Location: GPS from the photo's EXIF data, or a manual pin/address when missing
- Optional free-text description (may be in Hindi or another Indian language)
- Optional context: road type (highway / main road / lane), school or hospital nearby, how long the issue has existed

### Outputs
- Detected categories with confidence
- Severity: `Low` / `Medium` / `High` / `Critical`
- An LLM-written complaint, editable by the citizen
- A saved report in SQLite

### Out of scope (do not build)
- Traffic jams and accidents
- Dashcam, CCTV or drone footage
- Garbage, streetlights, drainage (future versions)
- Government portal integration, user accounts, authentication
- Object detection or segmentation models (we do image-level classification only)

---

## 2. Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch |
| Model library | timm **1.0 or later** (required for MobileNetV4) |
| Augmentation | Albumentations |
| Image / video | OpenCV, Pillow (EXIF GPS) |
| Pre-labelling | CLIP via `open_clip_torch` (zero-shot) |
| Data quality | `imagehash`, Pandas |
| Evaluation | scikit-learn, Matplotlib |
| Training compute | Google Colab GPU |
| App | Streamlit |
| Complaint text | LLM API (provider not chosen yet — keep it behind one function) |
| Storage | SQLite |

Pin all versions in `requirements.txt`. Do not add new major dependencies without stating why.

---

## 3. Repository layout

```
civiclens/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml          # paths, label keys, thresholds, hyperparameters, seed
├── data/                    # NOT committed to git (see .gitignore)
│   ├── raw/<source_name>/   # downloads exactly as received
│   ├── images/              # cleaned, renamed images used for training
│   ├── own_photos/          # team's phone photos — TEST ONLY
│   └── master.csv           # one row per image (see §4)
├── notebooks/               # Colab notebooks, numbered in run order
│   ├── 01_download.ipynb
│   ├── 02_build_master.ipynb
│   ├── 03_prelabel_clip.ipynb
│   ├── 04_clean_dedupe.ipynb
│   ├── 05_split.ipynb
│   ├── 06_train.ipynb
│   └── 07_evaluate.ipynb
├── src/civiclens/
│   ├── data/                # downloaders, master sheet, dedupe, splits, dataset class
│   ├── labelling/           # CLIP pre-labelling + Streamlit review page
│   ├── model/               # model builder, training loop, thresholds
│   ├── inference/           # image + video prediction, frame aggregation
│   ├── severity.py          # rule-based severity score
│   ├── complaint.py         # LLM complaint generation
│   └── storage.py           # SQLite
├── app/
│   └── streamlit_app.py     # the citizen-facing app
├── models/                  # trained weights (NOT committed; share via Drive)
└── reports/                 # metrics, confusion matrices, charts for the report
```

Notebooks should stay thin: they call functions in `src/civiclens/`, so the same code runs in Colab and in the app.

---

## 4. The master sheet (`data/master.csv`)

Every image in the project has exactly one row. This file is the single source of truth for labels and splits, and it becomes the dataset table in the final report.

| Column | Type | Meaning |
|---|---|---|
| `image_id` | str | Unique ID, also the filename stem in `data/images/` |
| `filepath` | str | Path relative to `data/` |
| `source` | str | Source dataset name (e.g. `rdd2022_india`, `kaggle_roadway_flooding`) |
| `source_url` | str | Where it came from |
| `licence` | str | e.g. `CC BY 4.0`, `MIT`, `unknown` |
| `group_id` | str | Original photo / video / capture sequence. **Splits are made on this.** |
| `damaged`, `waterlogged`, `obstruction`, `missing_road`, `normal` | 0/1 | Labels |
| `damage_level` | `minor`/`severe`/empty | From RDD2022 classes (see §6) |
| `water_level` | `partial`/`most`/`full`/empty | Tagged by the human reviewer |
| `label_status` | `auto`/`clip`/`reviewed`/`rejected` | Where the labels came from |
| `clip_scores` | JSON str | Zero-shot scores, kept for analysis |
| `width`, `height` | int | Image size |
| `phash` | str | Perceptual hash for duplicate detection |
| `split` | `train`/`val`/`test`/`ext_video`/`ext_own` | Assigned in notebook 05 |
| `notes` | str | Free text from the reviewer |

Rules:
- Only rows with `label_status == "reviewed"` (or `auto` for trusted RDD2022 labels) are used for training.
- `rejected` rows stay in the sheet, so the report can show how many were removed and why.
- Never edit labels anywhere except through the sheet or the review page that writes to it.

---

## 5. Data sources and targets

| Category | Sources | Target | Notes |
|---|---|---|---|
| `damaged` | RDD2022 (https://github.com/sekilab/RoadDamageDetector) — India first, then Japan, Czech | 1,500 | Images that contain damage boxes |
| `waterlogged` | Kaggle *Roadway Flooding Image Dataset*; Flood10k **flooded images only** | 1,000 | Keep road photos only; human tags `water_level` |
| `obstruction` | 4–6 Roboflow Universe datasets (fallen tree, road debris, landslide) | 700 | Remove images with no visible road |
| `missing_road` | Roboflow road-construction dataset; Wikimedia Commons *Washouts*; Mapillary (India) | 500 | Hardest category; washouts are rare |
| `normal` | RDD2022 images with no damage boxes; flood datasets' non-flooded road images | 1,500 | Deliberately include speed breakers, manholes, patches |
| own photos | Team's phone photos of local roads | 200–300 | `split = ext_own`, **never trained on** |
| `damaged`, `normal` (added 5 Dec) | Zenodo *Normal-Pothole-dataset* (CC BY 4.0, 2,500 + 2,500 close-up phone photos); Mendeley *Water-filled and dry potholes* (CC BY 4.0, 713 UK phone photos with boxes) | as reviewed | The first model saw only dashcam views and was unsure on phone photos. Zenodo folder labels are reviewed by a person (some web images with stock watermarks are rejected); new rows get their own 70/15/15 split, old splits stay frozen |

Rules:
- **Cap:** no category above 3,000 training images (raised from 1,500 on 5 Dec 2026 for the extra phone-photo sources). Sample down, preferring Indian images.
- **Minimum:** 400 reviewed images per category. At the day-5 checkpoint (2 Dec), any category below 400 moves to future scope. Report this; do not quietly drop it.
- **Licensing:** record the licence for every source. Prefer CC BY 4.0 / MIT. Do **not** bulk-scrape Google Images or YouTube. Do not use Flood10k's "normal" images (their licensing is unclear).
- Roboflow detection datasets: use the **whole image** with an image-level label; ignore their boxes except to confirm the label.
- Download into `data/raw/<source_name>/` untouched, then copy into `data/images/` with new `image_id` filenames.

---

## 6. Labelling workflow

1. **Register** every downloaded image in `master.csv` with source, licence and group ID.
2. **Auto-label trusted sources:** RDD2022 annotations give `damaged` directly:
   - D40 (pothole) or D20 (alligator crack) present → `damaged=1`, `damage_level=severe`
   - only D00 / D10 (longitudinal / transverse cracks) → `damaged=1`, `damage_level=minor`
   - no damage boxes → `normal=1`
   - also raise to `severe` if damage boxes cover more than ~15% of the image area (make the threshold a config value)
3. **CLIP pre-labelling** for everything else: score each image against text prompts per category (for example "a flooded road", "a fallen tree blocking a road", "a road under construction with the surface dug up", "a washed out road", "a clean paved road"). Save scores to `clip_scores`, set the proposed labels, and set `label_status=clip`.
4. **Human review page** (a small Streamlit app in `src/civiclens/labelling/`):
   - shows one image at a time with the proposed labels
   - keyboard-friendly: accept / toggle each label / reject / next
   - for `waterlogged`, asks for `water_level`
   - writes straight back to `master.csv` with `label_status=reviewed`
   - filter by source, category and status; show progress counts per category
   - target speed: about 2 seconds per image
5. **Clean and deduplicate:** remove corrupt files, unreadable images and images smaller than 224 px on the short side. Compute `phash`. Treat near-duplicates (Hamming distance ≤ 6, configurable) as one group: keep one copy, or give them the same `group_id`.

Always print a summary table (count per category × source × status) after each step.

---

## 7. Splits (leakage prevention is mandatory)

- 70% train / 15% val / 15% test, **grouped by `group_id`**: all images from one original photo, video or sequence go to the same split.
- Stratify by category as far as grouping allows (for example `StratifiedGroupKFold` or an equivalent iterative approach).
- **Videos are split by video before any frames are extracted.** Frames from a test video must never appear in train.
- External test sets: `ext_video` (frames from held-out videos) and `ext_own` (team's phone photos). These are never used for training or threshold tuning.
- Fix the random seed in `config.yaml`. Once written, the `split` column is **frozen**. Do not regenerate it without being explicitly asked to.
- The test set is used **once**, at the end. All tuning uses val.

---

## 8. Model and training

- **Model:** `mobilenetv4_conv_small.e2400_r224_in1k` from timm (~3.8M parameters, ImageNet-1k pretrained, 224×224).
- **Head:** replace the classifier with 5 outputs + **sigmoid** (multi-label). Loss: `BCEWithLogitsLoss` with `pos_weight` for class imbalance (or a weighted sampler; pick one and document it).
- **Phase 1:** freeze the backbone and train only the head (a few epochs, higher learning rate).
- **Phase 2:** unfreeze the last stages and fine-tune with a lower learning rate (AdamW, cosine schedule, early stopping on val macro F1).
- **Thresholds:** tune one decision threshold per category on val to maximise F1. Save them in the model checkpoint alongside the weights.
- **Prediction rule:** if any issue label is above its threshold, ignore `normal`; if none is, predict `normal`.
- **Optimisation experiments** (one change at a time, logged): input size 224 vs 256 vs 320; augmentation strength; class weighting method. Thin cracks may need a larger input size.
- Save checkpoints as `models/civiclens_mnv4_<date>_<short_note>.pt` with: weights, label keys, thresholds, input size, normalisation, timm version, and the git commit.
- Log every run (config, val metrics) to `reports/runs.csv`.

### Augmentation (training only)
- Allowed: horizontal flip, small rotations (≤ 10°), random resized crop / zoom, blur, brightness/contrast, shadows, rain, noise, **JPEG compression** (to imitate WhatsApp images).
- **Do not use 90° rotations or vertical flips.** Road photos have a fixed orientation, and those transforms change how cracks and road edges look.
- Val/test: resize + centre crop + normalise only.

### Licensing note (record it in the README)
The timm weights are labelled Apache 2.0 but were trained on ImageNet, which is non-commercial research only. That is fine for the capstone. For future commercial or government use, the plan is DINOv2-Small (Apache 2.0) or distilling DINOv2 into MobileNetV4. Keep the backbone choice in **one place** (the model builder + config) so it can be swapped without touching anything else.

---

## 9. Inference

- `predict_image(path_or_array)` → per-category probabilities, final labels, thresholds used.
- `predict_video(path)`:
  - sample frames at 1–2 fps (configurable), max 30 s of video
  - classify each frame
  - report an issue only if it appears in **at least 3 frames** (configurable)
  - return per-category frame counts, the share of frames affected, and the 3 most confident frames for display
- Read GPS from EXIF when present; return `None` (not an error) when it is missing.
- **Quality gate (added 2 Dec 2026):** before the model runs, `inference/quality.py` checks resolution, sharpness, brightness and contrast against limits in `config.yaml` (`quality:`). A photo that fails is **not classified**; the app shows the plain-English reasons and asks the citizen to re-upload. For video, failing frames are skipped and the citizen is asked to re-upload when fewer than `min_good_frame_share` of frames pass. Limits were calibrated on the training images (0.3% of them flagged; 1.7% of WhatsApp-style copies).
- Inference must run on **CPU** in reasonable time (aim for under 1 second per photo).

---

## 10. Severity score (`severity.py`)

Severity is **rule-based and explainable**. It is not learned, because no dataset labels severity. All weights live in `config.yaml`.

Inputs: detected labels, `damage_level`/`water_level` where known, model confidence, share of video frames affected, and citizen context (road type, school/hospital nearby, duration).

Indicative weights (tune in config):
- `missing_road` and `obstruction`: highest base weight
- `damaged` severe and `waterlogged` full: high
- `waterlogged` partial/most and `damaged` minor: lower
- Add points for: main road/highway, school or hospital nearby, issue present for more than 1 week, high confidence, multiple issues together

Output: `{level: Low|Medium|High|Critical, score: float, reasons: [str]}`. The `reasons` list explains the level in plain English and is shown in the app.

At inference time the model does not output `damage_level`. Estimate it from the damaged-class confidence and the share of frames/area, and document that this is an approximation.

> **Built 3 Dec 2026:** severe = damaged probability ≥ 0.85 (videos: mean over damaged frames, and damage in ≥ 60% of frames as a guard; frame share alone never makes it severe, since a slow pan over a small crack is in most frames too). On val the probability separates severe from minor only weakly (AUC 0.65), so the reason text always says "estimated". A normal road returns level `None`.

---

## 11. Complaint generation (`complaint.py`)

- One function, `generate_complaint(report: dict, language="en") -> str`, wraps the LLM provider so the provider can be changed in one place. API keys come from environment variables or `st.secrets`, **never** from code or git.
- The prompt receives **only verified facts**: detected categories, severity and reasons, location, date, the citizen's description, and context. Instruct the LLM to:
  - never add issues the model did not detect
  - never invent measurements, dates or locations
  - write a short, formal complaint (subject line plus 3–5 sentences) asking for inspection and repair
- The citizen can edit the text before saving.
- Languages: English is required. Hindi or regional languages are an open decision, so keep `language` as a parameter.
- If the LLM call fails, fall back to a simple template-based complaint so the app still works.

---

## 12. The Streamlit app (`app/streamlit_app.py`)

Four screens, matching the tagline (a mockup is on slide 4 of the capstone deck):

1. **Report an issue (Snap):** photo or video upload, location (EXIF or manual), road type, school/hospital nearby, duration, optional description.
2. **Analysis result (Detect):** image or key frames, each detected category with confidence, severity badge with reasons.
3. **Complaint preview (Report):** editable LLM complaint, language selector, Save.
4. **My reports:** list of saved reports from SQLite (category, severity, location, date, status).

Keep it simple and demo-ready. Load the model once (`st.cache_resource`). The app must work fully offline except for the LLM call.

---

## 13. Evaluation (`07_evaluate.ipynb`)

Report separately for **test**, **ext_video** and **ext_own**:
- Per-category precision, recall, F1
- **Macro F1** (headline metric)
- **Recall for `damaged` and `missing_road`** (safety metrics: a missed hazard costs more than a false alarm)
- Accuracy (reported but not the headline)
- Confusion matrices (one-vs-rest per category) and PR curves
- Robustness slices where tags exist: blur, night/low light, rain/glare, WhatsApp-compressed, surface type, non-road images
- An error-analysis gallery: misclassified images per category, saved to `reports/`
- The quality gate is reported separately: how many test / ext images it would ask to re-upload. Model metrics are computed on **all** test images (the gate is never used to remove hard test images).

Expected range before the baseline: macro F1 around 0.75–0.85 on test, lower on own photos. Report what we actually measure; never adjust the test set to improve the numbers.

---

## 14. Timeline

| Dates | Work | Done when |
|---|---|---|
| 28 Nov – 2 Dec | Download, master sheet, auto-labels, CLIP pre-labelling, human review, dedupe | **Checkpoint 2 Dec:** counts per category; any below 400 → future scope |
| 3 – 4 Dec | Frozen splits, dataset class, augmentation, baseline training | Baseline val metrics logged |
| 5 – 7 Dec | Fine-tuning, threshold tuning, optimisation experiments, error analysis | Best model chosen on val |
| 8 – 9 Dec | Final test evaluation (once); image + video inference; severity | Metrics and charts in `reports/` |
| 10 – 12 Dec | Streamlit app, complaint generation, SQLite | End-to-end demo works |
| 13 – 14 Dec | Report, deck, demo video, README | All deliverables ready |
| 15 Dec | Submission | — |

---

## 15. Working conventions

- **Colab first:** every notebook must run top to bottom in a fresh Colab session. Mount Google Drive for `data/` and `models/`; keep paths in `config.yaml`, never hard-coded.
- **Reproducibility:** set seeds (Python, NumPy, PyTorch) from config. Log library versions with each run.
- **Git:** commit code, configs, notebooks (with outputs cleared) and small reports. Never commit `data/`, `models/`, API keys or `.env`. Provide a `.gitignore` for these.
- **Ask before acting** on anything that deletes data, overwrites `master.csv` labels, regenerates the frozen splits, or touches the test set.
- **Explain as you go:** the project owner is learning. For each new step, give a short plain-English explanation of what the code does and why, and what they need to do (for example "review 300 images in the labelling page").
- **Keep it simple:** one model, clear code, small functions with docstrings and type hints. Prefer working and finished over clever.
- When a decision in this file looks wrong or blocked, say so and propose an alternative. Don't silently deviate.

---

## 16. Open decisions

Decided:
- [x] Scope at the 2 Dec checkpoint: `damaged` + `normal` only (see §1). RDD2022 `normal` labels were 13% wrong in a 1,500-image review, so only **reviewed** `normal` images are used for training; RDD `damaged` labels (from boxes) stay trusted as `auto`.
- [x] Final model (3 Dec, chosen on val): input 320, all 5 stages fine-tuned (val macro F1 0.818 at the best-F1 threshold). The `damaged` threshold is set to **0.30** for recall ≈ 0.90 (val precision 0.72, macro F1 0.772). Checkpoint `civiclens_mnv4_20261203_0025_input320_unfreeze_all_t030.pt`, named in `config.yaml` (`inference.checkpoint`); the decision is in `reports/final_model.json`. Report both operating points.
- [x] More training data (5 Dec): two CC BY 4.0 phone-photo sources added (see §5), cap raised to 3,000 training images per category, new rows split 70/15/15 among themselves after review (`splits.assign_splits_to_new`); the original split stays frozen and the test set is still unused.
- [x] LLM provider (5 Dec, replaces Haiku from 4 Dec): **free models on OpenRouter** (`google/gemma-4-31b-it:free`, backup `google/gemma-4-26b-a4b-it:free`) via `complaint.provider: openrouter`, key `OPENROUTER_API_KEY`. Ollama (local) and Claude Haiku 5.5 stay as config options; without a key, or on any failure, the formal template is used, so the app works offline.

Still open:

- [ ] TA confirmation on the timeline format (template Weeks 6–8 vs the 17-day plan)
- [ ] TA confirmation on MobileNetV4 for the capstone
- [ ] Complaint languages: English only, or Hindi and regional languages too
- [ ] RDD2022 licence: confirm and record

---

## 17. Where we left off (5 Dec 2026, evening; moving to a new laptop)

Code is on GitHub; `master.csv`, `reviews.csv`, `model_prelabels.csv`, checkpoints, `runs.csv`, raw zips, `reports.db` and uploads are on Google Drive (`My Drive/civiclens`). New laptop setup: README → *Moving to another Mac*.

- **New rows split (done):** `scripts/split_new_rows.py --write` gave the 5 Dec rows their own frozen 70/15/15 split (old splits unchanged; backup `master.csv.before_new_splits_20261205_161142`). 451 rows left unsplit by the 3,000 cap.
- **Reviews so far:** the owner reviewed 788 RDD India *normal* dashcam photos (accepted). **No Zenodo / Mendeley phone photo has a human review yet.**
- **Round 1 (helper model, not the final model):** trained with folder labels for the phone photos: `bash scripts/train_local.sh --note round1_phone_folderlabels --set model.input_size=320 --set train.phase2.unfreeze_blocks=5 --set "labels.review_required_sources=[]" --set "labels.trusted_statuses.normal=[auto,reviewed]"`. Done: `civiclens_mnv4_20261205_1637_round1_phone_folderlabels.pt` (val macro F1 0.918 at threshold 0.5, mixed val). Compare (val only; `reports/compare_*.csv`): 3 Dec dashcam val AUC 0.884 vs old 0.878, so no loss there, but at 0.5 its recall is 0.77 (the final threshold must be re-chosen on dashcam val for recall ≈ 0.90). Zenodo val accuracy 0.99 (old 0.48), Mendeley 1.00 (old 0.87), new RDD normals 0.86 (old 0.61). Zenodo AUC 1.000 is suspiciously perfect: the model may be using dataset style (e.g. Zenodo normals are texture close-ups) rather than damage; the owner's val check and the final test will tell.
- **Next steps:**
  1. ~~compare_models.py~~ and ~~prelabel_model.py --checkpoint <round-1>~~: done 5 Dec; `model_prelabels.csv` now holds the round-1 guesses (the 3 Dec model's guesses are kept as `model_prelabels.civiclens_mnv4_20261203_0025_input320_unfreeze_all_t030.csv`).
  3. Owner checks ~500 **val** phone photos in the review page: Split = val, *Labels shown = model's guess*, tick only where the model is wrong. Measure the model's error rate from those reviews.
  4. Owner reviews the rest; then train the final model on reviewed labels only (default config: `review_required_sources: [zenodo_normal_pothole]`), choose the threshold on val for damaged recall ≈ 0.90, compare with the 3 Dec model, and update `inference.checkpoint`, `reports/final_model.json` and this file.
  5. Later: notebook 07 (test, once; ask first), own photos (`ext_own`), report, deck, demo video.
