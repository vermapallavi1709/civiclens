# CivicLens AI

> **Snap. Detect. Report. Governance at your fingertips.**

A citizen uploads a photo or short video of a road problem. A vision model **we train ourselves**
(MobileNetV4, multi-label) identifies the issue, a rule-based score rates its severity, and an LLM
drafts a formal complaint.

AI MasterClass (Cohort 1.0) capstone, 28 Nov – 15 Dec 2026. See `CLAUDE.md` for the full project guide.

## Categories

**Current version:** `damaged` · `normal`

`waterlogged` · `obstruction` · `missing_road` moved to future scope at the 2 Dec checkpoint (fewer than
400 reviewed images each). The label keys stay in `master.csv`; `labels.active_issue_keys` in
`configs/config.yaml` sets what the model is trained on.

## Setup

### Local (Mac)

```bash
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Moving to another Mac

Code lives on GitHub; data, checkpoints and reports live on Google Drive (`My Drive/civiclens`).

1. Install [Google Drive for desktop](https://www.google.com/drive/download/) and sign in with the
   account that has the `civiclens` folder. Wait until `My Drive/civiclens` appears in Finder.
2. Install Python 3.15 (python.org) and Git, then:
   ```bash
   cd ~/Desktop && git clone <this repo's GitHub URL> "Capstone Project"
   ```
3. Set up (virtual env, images, model, secrets file):
   ```bash
   cd ~/Desktop/"Capstone Project" && bash scripts/setup_new_laptop.sh
   ```
4. Open `.streamlit/secrets.toml` and paste your OpenRouter key.
5. Set the git identity for commits: your name, and your GitHub **noreply** email.

### Google Colab

Each notebook's first cell mounts Google Drive, clones this repo, and installs
`requirements-colab.txt` (Colab already provides PyTorch). Data and models live on Drive under
`MyDrive/civiclens/`.

## Notebooks (run in order)

| # | Notebook | Does |
|---|---|---|
| 01 | `01_download.ipynb` | Downloads raw datasets into `data/raw/` |
| 02 | `02_build_master.ipynb` | Registers images in `data/master.csv`, auto-labels RDD2022 |
| 03 | `03_prelabel_clip.ipynb` | Not needed for the current scope (RDD2022 only; labels from annotations + human review) |
| 04 | `04_clean_dedupe.ipynb` | Rejects corrupt / small images, adds size + phash, groups near-duplicates (`group_id`) |
| 05 | `05_split.ipynb` | Chooses training images (cap 1,500, India first) and writes the frozen 70/15/15 grouped split |
| 06 | `06_train.ipynb` | Trains MobileNetV4 (frozen head, then fine-tune), tunes thresholds on val, saves checkpoint + `runs.csv` |
| 07 | `07_evaluate.ipynb` | Final evaluation: rehearse on val, then test **once** (locked), and your own photos (`ext_own`) |

### Training on the Mac, and the final model

The same training code also runs on the Mac's GPU (one change per experiment, all logged to
`reports/runs.csv` next to the Colab runs):

```bash
bash scripts/train_local.sh --note input320 --set model.input_size=320
```

Experiments on val (3 Dec 2026): baseline 0.739 macro F1 → input 320: 0.794 → all stages
fine-tuned: 0.806 → **both: 0.818**. Stronger augmentation did not help.

The final model's `damaged` threshold was then lowered from the best-F1 value (0.49) to **0.30**
so that about 90% of damaged roads are caught (val: recall 0.90, precision 0.72), because a missed
hazard costs more than a false alarm. `scripts/finalise_model.py` made the final checkpoint
(named in `config.yaml` → `inference.checkpoint`) and `reports/final_model.json`, using val only.

**Retrained on 5 Dec with phone photos** (the 3 Dec model had only seen dashcam views and called
86% of normal-road close-ups damaged). Added: 2,141 Zenodo pothole + 2,252 normal close-ups and
621 Mendeley water-filled potholes (folder / box labels; a spot check of 569 Zenodo normal photos
found no wrong label), plus 763 newly reviewed RDD India normal photos. New rows got their own
frozen 70/15/15 split. Results on val (`scripts/compare_models.py`; test still unused):

| Val group | 3 Dec model | 5 Dec model |
|---|---|---|
| Zenodo phone close-ups (653) | 48% correct | 99.7% |
| Mendeley water-filled potholes (93) | 87% | 100% |
| Original 3 Dec dashcam val (428), damaged recall / precision | 0.90 / 0.72 | 0.90 / 0.72 |

The `damaged` threshold is **0.15**, again chosen for recall ≈ 0.90 on the reviewed dashcam val
(phone photos are right at any threshold). Checkpoint
`civiclens_mnv4_20261205_1637_round1_phone_folderlabels_t015.pt`; the 3 Dec decision is kept in
`reports/final_model.20261203.json`.

### Evaluating the model

```bash
bash scripts/mac_run.sh scripts/evaluate.py val           # rehearsal, repeat as often as needed
bash scripts/mac_run.sh scripts/evaluate.py test --final  # the real one: works once, then locks
bash scripts/mac_run.sh scripts/evaluate.py ext_own       # your own phone photos, once labelled
```

Saves metrics with 95% ranges, per-source / dark / soft / WhatsApp slices, a confusion matrix, a
precision–recall curve and galleries of mistakes in Drive `reports/evaluation/<split>/`.

## The app

```bash
bash scripts/app.sh        # opens http://localhost:8502
```

Four screens: **Report an issue** (photo or video, location from the photo or typed, road type,
school/hospital nearby, how long, description) → **Analysis result** (what the model found,
confidence, severity and reasons; poor photos are sent back) → **Complaint** (editable, English or
Hindi) → **My reports** (saved in `data/reports.db`, status can be updated, CSV download).

Needs the model file named in `config.yaml` → `inference.checkpoint` in `models/`. Complaints are
written by a **free** model on OpenRouter (Google Gemma 4 31B, with Gemma 4 26B as backup) when
`OPENROUTER_API_KEY` is set (copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`);
otherwise the built-in template is used and the app works offline.

## Using the model (photo, video, severity)

```python
from civiclens.inference import predict_image, predict_video
from civiclens.severity import score_severity

r = predict_image("photo.jpg")      # quality gate → model → thresholds; also EXIF GPS
if r["status"] == "reupload":
    print(r["quality"]["messages"])  # plain-English reasons, ask for a new photo
else:
    sev = score_severity({**r, "road_type": "main_road", "near_school_or_hospital": True,
                          "duration": "over_month"})
    print(r["labels"], r["confidence"], sev["level"], sev["reasons"])

v = predict_video("clip.mp4")       # 2 frames/s, first 30 s, issue needs >= 3 frames
```

The model file named in `config.yaml` → `inference.checkpoint` must be in `models/` (copy it
from Google Drive `models/`). It runs on CPU in about 50 ms per photo.

### Complaint text and saved reports

```python
from civiclens.complaint import generate_complaint_with_source
from civiclens import storage

text, source = generate_complaint_with_source({**r, "severity": sev, "location": {"address": "MG Road"}}, "en")
db = storage.default_db_path()                 # data/reports.db
report_id = storage.save_report(db, {"media_type": "photo", "labels": r["labels"], "complaint": text, ...})
storage.list_reports(db)                       # newest first, for "My reports"
```

- `complaint.provider: openrouter` (current setting): a free `:free` model on OpenRouter writes it
  from the verified facts only. Key: `OPENROUTER_API_KEY`. Free models have a daily request limit
  and the provider may log prompts (only the verified facts are sent).
- `complaint.provider: ollama`: a free model running on this computer
  ([Ollama](https://ollama.com), `ollama pull gemma3:4b`). No key, no internet.
- `complaint.provider: anthropic`: Claude Haiku 5.5 (about $0.0005 per complaint). Key: `ANTHROPIC_API_KEY`.
- `complaint.provider: template`: a fixed formal English or Hindi template, offline.

Keys go in the environment or `.streamlit/secrets.toml` (git-ignored), never in code. If the call
fails for any reason, the template is used.

## Label review page

Runs on the Mac and reads the data from Google Drive through **Google Drive for desktop**:

```bash
bash scripts/review.sh   # labels on Drive, images from the local copy in ./data
```

- **Grid mode:** tick only the wrong images, then confirm the page (button, or click empty space + Enter).
- **Single mode:** `1`–`5` toggle damaged / waterlogged / obstruction / missing_road / normal,
  `Q`/`W` damage level minor/severe, `7`/`8`/`9` water level partial/most/full,
  `Enter` accept, `X` reject, `S` skip.
- Decisions go to `data/reviews.csv` immediately and into `master.csv` every 50 decisions or with
  the Save button. Don't run notebooks that write `master.csv` while the page is open.

## Data sources and licences

| Source | Used for | Licence |
|---|---|---|
| RDD2022 (figshare, doi:10.6084/m9.figshare.21431547) | `damaged`, `normal` | CC BY 4.0 (figshare record; the GitHub README's generic section says CC BY-SA 4.0) |
| Normal-Pothole-dataset, N. Tanwar, VIT-AP University (Zenodo, doi:10.5281/zenodo.13334878) | `damaged`, `normal` (close-up phone photos; folder labels checked by a person) | CC BY 4.0 |
| Water-filled and dry potholes, Dib, Sirlantzis & Howells 2023 (Mendeley Data, doi:10.17632/tp95cdvgm8.1) | `damaged` (UK phone photos, pothole boxes) | CC BY 4.0 |

Images with stock-photo watermarks are rejected in review, whatever the dataset's licence.

## Licensing note (model weights)

The timm MobileNetV4 weights are labelled Apache 2.0 but were pretrained on ImageNet, which is
licensed for non-commercial research only. That is fine for this capstone. For future commercial or
government use, the plan is to switch to DINOv2-Small (Apache 2.0) or distil DINOv2 into
MobileNetV4. The backbone is chosen in one place (model builder + config) so it can be swapped.
