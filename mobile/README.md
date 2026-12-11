# CivicLens for Android

Take or choose a photo → the trained CivicLens model checks it **on the phone** → severity with
reasons → complaint in English or Hindi → save it or share it (WhatsApp, email). Works offline.

The screens are plain HTML, CSS and JavaScript in `www/`. [Capacitor](https://capacitorjs.com) wraps
them as an Android app and [ONNX Runtime Web](https://onnxruntime.ai) runs the model.

| File | Does |
|---|---|
| `www/js/vision.js` | Photo → quality gate → model → label (copies `inference/` in Python) |
| `www/js/rules.js` | Severity points and complaint text (copies `severity.py`, `complaint.py`) |
| `www/js/store.js` | Saved reports, on this phone only |
| `www/js/app.js` | Screens and buttons |
| `www/model/` | Exported model and settings. Do not edit by hand |
| `prepare_android.py` | Permissions, icon and version for the Android project |

## Get the app

GitHub builds it on every push that changes `mobile/`: **Actions → Android app → latest run →
Artifacts → civiclens-apk**. Unzip it, open `civiclens.apk` on the phone and allow installing from
that source. It is a test build, not a Play Store release. Needs Android 8 or newer.

## After changing the model, thresholds or severity points

```bash
.venv/bin/pip install onnx onnxscript                  # once
.venv/bin/python scripts/export_mobile.py              # writes www/model/
bash scripts/mac_run.sh scripts/test_mobile.py         # phone code must match Python
```

## Try it on the computer

The model runner is not kept in git. Download it once, then start a local page:

```bash
cd mobile && mkdir -p www/vendor
curl -sL https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz \
  | tar xz -C www/vendor --strip-components 2 package/dist/ort.wasm.min.js \
    package/dist/ort-wasm-simd-threaded.mjs package/dist/ort-wasm-simd-threaded.wasm
python3 -m http.server 8600 --bind 127.0.0.1 --directory www   # open http://localhost:8600
```

## Differences from the laptop app

- Photos only, no video.
- Complaints use the built-in template. An AI key inside an app could be copied by anyone who has it.
- Location comes from the phone when the user taps the button, not from the photo file.
- Photos above 16 megapixels are shrunk first to save memory.
