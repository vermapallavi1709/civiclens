// Runs the trained CivicLens model on the phone.
// Every step copies the Python code (data/dataset.py, inference/quality.py, model/thresholds.py), so
// the phone gives the same answer as the laptop app. scripts/test_mobile.py checks this.
"use strict";

const Vision = (() => {
  const MAX_PIXELS = 16e6; // very large photos are shrunk first so the phone does not run out of memory
  const ANALYSIS_SHORT_SIDE = 512;
  let cfg = null;
  let session = null;

  async function load() {
    const get = async (url) => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`Could not read ${url}`);
      return r;
    };
    cfg = await (await get("model/config.json")).json();
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
    const bytes = await (await get("model/civiclens.onnx")).arrayBuffer();
    session = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"] });
    return cfg;
  }

  // File -> { width, height, data (RGBA) }, turned upright, colours left as stored (like Pillow).
  async function decode(file) {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" });
    const s = Math.min(1, Math.sqrt(MAX_PIXELS / (bmp.width * bmp.height)));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bmp.width * s);
    canvas.height = Math.round(bmp.height * s);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    bmp.close();
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
    canvas.width = canvas.height = 0; // frees the memory straight away
    return img;
  }

  // Position of each output pixel in the source, for bilinear resizing (same rule as OpenCV).
  function linearMap(src, dst, start, count) {
    const lo = new Int32Array(count), hi = new Int32Array(count), w = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const pos = (start + i + 0.5) * (src / dst) - 0.5;
      const f = Math.floor(pos);
      lo[i] = Math.min(Math.max(f, 0), src - 1);
      hi[i] = Math.min(Math.max(f + 1, 0), src - 1);
      w[i] = pos - f;
    }
    return { lo, hi, w };
  }

  // Bilinear resize to dw x dh, returning only the window (x0, y0, w, h), as RGB.
  function resizeLinear(img, dw, dh, x0, y0, w, h) {
    const X = linearMap(img.width, dw, x0, w), Y = linearMap(img.height, dh, y0, h);
    const out = new Uint8ClampedArray(w * h * 3), d = img.data, stride = img.width * 4;
    for (let y = 0, o = 0; y < h; y++) {
      const r0 = Y.lo[y] * stride, r1 = Y.hi[y] * stride, fy = Y.w[y];
      for (let x = 0; x < w; x++) {
        const a = X.lo[x] * 4, b = X.hi[x] * 4, fx = X.w[x];
        for (let c = 0; c < 3; c++) {
          const top = d[r0 + a + c] * (1 - fx) + d[r0 + b + c] * fx;
          const bottom = d[r1 + a + c] * (1 - fx) + d[r1 + b + c] * fx;
          out[o++] = top * (1 - fy) + bottom * fy;
        }
      }
    }
    return out;
  }

  // Shrink by averaging all source pixels under each output pixel (OpenCV INTER_AREA), as RGB.
  function resizeArea(img, dw, dh) {
    const sx = img.width / dw, sy = img.height / dh, d = img.data;
    const acc = new Float32Array(dw * dh * 3);
    const row = new Float32Array(dw * 3);
    const spans = [];
    for (let x = 0; x < dw; x++) {
      const a = x * sx, b = Math.min((x + 1) * sx, img.width), list = [];
      for (let i = Math.floor(a); i < Math.ceil(b - 1e-9); i++) {
        list.push(i * 4, (Math.min(i + 1, b) - Math.max(i, a)) / (b - a));
      }
      spans.push(list);
    }
    for (let y = 0; y < dh; y++) {
      const a = y * sy, b = Math.min((y + 1) * sy, img.height);
      for (let j = Math.floor(a); j < Math.ceil(b - 1e-9); j++) {
        const wy = (Math.min(j + 1, b) - Math.max(j, a)) / (b - a), base = j * img.width * 4;
        row.fill(0);
        for (let x = 0; x < dw; x++) {
          const list = spans[x];
          for (let k = 0; k < list.length; k += 2) {
            const p = base + list[k], wx = list[k + 1];
            row[x * 3] += d[p] * wx;
            row[x * 3 + 1] += d[p + 1] * wx;
            row[x * 3 + 2] += d[p + 2] * wx;
          }
        }
        for (let i = 0, o = y * dw * 3; i < row.length; i++, o++) acc[o] += row[i] * wy;
      }
    }
    return Uint8ClampedArray.from(acc);
  }

  const MESSAGES = {
    too_small: (m) => `The image resolution is too low (${m.short_side} px). Please upload a larger photo.`,
    blurry: () => "The image is blurry. Please hold the phone steady and take the photo again.",
    too_dark: () => "The image is too dark. Please retake it in better light.",
    too_bright: () => "The image is overexposed (too bright). Please retake it without direct glare.",
    washed_out: () => "The image has very little contrast (fog, glare or a covered lens). Please retake it.",
  };

  // The quality gate: is the photo good enough to judge?
  function checkQuality(img) {
    const short = Math.min(img.width, img.height), scale = ANALYSIS_SHORT_SIDE / short;
    const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
    const rgb = scale < 1 ? resizeArea(img, w, h) : resizeLinear(img, w, h, 0, 0, w, h);
    const n = w * h, gray = new Uint8Array(n);
    let sum = 0, sq = 0;
    for (let i = 0; i < n; i++) {
      const g = (rgb[i * 3] * 4899 + rgb[i * 3 + 1] * 9617 + rgb[i * 3 + 2] * 1868 + 8192) >> 14;
      gray[i] = g;
      sum += g;
      sq += g * g;
    }
    let ls = 0, lsq = 0;
    for (let y = 0; y < h; y++) {
      const up = (y === 0 ? 1 : y - 1) * w, down = (y === h - 1 ? h - 2 : y + 1) * w, cur = y * w;
      for (let x = 0; x < w; x++) {
        const l = gray[cur + (x === 0 ? 1 : x - 1)] + gray[cur + (x === w - 1 ? w - 2 : x + 1)]
          + gray[up + x] + gray[down + x] - 4 * gray[cur + x];
        ls += l;
        lsq += l * l;
      }
    }
    const brightness = sum / n;
    const m = { short_side: short, sharpness: lsq / n - (ls / n) ** 2, brightness,
      contrast: Math.sqrt(Math.max(0, sq / n - brightness ** 2)) };
    const q = cfg.quality, problems = [];
    if (m.short_side < q.min_short_side) problems.push("too_small");
    if (m.sharpness < q.min_sharpness) problems.push("blurry");
    if (m.brightness < q.min_brightness) problems.push("too_dark");
    if (m.brightness > q.max_brightness) problems.push("too_bright");
    if (m.contrast < q.min_contrast) problems.push("washed_out");
    return { ok: problems.length === 0, problems, messages: problems.map((p) => MESSAGES[p](m)), metrics: m };
  }

  // Model probabilities: shrink to the input size, centre crop, normalise, run, sigmoid.
  async function probabilities(img) {
    const n = cfg.input_size, scale = n / Math.min(img.width, img.height);
    const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
    const rgb = resizeLinear(img, w, h, Math.floor((w - n) / 2), Math.floor((h - n) / 2), n, n);
    const x = new Float32Array(3 * n * n);
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < n * n; i++) x[c * n * n + i] = (rgb[i * 3 + c] / 255 - cfg.mean[c]) / cfg.std[c];
    }
    const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, n, n]) });
    const probs = {};
    cfg.label_keys.forEach((k, i) => {
      probs[k] = Math.round(1e4 / (1 + Math.exp(-out.logits.data[i]))) / 1e4;
    });
    return probs;
  }

  // "normal" is reported only when no issue reaches its threshold.
  function decide(probs) {
    const issues = cfg.label_keys.filter((k) => k !== cfg.normal_key && probs[k] >= cfg.thresholds[k]);
    return issues.length ? issues : [cfg.normal_key];
  }

  async function analyse(img, useGate = true) {
    const quality = checkQuality(img);
    if (useGate && !quality.ok) return { status: "reupload", quality };
    const probs = await probabilities(img), labels = decide(probs);
    return { status: "ok", quality, probabilities: probs, labels,
      confidence: Object.fromEntries(labels.map((k) => [k, probs[k]])) };
  }

  return { load, decode, analyse, get config() { return cfg; } };
})();
