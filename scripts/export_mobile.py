"""Export the final model and its settings for the phone app (mobile/).

    .venv/bin/pip install onnx onnxscript     # once; only this script needs them
    .venv/bin/python scripts/export_mobile.py

Writes ``mobile/www/model/civiclens.onnx`` (the trained weights in a format phones can run) and
``mobile/www/model/config.json`` (thresholds, preprocessing, quality limits and severity points,
copied from the checkpoint and ``config.yaml`` so the phone app never has its own numbers).
Run it again, then ``scripts/test_mobile.py``, whenever the model or those settings change.
"""

from __future__ import annotations

import json

import torch

from civiclens.config import REPO_ROOT, load_config
from civiclens.inference import load_predictor

OUT = REPO_ROOT / "mobile" / "www" / "model"


def main() -> None:
    cfg = load_config()
    predictor = load_predictor(cfg)
    n = predictor.input_size
    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT / "civiclens.onnx"
    torch.onnx.export(predictor.model, (torch.zeros(1, 3, n, n),), str(onnx_path),
                      input_names=["image"], output_names=["logits"], dynamo=True, external_data=False)
    ckpt = torch.load(cfg["resolved"]["models_root"] / cfg["inference"]["checkpoint"],
                      map_location="cpu", weights_only=False)
    settings = {
        "checkpoint": predictor.info["checkpoint"],
        "label_keys": predictor.label_keys,
        "normal_key": predictor.normal_key,
        "thresholds": predictor.thresholds,
        "input_size": n,
        "mean": [float(v) for v in ckpt["mean"]],
        "std": [float(v) for v in ckpt["std"]],
        "quality": cfg["quality"],
        "severity": cfg["severity"],
    }
    (OUT / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) and config.json in {OUT}")


if __name__ == "__main__":
    main()
