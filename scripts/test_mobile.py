"""Check that the phone app gives the same answers as the Python code.

    bash scripts/mac_run.sh scripts/test_mobile.py           # 150 val photos
    bash scripts/mac_run.sh scripts/test_mobile.py --n 600

Opens mobile/tests/parity.html in headless Chrome, which runs the phone code on the same **val**
photos (never test), and compares: damaged probability, detected label, quality gate, severity and
the English and Hindi complaint. Needs Google Chrome and mobile/www/vendor (see mobile/README.md).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from civiclens.complaint import template_complaint
from civiclens.config import REPO_ROOT, load_config
from civiclens.evaluation import load_split
from civiclens.inference import load_image, load_predictor, predict_image
from civiclens.inference.quality import check_quality
from civiclens.severity import score_severity

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def make_cases(n: int, cfg: dict) -> list[dict]:
    """n val photos, each with a different mix of road type, duration and location."""
    df = load_split("val", cfg).sample(n, random_state=cfg["seed"])
    roads, durations = ["highway", "main_road", "lane"], ["under_week", "one_to_four_weeks", "over_month"]
    return [{"file": f, "road_type": roads[i % 3], "duration": durations[i // 3 % 3],
             "near_school_or_hospital": i % 2 == 0, "date": "2026-12-10",
             "location": {"address": "MG Road, Bengaluru" if i % 4 else None, "lat": 12.97556, "lon": 77.60682}}
            for i, f in enumerate(df["filepath"])]


def run_phone_code(cases: list[dict], images_root: Path) -> list[dict]:
    """Serve the app and the photos on this computer, run the page in Chrome, collect its answers."""
    answer: dict = {}
    done = threading.Event()

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            if path.startswith("/photos/"):
                return str(images_root / path.removeprefix("/photos/"))
            return super().translate_path(path)

        def do_GET(self) -> None:
            if self.path != "/cases.json":
                return super().do_GET()
            body = json.dumps(cases).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            answer.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(REPO_ROOT / "mobile")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([CHROME, "--headless=new", f"--user-data-dir={profile}", "--no-first-run",
                                   f"http://127.0.0.1:{server.server_port}/tests/parity.html"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finished = done.wait(60 + 2 * len(cases))
        chrome.terminate()
        chrome.wait()
    server.shutdown()
    if not finished or "error" in answer:
        sys.exit(f"The phone code did not finish: {answer.get('error', 'timed out')}")
    print(f"Phone code: {answer['ms']:.0f} ms per photo in Chrome on this computer")
    return answer["results"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    cfg = load_config()
    root = Path(cfg["resolved"]["review_images_root"])
    cases = make_cases(ap.parse_args().n, cfg)
    phone = run_phone_code(cases, root)
    # The local copy, as used by export_mobile.py: Google Drive can stall while reading a checkpoint.
    cfg["resolved"]["models_root"] = REPO_ROOT / "models"
    predictor = load_predictor(cfg)

    gaps, wrong = [], {"label": [], "quality gate": [], "severity": [], "complaint": []}
    for case, got in zip(cases, phone, strict=True):
        want = predict_image(root / case["file"], cfg, predictor, quality_gate=False)
        gaps.append(abs(want["probabilities"]["damaged"] - got["probabilities"]["damaged"]))
        if want["labels"] != got["labels"]:
            wrong["label"].append((case["file"], want["probabilities"], got["probabilities"]))
        quality = check_quality(load_image(root / case["file"])[0], cfg)
        if quality["problems"] != got["problems"]:
            wrong["quality gate"].append((case["file"], quality["metrics"], got["metrics"]))
        # The rules are compared on the phone's own probability, so a 0.001 model gap cannot hide a rule bug.
        report = {**case, "labels": got["labels"], "confidence": got["confidence"]}
        severity = score_severity(report, cfg)
        if severity != got["severity"]:
            wrong["severity"].append((case["file"], severity, got["severity"]))
        texts = {lang: template_complaint({**report, "severity": severity}, lang) for lang in ("en", "hi")}
        if texts != got["complaint"]:
            wrong["complaint"].append((case["file"], texts, got["complaint"]))

    gaps.sort()
    print(f"{len(cases)} val photos. Damaged probability gap: median {gaps[len(gaps) // 2]:.4f}, "
          f"95% below {gaps[int(len(gaps) * 0.95)]:.4f}, largest {gaps[-1]:.4f}")
    for name, items in wrong.items():
        print(f"  {name}: {len(cases) - len(items)} of {len(cases)} the same")
        for item in items[:3]:
            print("     ", item)
    # A photo sitting exactly on a limit may flip, because browsers decode JPEGs slightly differently.
    allowed = len(cases) * 0.01
    if wrong["severity"] or wrong["complaint"] or len(wrong["label"]) > allowed or len(wrong["quality gate"]) > allowed:
        sys.exit("FAILED: the phone app does not match the Python code")
    print("PASSED")


if __name__ == "__main__":
    main()
