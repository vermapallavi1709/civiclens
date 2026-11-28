"""RDD2022 (Road Damage Dataset 2022): download, read annotations, auto-label, register.

RDD2022 ships Pascal VOC XML boxes for its *train* images. We use the boxes only to derive
image-level labels (CLAUDE.md §6, step 2):

- D40 (pothole) or D20 (alligator crack) present   -> damaged=1, damage_level=severe
- only D00 / D10 (longitudinal / transverse crack) -> damaged=1, damage_level=minor
- damage boxes cover > ``severe_area_fraction``    -> raised to severe
- no damage boxes                                  -> normal=1

Its *test* images have no annotations, so they are not registered.
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from tqdm.auto import tqdm

SOURCE_PREFIX = "rdd2022"


def source_name(country: str) -> str:
    """Source key used in master.csv and as the raw folder name, e.g. ``rdd2022_india``."""
    return f"{SOURCE_PREFIX}_{country.lower()}"


def download(country: str, cfg: dict[str, Any]) -> Path:
    """Download and extract ``RDD2022_<country>.zip`` into ``data/raw/rdd2022_<country>/``.

    Skips work already done, so it is safe to re-run. Returns the extraction folder.
    """
    src_cfg = cfg["sources"]["rdd2022"]
    raw = cfg["resolved"]["raw_dir"] / source_name(country)
    raw.mkdir(parents=True, exist_ok=True)
    zip_path = raw / f"RDD2022_{country}.zip"
    out_dir = raw / "extracted"

    if not zip_path.exists():
        url = f"{src_cfg['base_url']}/RDD2022_{country}.zip"
        _stream_download(url, zip_path)
    if not out_dir.exists():
        _safe_extract(zip_path, out_dir)
    return out_dir


def parse_annotation(xml_path: Path) -> list[tuple[str, float]]:
    """Return ``(class_code, box_area_px)`` for every box in one Pascal VOC XML file."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1, y1 = float(bb.findtext("xmin", 0)), float(bb.findtext("ymin", 0))
        x2, y2 = float(bb.findtext("xmax", 0)), float(bb.findtext("ymax", 0))
        boxes.append((name, max(0.0, x2 - x1) * max(0.0, y2 - y1)))
    return boxes


def labels_from_boxes(
    boxes: list[tuple[str, float]], width: int, height: int, src_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Turn a list of boxes into image-level labels and ``damage_level``.

    The covered-area share is the sum of damage-box areas divided by the image area (overlaps
    are not subtracted, so it is an upper estimate; capped at 1.0).
    """
    severe_cls, minor_cls = set(src_cfg["severe_classes"]), set(src_cfg["minor_classes"])
    damage_boxes = [(c, a) for c, a in boxes if c in severe_cls | minor_cls]
    out = {"damaged": 0, "normal": 0, "damage_level": ""}
    if not damage_boxes:
        out["normal"] = 1
        return out
    out["damaged"] = 1
    area_share = min(1.0, sum(a for _, a in damage_boxes) / max(1, width * height))
    has_severe = any(c in severe_cls for c, _ in damage_boxes)
    out["damage_level"] = (
        "severe" if has_severe or area_share > src_cfg["severe_area_fraction"] else "minor"
    )
    return out


def register(country: str, extracted_dir: Path, cfg: dict[str, Any]) -> tuple[list[dict], Counter]:
    """Copy annotated train images into ``data/images/`` and build master-sheet rows.

    Returns ``(rows, class_counts)``. ``class_counts`` covers every class code seen in the XML,
    including non-damage codes, so we can check nothing unexpected is being ignored.
    """
    src_cfg = cfg["sources"]["rdd2022"]
    images_dir: Path = cfg["resolved"]["images_dir"]
    images_dir.mkdir(parents=True, exist_ok=True)
    data_root: Path = cfg["resolved"]["data_root"]

    images_by_stem = {p.stem: p for p in extracted_dir.rglob("*.jpg")}
    xmls = sorted(extracted_dir.rglob("*.xml"))
    rows, class_counts, skipped = [], Counter(), 0

    for xml_path in tqdm(xmls, desc=f"RDD2022 {country}"):
        img_path = images_by_stem.get(xml_path.stem)
        if img_path is None:
            skipped += 1
            continue
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception:  # corrupt image: leave it out, cleaning step reports totals
            skipped += 1
            continue
        boxes = parse_annotation(xml_path)
        class_counts.update(c for c, _ in boxes)
        labels = labels_from_boxes(boxes, width, height, src_cfg)

        image_id = f"rdd_{xml_path.stem.lower()}"
        dest = images_dir / f"{image_id}{img_path.suffix.lower()}"
        if not dest.exists():
            shutil.copy2(img_path, dest)
        other = sorted({c for c, _ in boxes} - set(src_cfg["severe_classes"]) - set(src_cfg["minor_classes"]))
        rows.append(
            {
                "image_id": image_id,
                "filepath": dest.relative_to(data_root).as_posix(),
                "source": source_name(country),
                "source_url": src_cfg["source_url"],
                "licence": src_cfg["licence"],
                # RDD2022 gives no sequence info; near-duplicates are merged into groups in notebook 04.
                "group_id": image_id,
                **labels,
                "label_status": "auto",
                "width": width,
                "height": height,
                "notes": f"other_classes={','.join(other)}" if other else "",
            }
        )
    if skipped:
        print(f"[{country}] skipped {skipped} annotations with a missing or unreadable image")
    return rows, class_counts


def _stream_download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def _safe_extract(zip_path: Path, out_dir: Path) -> None:
    """Extract a zip, refusing any entry that would land outside ``out_dir``."""
    tmp = out_dir.with_name(out_dir.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    base = tmp.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (tmp / member).resolve()
            if base != target and base not in target.parents:
                raise ValueError(f"Unsafe path in zip: {member}")
        zf.extractall(tmp)
    tmp.replace(out_dir)
