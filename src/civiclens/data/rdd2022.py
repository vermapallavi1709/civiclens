"""RDD2022 (Road Damage Dataset 2022): download, read annotations, auto-label, register.

RDD2022 ships Pascal VOC XML boxes for its *train* images. We use the boxes only to derive
image-level labels (CLAUDE.md §6, step 2):

- D40 (pothole) or D20 (alligator crack) present   -> damaged=1, damage_level=severe
- only D00 / D10 (longitudinal / transverse crack) -> damaged=1, damage_level=minor
- damage boxes cover > ``severe_area_fraction``    -> raised to severe
- no damage boxes                                  -> normal=1

Its *test* images have no annotations, so they are not registered.

Download: the official figshare record is one 13 GB zip holding one uncompressed zip per country.
We read its table of contents over HTTP and fetch only the bytes of the countries we need, so
India costs ~530 MB, not 13 GB. The country zip is kept as received in ``data/raw/`` and is read
directly (no extraction), which avoids writing thousands of small files to Google Drive.
"""

from __future__ import annotations

import io
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import requests
from PIL import Image
from tqdm.auto import tqdm

SOURCE_PREFIX = "rdd2022"
_CHUNK = 8 << 20  # 8 MB per HTTP range request


def source_name(country: str) -> str:
    """Source key used in master.csv and as the raw folder name, e.g. ``rdd2022_india``."""
    return f"{SOURCE_PREFIX}_{country.lower()}"


def raw_zip_path(country: str, cfg: dict[str, Any]) -> Path:
    """Where the country zip is stored: ``data/raw/rdd2022_<country>/RDD2022_<country>.zip``."""
    return cfg["resolved"]["raw_dir"] / source_name(country) / f"RDD2022_{country}.zip"


def download(country: str, cfg: dict[str, Any]) -> Path:
    """Fetch ``RDD2022/<country>.zip`` out of the figshare archive into ``data/raw/``.

    Skips the download if the file already exists and is a valid zip, so it is safe to re-run.
    Returns the path of the country zip.
    """
    src_cfg = cfg["sources"]["rdd2022"]
    dest = raw_zip_path(country, cfg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and zipfile.is_zipfile(dest):
        return dest

    remote = io.BufferedReader(_HTTPRangeFile(src_cfg["figshare_url"]), buffer_size=_CHUNK)
    with zipfile.ZipFile(remote) as outer:
        member = outer.getinfo(src_cfg["member_pattern"].format(country=country))
        tmp = dest.with_suffix(".zip.part")
        with outer.open(member) as src, open(tmp, "wb") as out, tqdm(
            total=member.file_size, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            while chunk := src.read(_CHUNK):
                out.write(chunk)
                bar.update(len(chunk))
    if not zipfile.is_zipfile(tmp):
        raise IOError(f"Downloaded file for {country} is not a valid zip")
    tmp.replace(dest)
    return dest


def parse_annotation(xml_bytes: bytes) -> list[tuple[str, float]]:
    """Return ``(class_code, box_area_px)`` for every box in one Pascal VOC XML document."""
    root = ET.fromstring(xml_bytes)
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
    aliases = src_cfg.get("class_aliases", {})
    boxes = [(aliases.get(c, c), a) for c, a in boxes]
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


def register(country: str, cfg: dict[str, Any]) -> tuple[list[dict], Counter]:
    """Copy annotated train images from the country zip into ``data/images/`` and build rows.

    Returns ``(rows, class_counts)``. ``class_counts`` covers every class code seen in the XML,
    including non-damage codes, so we can check nothing unexpected is being ignored.
    Images already copied are not copied again.
    """
    src_cfg = cfg["sources"]["rdd2022"]
    images_dir: Path = cfg["resolved"]["images_dir"]
    images_dir.mkdir(parents=True, exist_ok=True)
    data_root: Path = cfg["resolved"]["data_root"]
    known = set(src_cfg["severe_classes"]) | set(src_cfg["minor_classes"])

    rows, class_counts, skipped = [], Counter(), 0
    with zipfile.ZipFile(raw_zip_path(country, cfg)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        images = {PurePosixPath(n).stem: n for n in names if n.lower().endswith(".jpg") and "/train/" in n}
        xmls = sorted(n for n in names if n.lower().endswith(".xml") and "/train/" in n)

        for xml_name in tqdm(xmls, desc=f"RDD2022 {country}"):
            stem = PurePosixPath(xml_name).stem
            img_name = images.get(stem)
            if img_name is None:
                skipped += 1
                continue
            img_bytes = zf.read(img_name)
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    width, height = im.size
            except Exception:  # corrupt image: leave it out, cleaning step reports totals
                skipped += 1
                continue
            boxes = parse_annotation(zf.read(xml_name))
            class_counts.update(c for c, _ in boxes)
            labels = labels_from_boxes(boxes, width, height, src_cfg)

            image_id = f"rdd_{stem.lower()}"
            dest = images_dir / f"{image_id}.jpg"
            if not dest.exists():
                dest.write_bytes(img_bytes)
            other = sorted({c for c, _ in boxes} - known)
            rows.append(
                {
                    "image_id": image_id,
                    "filepath": dest.relative_to(data_root).as_posix(),
                    "source": source_name(country),
                    "source_url": src_cfg["source_url"],
                    "licence": src_cfg["licence"],
                    # No sequence info in RDD2022; near-duplicates are grouped in notebook 04.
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


class _HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP using ``Range`` requests (with simple retries).

    figshare redirects every request to a short-lived signed URL, so each read goes through the
    original URL again.
    """

    def __init__(self, url: str, retries: int = 4):
        self.url, self.retries, self.pos = url, retries, 0
        self.session = requests.Session()
        r = self._get("bytes=0-0")
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = self._get(f"bytes={self.pos}-{end}").content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)

    def _get(self, byte_range: str) -> requests.Response:
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers={"Range": byte_range}, timeout=120)
                if r.status_code == 206:
                    return r
                r.raise_for_status()
                raise IOError(f"Server ignored the Range header (HTTP {r.status_code})")
            except (requests.RequestException, IOError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")
