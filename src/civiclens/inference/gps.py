"""Read the GPS location from a photo's EXIF data (CLAUDE.md §9).

Phone cameras usually store latitude/longitude in EXIF; WhatsApp and many apps strip it. A missing
location is normal, so every function here returns ``None`` instead of raising.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO

from PIL import Image

GPS_IFD = 0x8825
# EXIF GPS tag numbers
LAT_REF, LAT, LON_REF, LON = 1, 2, 3, 4


def _to_degrees(dms) -> float:
    """(degrees, minutes, seconds) as EXIF rationals → decimal degrees."""
    d, m, s = (float(x) for x in dms)
    return d + m / 60 + s / 3600


def read_gps(source: str | Path | IO[bytes] | Image.Image) -> tuple[float, float] | None:
    """Return ``(latitude, longitude)`` in decimal degrees, or ``None`` when the photo has no GPS."""
    try:
        img = source if isinstance(source, Image.Image) else Image.open(source)
        gps = img.getexif().get_ifd(GPS_IFD)
        if not gps or LAT not in gps or LON not in gps:
            return None
        lat, lon = _to_degrees(gps[LAT]), _to_degrees(gps[LON])
        if str(gps.get(LAT_REF, "N")).upper().startswith("S"):
            lat = -lat
        if str(gps.get(LON_REF, "E")).upper().startswith("W"):
            lon = -lon
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            return None
        return round(lat, 6), round(lon, 6)
    except Exception:  # noqa: BLE001 - corrupt or unusual EXIF is treated as "no location"
        return None
