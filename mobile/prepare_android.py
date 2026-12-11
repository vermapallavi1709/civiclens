"""Finish the generated Android project: permissions, privacy, icon and version.

Run by the GitHub build after ``npx cap add android`` (the android/ folder is generated each time,
so changes to it live here):  python3 prepare_android.py <version number>
"""

import re
import sys
from pathlib import Path

MAIN = Path(__file__).parent / "android" / "app" / "src" / "main"

PERMISSIONS = """    <uses-permission android:name="android.permission.CAMERA" />
    <uses-permission android:name="android.permission.ACCESS_COARSE_LOCATION" />
    <uses-permission android:name="android.permission.ACCESS_FINE_LOCATION" />
    <uses-feature android:name="android.hardware.camera" android:required="false" />
    <uses-feature android:name="android.hardware.location.gps" android:required="false" />
"""

# A road with a yellow centre line, inside the circle that every phone shows.
ICON = """<?xml version="1.0" encoding="utf-8"?>
<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="108dp" android:height="108dp" android:viewportWidth="108" android:viewportHeight="108">
    <path android:fillColor="#F5F5F2" android:pathData="M46,28 L62,28 L80,80 L28,80 Z" />
    <path android:fillColor="#24282C" android:pathData="M48.5,28 L59.5,28 L74,80 L34,80 Z" />
    <path android:fillColor="#F7BD16" android:pathData="M53,32 L55,32 L55.5,42 L52.5,42 Z" />
    <path android:fillColor="#F7BD16" android:pathData="M52.2,48 L55.8,48 L56.5,60 L51.5,60 Z" />
    <path android:fillColor="#F7BD16" android:pathData="M51,67 L57,67 L57.8,80 L50.2,80 Z" />
</vector>
"""
ADAPTIVE = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/civiclens_icon_background" />
    <foreground android:drawable="@drawable/civiclens_icon" />
</adaptive-icon>
"""
COLOUR = """<?xml version="1.0" encoding="utf-8"?>
<resources><color name="civiclens_icon_background">#3B4248</color></resources>
"""


def replace_once(path: Path, pattern: str, new: str) -> None:
    """Change exactly one place, or stop the build: a new template must not be half-patched."""
    text, n = re.subn(pattern, lambda _: new, path.read_text(encoding="utf-8"))
    if n != 1:
        raise SystemExit(f"{path.name}: expected one match for {pattern!r}, found {n}")
    path.write_text(text, encoding="utf-8")


def main() -> None:
    version = int(sys.argv[1])
    manifest = MAIN / "AndroidManifest.xml"
    replace_once(manifest, r"</manifest>", PERMISSIONS + "</manifest>")
    # Reports stay on the phone: do not copy them into the owner's cloud backup.
    replace_once(manifest, r'android:allowBackup="true"', 'android:allowBackup="false"')
    (MAIN / "res/drawable/civiclens_icon.xml").write_text(ICON, encoding="utf-8")
    (MAIN / "res/values/civiclens_icon.xml").write_text(COLOUR, encoding="utf-8")
    for name in ("ic_launcher.xml", "ic_launcher_round.xml"):
        (MAIN / "res/mipmap-anydpi-v26" / name).write_text(ADAPTIVE, encoding="utf-8")
    gradle = MAIN.parents[1] / "build.gradle"
    replace_once(gradle, r"versionCode 1\b", f"versionCode {version}")
    replace_once(gradle, r'versionName "1.0"', f'versionName "1.0.{version}"')


if __name__ == "__main__":
    main()
