#!/usr/bin/env python3
"""Fetch open-licensed (Apache-2.0) test scan images from tesseract-ocr/test
into git-ignored testdata/downloads/ and extract single-line grayscale PNG crops
with known ground truth for Phase 1 comparison.

All source URLs, authors/projects, and licences are documented in
testdata/LICENSES.md.
"""

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "testdata" / "downloads" / "raw"
SCANS_DIR = ROOT / "testdata" / "downloads" / "scans"

BASE_URL = "https://github.com/tesseract-ocr/test/raw/main/testing"
LICENSE_NAME = "Apache-2.0"
PROJECT_NAME = "tesseract-ocr/test"

# Source files to fetch from tesseract-ocr/test/testing/ (Apache License 2.0).
SOURCES = [
    "phototest.tif",
    "phototest.txt",
    "eurotext.tif",
    "eurotext.txt",
    "HelloGoogle.tif",
    "arabic.tif",
    "8071_093.3B.tif",
    "8071_093.3B.txt",
]

# Single-line crops extracted from the downloaded pages/images.
# Each crop specifies either an explicit ImageMagick geometry ("WxH+X+Y")
# or "trim" (tight trim around foreground + white border).
LINE_SPECS = [
    # phototest.tif (640x480) — classic Tesseract 12pt English test page
    {
        "id": "scan_en_phototest_01",
        "lang": "eng",
        "source_file": "phototest.tif",
        "crop": "560x38+28+88",
        "truth": "This is a lot of 12 point text to test the",
        "rtl": False,
        "notes": "Line 1 of phototest.tif",
    },
    {
        "id": "scan_en_phototest_02",
        "lang": "eng",
        "source_file": "phototest.tif",
        "crop": "598x38+28+122",
        "truth": "ocr code and see if it works on all types",
        "rtl": False,
        "notes": "Line 2 of phototest.tif",
    },
    {
        "id": "scan_en_phototest_04",
        "lang": "eng",
        "source_file": "phototest.tif",
        "crop": "566x38+28+190",
        "truth": "The quick brown dog jumped over the",
        "rtl": False,
        "notes": "Line 4 of phototest.tif",
    },
    # eurotext.tif (1024x800) — multilingual European text (English + French)
    {
        "id": "scan_en_eurotext_01",
        "lang": "eng",
        "source_file": "eurotext.tif",
        "crop": "740x54+94+62",
        "truth": "The (quick) [brown] {fox} jumps!",
        "rtl": False,
        "notes": "Line 1 of eurotext.tif (English punctuation/brackets)",
    },
    {
        "id": "scan_en_eurotext_02",
        "lang": "eng",
        "source_file": "eurotext.tif",
        "crop": "800x54+94+112",
        "truth": "Over the $43,456.78 <lazy> #90 dog",
        "rtl": False,
        "notes": "Line 2 of eurotext.tif (English currency/digits/symbols)",
    },
    {
        "id": "scan_fr_eurotext_06",
        "lang": "fra",
        "source_file": "eurotext.tif",
        "crop": "340x48+590+314",
        "truth": "Le renard brun",
        "rtl": False,
        "notes": "French phrase from line 6 of eurotext.tif",
    },
    {
        "id": "scan_fr_eurotext_07",
        "lang": "fra",
        "source_file": "eurotext.tif",
        "crop": "750x52+92+362",
        "truth": "«rapide» saute par-dessus le chien",
        "rtl": False,
        "notes": "Line 7 of eurotext.tif (French guillemets and hyphen)",
    },
    # HelloGoogle.tif (400x200) — Tesseract single-line English test image
    {
        "id": "scan_en_hellogoogle",
        "lang": "eng",
        "source_file": "HelloGoogle.tif",
        "crop": "trim",
        "truth": "Hello Google",
        "rtl": False,
        "notes": "Trimmed foreground from HelloGoogle.tif",
    },
    # 8071_093.3B.tif (3312x2550) — real 300 DPI scanned book page (UNLV/ISRI in tesseract-ocr/test)
    {
        "id": "scan_en_unlv_01",
        "lang": "eng",
        "source_file": "8071_093.3B.tif",
        "crop": "642x54+168+293",
        "truth": "puppy, sometimes bursting into",
        "rtl": False,
        "notes": "Scanned 300-DPI book line from 8071_093.3B.tif",
    },
    {
        "id": "scan_en_unlv_02",
        "lang": "eng",
        "source_file": "8071_093.3B.tif",
        "crop": "640x52+168+340",
        "truth": "tears. When her worried parents",
        "rtl": False,
        "notes": "Scanned 300-DPI book line from 8071_093.3B.tif",
    },
    {
        "id": "scan_en_unlv_03",
        "lang": "eng",
        "source_file": "8071_093.3B.tif",
        "crop": "640x52+168+386",
        "truth": "questioned her, she would answer,",
        "rtl": False,
        "notes": "Scanned 300-DPI book line from 8071_093.3B.tif",
    },
    # arabic.tif (600x200) — Tesseract Arabic single-word test image
    {
        "id": "scan_ar_arabic",
        "lang": "ara",
        "source_file": "arabic.tif",
        "crop": "trim",
        "truth": "العربي",
        "rtl": True,
        "notes": "Trimmed Arabic word from arabic.tif",
    },
]


def download_file(url: str, dest: Path, timeout: float, force: bool) -> bool:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tesseract-blood-fetch/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            print(f"[warn] empty response from {url}", file=sys.stderr)
            return False
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[warn] failed to fetch {url}: {exc}", file=sys.stderr)
        if tmp.exists():
            tmp.unlink()
        return False


def extract_line_crop(src_path: Path, out_png: Path, crop: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if crop == "trim":
        cmd = [
            "magick",
            str(src_path),
            "-trim",
            "+repage",
            "-bordercolor",
            "white",
            "-border",
            "14",
            "-colorspace",
            "Gray",
            "-type",
            "Grayscale",
            "-depth",
            "8",
            str(out_png),
        ]
    else:
        cmd = [
            "magick",
            str(src_path),
            "-crop",
            crop,
            "+repage",
            "-colorspace",
            "Gray",
            "-type",
            "Grayscale",
            "-depth",
            "8",
            str(out_png),
        ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Apache-2.0 scan images from tesseract-ocr/test and extract single-line crops."
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-file HTTP download timeout in seconds (default: 15).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already cached in testdata/downloads/raw/.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SCANS_DIR.mkdir(parents=True, exist_ok=True)

    available_sources: set[str] = set()
    for name in SOURCES:
        url = f"{BASE_URL}/{name}"
        dest = RAW_DIR / name
        if download_file(url, dest, timeout=args.timeout, force=args.force):
            available_sources.add(name)
        else:
            print(f"[warn] skipping unavailable source {name}", file=sys.stderr)

    entries = []
    for spec in LINE_SPECS:
        src_name = spec["source_file"]
        if src_name not in available_sources:
            print(f"[warn] skipping crop {spec['id']} (missing {src_name})", file=sys.stderr)
            continue
        src_path = RAW_DIR / src_name
        out_png = SCANS_DIR / f"{spec['id']}.png"
        try:
            extract_line_crop(src_path, out_png, spec["crop"])
        except subprocess.CalledProcessError as exc:
            print(f"[warn] failed to crop {spec['id']} from {src_name}: {exc}", file=sys.stderr)
            continue
        entries.append(
            {
                "id": spec["id"],
                "lang": spec["lang"],
                "image": str(out_png.relative_to(ROOT)),
                "truth": spec["truth"],
                "rtl": spec["rtl"],
                "source_file": src_name,
                "source_url": f"{BASE_URL}/{src_name}",
                "project": PROJECT_NAME,
                "license": LICENSE_NAME,
                "notes": spec["notes"],
            }
        )

    manifest_path = SCANS_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Fetched {len(available_sources)}/{len(SOURCES)} source files and extracted "
        f"{len(entries)}/{len(LINE_SPECS)} single-line scans into {SCANS_DIR}"
    )
    return 0 if entries else 1


if __name__ == "__main__":
    sys.exit(main())
