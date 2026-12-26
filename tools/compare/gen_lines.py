#!/usr/bin/env python3
"""Generate clean synthetic single-line OCR test images (English, French, Arabic)
using pango-view with installed system fonts.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "testdata" / "generated" / "lines"

SAMPLES = [
    # English
    ("en_01_pangram", "eng", "The quick brown fox jumps over the lazy dog.", "Liberation Serif 18", False),
    ("en_02_digits", "eng", "Invoice #48291: Total $1,234.56 on 2026-12-26.", "Liberation Sans 18", False),
    ("en_03_upper", "eng", "TESSERACT OPTICAL CHARACTER RECOGNITION", "Noto Sans 16", False),
    ("en_04_code", "eng", "fn parse(x: u64) -> Result<str, Error>", "Liberation Mono 16", False),
    ("en_05_short", "eng", "Hello, World!", "Liberation Serif 24", False),
    ("en_06_small", "eng", "Sphinx of black quartz, judge my vow 0123456789.", "Liberation Sans 12", False),
    ("en_07_large", "eng", "Pack my box with five dozen liquor jugs.", "Liberation Serif 28", False),
    ("en_08_punct", "eng", "Wait--what? (Yes, 98.6% sure!) [a/b] & c+d=e.", "Noto Sans 18", False),
    # French
    ("fr_01_accents", "fra", "Dès Noël, où un zéphyr haï me vêt de glaçons würmiens.", "Liberation Serif 18", False),
    ("fr_02_phrase", "fra", "L'été dernier, François a acheté cinq œufs à 4,50 €.", "Liberation Sans 18", False),
    ("fr_03_upper", "fra", "ÉCOLE POLYTECHNIQUE FRANÇAISE — PARIS 1794", "Noto Sans 16", False),
    ("fr_04_guillemets", "fra", "« Bonjour, ça va bien ? » demanda Hélène à Étienne.", "Liberation Serif 18", False),
    ("fr_05_cedilla", "fra", "Les garçons français préfèrent les crêpes aux myrtilles.", "Noto Sans 18", False),
    ("fr_06_numbers", "fra", "Température : -12,5 °C à Chamonix-Mont-Blanc (74400).", "Liberation Sans 16", False),
    # Arabic (RTL)
    ("ar_01_greeting", "ara", "مرحبا بكم في محرك التعرف الضوئي على الحروف", "Noto Naskh Arabic 20", True),
    ("ar_02_sentence", "ara", "العلم نور والجهل ظلام في كل زمان ومكان", "Noto Naskh Arabic 20", True),
    ("ar_03_sans", "ara", "تطوير برمجيات مفتوحة المصدر بلغة حديثة", "Noto Sans Arabic 20", True),
    ("ar_04_numbers", "ara", "تاريخ اليوم ٢٦ ديسمبر ٢٠٢٦ الساعة 14:30", "Noto Naskh Arabic 20", True),
    ("ar_05_short", "ara", "السلام عليكم ورحمة الله", "Noto Naskh Arabic 24", True),
    ("ar_06_kufi", "ara", "الجزائر والمغرب وتونس ومصر والأردن", "Noto Kufi Arabic 18", True),
]


def render_line(sample_id: str, lang: str, text: str, font: str, rtl: bool) -> dict:
    out_png = OUT_DIR / f"{sample_id}.png"
    cmd = [
        "pango-view",
        "--no-display",
        "--backend=cairo",
        "--background=white",
        "--foreground=black",
        "--margin=14",
        "--dpi=200",
        f"--font={font}",
        "--single-par",
        f"--text={text}",
        f"--output={out_png}",
    ]
    if rtl:
        cmd.append("--rtl")
    subprocess.run(cmd, check=True)
    # Convert to crisp 8-bit grayscale PNG so both C++ and Blood read identical 8-bit gray pixels.
    subprocess.run(
        ["magick", str(out_png), "-colorspace", "Gray", "-type", "Grayscale", "-depth", "8", str(out_png)],
        check=True,
    )
    return {
        "id": sample_id,
        "lang": lang,
        "image": str(out_png.relative_to(ROOT)),
        "truth": text,
        "font": font,
        "rtl": rtl,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for sample in SAMPLES:
        entries.append(render_line(*sample))
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(entries)} line images in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
