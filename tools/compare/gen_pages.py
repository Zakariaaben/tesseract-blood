#!/usr/bin/env python3
"""Generate Phase 4 full-page OCR and OSD test corpus (English, French, Arabic)
using pango-view and ImageMagick (`magick`), and register real Apache-2.0 full
scanned pages fetched by `fetch_open_scans.py`.

Outputs (all git-ignored under `testdata/generated/pages/`):
  - Synthetic single-column, two-column (with gutter + horizontal rule),
    skewed (+3.0 deg), RTL Arabic, sparse (`--psm 11`), and 0/90/180/270 deg
    rotated EN/AR OSD PNGs at 300 DPI (8-bit grayscale).
  - Lossless 8-bit grayscale PNGs (preserving exact pixels & DPI) for the
    Apache-2.0 full scanned pages (`phototest.tif`, `eurotext.tif`,
    `8071_093.3B.tif`) alongside their exact ground-truth `.txt` files and
    `source_tif` references.
  - `testdata/generated/pages/manifest.json` describing every page, its ground
    truth, expected OSD metadata, and recommended PSM evaluation modes.
"""

from __future__ import annotations

import argparse
from html import escape as xml_escape
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "testdata" / "generated" / "pages"
DEFAULT_DPI = 300

TESS_TEST_BASE_URL = "https://github.com/tesseract-ocr/test/raw/main/testing"
TESS_TEST_PROJECT = "tesseract-ocr/test"
TESS_TEST_LICENSE = "Apache-2.0"


# ---------------------------------------------------------------------------
# Page text content (exact ground truth matches rendered content verbatim)
# ---------------------------------------------------------------------------

EN_SINGLE_COL_TITLE = "Optical Character Recognition Architecture"
EN_SINGLE_COL_PARAGRAPHS = [
    (
        "Modern optical character recognition separates document layout analysis from "
        "neural sequence recognition. Before decoding individual text lines, the layout "
        "engine removes photographic regions and rule lines, identifies tab stops and "
        "column partitions, and fits accurate baselines across each paragraph."
    ),
    (
        "Reliable baseline estimation allows both curved and skewed text lines to be "
        "normalized consistently into fixed-height strips. Word spacing analysis then "
        "groups connected components into words, preserving punctuation, abbreviations, "
        "and numerical expressions such as 300 DPI, 98.6%, and $1,425.00."
    ),
    (
        "Evaluating full pages across multiple fonts, paragraph structures, and page "
        "segmentation modes validates the entire pipeline end to end. Consistent metrics "
        "across character error rate, word error rate, latency, and peak memory ensure "
        "reproducible regressions are caught immediately."
    ),
]

EN_TWO_COL_BANNER_TITLE = "JOURNAL OF DOCUMENT ANALYSIS"
EN_TWO_COL_BANNER_SUBTITLE = "Volume 14, Issue 2 — December 2026"
EN_TWO_COL_LEFT_HEADING = "Column Partitioning"
EN_TWO_COL_LEFT_PARAGRAPHS = [
    (
        "Multi-column layouts require careful detection of vertical whitespace gutters "
        "and aligned tab stops. Without column segmentation, a naive line finder merges "
        "adjacent columns into a single broken sentence spanning the entire page width."
    ),
    (
        "Rule lines and decorative separators are detected prior to textline assembly "
        "so horizontal bars beneath headings never distort character bounding boxes or "
        "corrupt baseline estimates."
    ),
]
EN_TWO_COL_RIGHT_HEADING = "Reading Order Recovery"
EN_TWO_COL_RIGHT_PARAGRAPHS = [
    (
        "Once column partitions are established, blocks are ordered by vertical flow "
        "within each column from left to right in Latin scripts. Banners spanning both "
        "columns are emitted ahead of the partitioned body text."
    ),
    (
        "This layout benchmark tests whether the segmentation engine preserves exact "
        "column reading order, isolates the horizontal header rule, and maintains low "
        "character error rates across both narrow text columns."
    ),
]

EN_SKEWED_TITLE = "Geometric Deskew Verification"
EN_SKEWED_PARAGRAPHS = [
    (
        "Scanned paper pages frequently arrive rotated by several degrees due to "
        "mechanical feed alignment in flatbed or sheet-fed scanners. Even a modest "
        "three-degree tilt can disrupt horizontal projection profiles and split rows."
    ),
    (
        "Skew detection measures the dominant angle of text baselines across connected "
        "components and applies a clean rotation prior to final line extraction. Words "
        "remain crisp and legible when resampled at 300 dots per inch."
    ),
    (
        "Accurate deskew keeps paragraph grouping stable, prevents adjacent lines from "
        "bleeding into neighboring crops, and preserves punctuation, numbers (1024 and "
        "2048), and standard capitalization throughout the document."
    ),
]

FR_SINGLE_COL_TITLE = "Analyse de Mise en Page et Reconnaissance Optique"
FR_SINGLE_COL_PARAGRAPHS = [
    (
        "Dès Noël, le moteur analyse la géométrie complète de la page afin de repérer "
        "les paragraphes, les marges et les lignes de base. Les mots français tels que "
        "château, garçon, forêt, île, naïve, cœur et œufs exigent une grande précision "
        "lors du découpage des caractères accentués."
    ),
    (
        "« La qualité d'une numérisation à 300 ppp conditionne directement la fidélité "
        "du texte reconnu », rappellent Hélène et François dans leur rapport d'évaluation "
        "publié à Paris en décembre 2026. Les résultats atteignent 99,4 % d'exactitude "
        "sur les archives historiques de 1794."
    ),
    (
        "Les nombres et symboles courants doivent également rester intacts : température "
        "relevée de -4,5 °C à Chamonix-Mont-Blanc (74400), budget annuel estimé à "
        "48 750 € et taux de compression mesuré à 12,5 % sur cinq cents feuillets."
    ),
]

AR_SINGLE_COL_TITLE = "تحليل تخطيط الصفحات والتعرف الضوئي على الحروف"
AR_SINGLE_COL_PARAGRAPHS = [
    (
        "يعتمد محرك التعرف الضوئي على تحليل الصفحة الكاملة لفصل الفقرات وتحديد السطور "
        "الأساسية واتجاه القراءة من اليمين إلى اليسار. يساعد هذا الفصل الدقيق على "
        "معالجة النصوص العربية المتصلة دون تشويه الحروف أو النقاط."
    ),
    (
        "تعتمد دقة النتائج على وضوح الخط وتباعد الأسطر وجودة التحويل الثنائي للصورة "
        "قبل مرحلة فك التشفير العصبي. كما تضمن معاجم اللغة العربية تصحيح الكلمات "
        "والحفاظ على علامات الترقيم مثل الفاصلة والنقطة."
    ),
    (
        "يهدف هذا الاختبار الشامل إلى قياس معدل أخطاء الحروف والكلمات وسرعة التنفيذ "
        "واستهلاك الذاكرة عبر صفحات متعددة الفقرات باللغة العربية في عام 2026 "
        "بمقارنة مباشرة وموضوعية بين المحركين."
    ),
]

OSD_EN_TITLE = "Orientation and Script Detection Benchmark"
OSD_EN_PARAGRAPHS = [
    (
        "Automatic orientation and script detection inspects character outlines across "
        "all four orthogonal rotations before full-page layout segmentation begins. "
        "Identifying whether a page is upright, sideways, or upside down ensures that "
        "every downstream recognizer receives properly oriented text lines."
    ),
    (
        "In addition to clockwise rotation angles of 0, 90, 180, and 270 degrees, the "
        "detector classifies the dominant writing system such as Latin or Arabic. "
        "High confidence across multi-line passages guarantees reliable page rotation "
        "for archival scans and mobile document captures alike."
    ),
    (
        "This reference page provides balanced letter frequencies, clear serif shapes, "
        "and uniform line spacing at 300 DPI so both orientation-only mode and full "
        "automatic page segmentation with orientation detection can be verified."
    ),
]

OSD_AR_TITLE = "أنظمة التعرف الضوئي على الحروف العربية"
OSD_AR_PARAGRAPHS = [
    (
        "يعتمد تحليل الصفحات الحديث على فصل تخطيط الصفحة عن التعرف على السطور النصية. "
        "يتم تحليل كل فقرة لتحديد الأعمدة والسطور الأساسية وحدود الكلمات واتجاه القراءة "
        "قبل بدء فك التشفير العصبي للنص."
    ),
    (
        "يساعد التقييم الدقيق عبر مختلف الخطوط والزوايا والقرارات في ضمان أداء موثوق "
        "على المستندات الرقمية والصفحات الممسوحة ضوئيا بدقة عالية في جميع الظروف "
        "العملية والاختبارات القياسية."
    ),
]

# Scattered blocks ordered strictly top-to-bottom so --psm 11 reading order is deterministic.
SPARSE_BLOCKS = [
    ("ARCHIVE RECORD 2026-04", "Liberation Sans Bold 15", 130, 140),
    ("Status: Verified", "Liberation Sans 14", 1040, 470),
    ("Department of Optical Systems", "Liberation Serif 14", 170, 880),
    ("Reference Code: TESS-409", "Noto Sans 14", 940, 1290),
    ("Measured resolution: 300 DPI", "Liberation Serif 14", 210, 1700),
    ("Page 1 of 1", "Liberation Sans Bold 14", 1120, 2060),
]

REAL_SCAN_SPECS = [
    {
        "id": "scan_phototest",
        "source_file": "phototest.tif",
        "truth_file": "phototest.txt",
        "lang": "eng",
        "layout": "single_col",
        "rtl": False,
        "dpi": 200,
        "eval_psms": [3, 6],
        "notes": "Classic 640x480 200-DPI 12pt English full test page (tesseract-ocr/test)",
    },
    {
        "id": "scan_eurotext",
        "source_file": "eurotext.tif",
        "truth_file": "eurotext.txt",
        "lang": "eng",
        "layout": "single_col",
        "rtl": False,
        "dpi": 300,
        "eval_psms": [3, 6],
        "notes": "1024x800 300-DPI multilingual European full test page (tesseract-ocr/test)",
    },
    {
        "id": "scan_unlv_8071_093",
        "source_file": "8071_093.3B.tif",
        "truth_file": "8071_093.3B.txt",
        "lang": "eng",
        "layout": "multi_col_scan",
        "rtl": False,
        "dpi": 300,
        "eval_psms": [3],
        "notes": "3312x2550 300-DPI real scanned 3-column magazine page with photo (UNLV/ISRI)",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def image_dims(path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["magick", "identify", "-format", "%w %h", str(path)], text=True
    ).strip()
    w_s, h_s = out.split()
    return int(w_s), int(h_s)


def finalize_gray_png(src: Path, dst: Path, dpi: int, extra_args: list[str] | None = None) -> tuple[int, int]:
    """Convert any image to crisp 8-bit grayscale non-interlaced PNG with exact DPI metadata."""
    cmd = ["magick", str(src)]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(
        [
            "-colorspace",
            "Gray",
            "-units",
            "PixelsPerInch",
            "-density",
            str(dpi),
            "-define",
            "png:color-type=0",
            "-define",
            "png:bit-depth=8",
            str(dst),
        ]
    )
    run_cmd(cmd)
    return image_dims(dst)


def render_pango(
    content: str,
    out_png: Path,
    *,
    font: str,
    dpi: int = DEFAULT_DPI,
    width_pt: int | None = None,
    margin_px: int = 90,
    spacing_pt: int = 5,
    rtl: bool = False,
    align: str | None = None,
    markup: bool = False,
    tmp_dir: Path,
) -> Path:
    """Render text or Pango markup to a temporary PNG via `pango-view`."""
    txt_file = tmp_dir / f"{out_png.stem}.pango.txt"
    txt_file.write_text(content, encoding="utf-8")
    cmd = [
        "pango-view",
        "--no-display",
        "--backend=cairo",
        "--background=white",
        "--foreground=black",
        f"--margin={margin_px}",
        f"--dpi={dpi}",
        f"--font={font}",
        f"--spacing={spacing_pt}",
    ]
    if width_pt is not None:
        cmd.extend([f"--width={width_pt}", "--wrap=word"])
    if rtl:
        cmd.append("--rtl")
    if align is not None:
        cmd.append(f"--align={align}")
    if markup:
        cmd.append("--markup")
    cmd.extend([str(txt_file), f"--output={out_png}"])
    run_cmd(cmd)
    return out_png


def make_heading_and_body_markup(
    title: str,
    paragraphs: list[str],
    *,
    title_font: str,
    body_font: str,
) -> str:
    parts = [f'<span font_desc="{xml_escape(title_font)}">{xml_escape(title)}</span>']
    for para in paragraphs:
        parts.append(f'<span font_desc="{xml_escape(body_font)}">{xml_escape(para)}</span>')
    return "\n\n".join(parts)


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def discover_raw_scans_dir(override: Path | None) -> Path | None:
    candidates: list[Path] = []
    if override is not None:
        candidates.append(override.resolve())
    candidates.append(ROOT / "testdata" / "downloads" / "raw")
    # If running in a git worktree, fall back read-only to the main repository checkout.
    try:
        common_git = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if common_git:
            common_root = (ROOT / common_git).resolve().parent
            candidates.append(common_root / "testdata" / "downloads" / "raw")
    except (subprocess.CalledProcessError, OSError):
        pass

    for cand in candidates:
        if cand.is_dir() and (cand / "phototest.tif").is_file():
            return cand
    return None


# ---------------------------------------------------------------------------
# Individual page generators
# ---------------------------------------------------------------------------


def gen_single_col_page(
    *,
    page_id: str,
    lang: str,
    title: str,
    paragraphs: list[str],
    title_font: str,
    body_font: str,
    out_dir: Path,
    tmp_dir: Path,
    width_pt: int = 430,
    spacing_pt: int = 6,
    rtl: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    raw_png = tmp_dir / f"{page_id}_raw.png"
    out_png = out_dir / f"{page_id}.png"
    truth = "\n\n".join([title, *paragraphs])
    if rtl:
        render_pango(
            truth,
            raw_png,
            font=body_font,
            dpi=DEFAULT_DPI,
            width_pt=width_pt,
            margin_px=90,
            spacing_pt=spacing_pt,
            rtl=True,
            markup=False,
            tmp_dir=tmp_dir,
        )
    else:
        markup = make_heading_and_body_markup(
            title, paragraphs, title_font=title_font, body_font=body_font
        )
        render_pango(
            markup,
            raw_png,
            font=body_font,
            dpi=DEFAULT_DPI,
            width_pt=width_pt,
            margin_px=90,
            spacing_pt=spacing_pt,
            rtl=False,
            markup=True,
            tmp_dir=tmp_dir,
        )
    w, h = finalize_gray_png(raw_png, out_png, DEFAULT_DPI)
    return {
        "id": page_id,
        "category": "synthetic",
        "lang": lang,
        "layout": "single_col",
        "rtl": rtl,
        "dpi": DEFAULT_DPI,
        "width": w,
        "height": h,
        "image": rel_or_abs(out_png),
        "truth": truth,
        "eval_psms": [3, 6],
        "eval_osd": False,
        "fonts": [title_font, body_font] if not rtl else [body_font],
        "notes": notes,
    }


def gen_two_col_page(out_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    """Compose a genuine 2-column English page with full-width header, horizontal rule
    separator, and clear vertical gutter between independent left and right columns."""
    page_id = "page_en_two_col"
    out_png = out_dir / f"{page_id}.png"

    margin = 90
    gutter = 120
    col_width_pt = 215  # ~896 px at 300 DPI

    left_markup = make_heading_and_body_markup(
        EN_TWO_COL_LEFT_HEADING,
        EN_TWO_COL_LEFT_PARAGRAPHS,
        title_font="Liberation Sans Bold 13",
        body_font="Liberation Serif 11",
    )
    right_markup = make_heading_and_body_markup(
        EN_TWO_COL_RIGHT_HEADING,
        EN_TWO_COL_RIGHT_PARAGRAPHS,
        title_font="Liberation Sans Bold 13",
        body_font="Liberation Serif 11",
    )
    banner_markup = (
        f'<span font_desc="Liberation Sans Bold 17">{xml_escape(EN_TWO_COL_BANNER_TITLE)}</span>\n'
        f'<span font_desc="Liberation Sans 11">{xml_escape(EN_TWO_COL_BANNER_SUBTITLE)}</span>'
    )

    left_png = render_pango(
        left_markup,
        tmp_dir / "two_col_left.png",
        font="Liberation Serif 11",
        dpi=DEFAULT_DPI,
        width_pt=col_width_pt,
        margin_px=0,
        spacing_pt=5,
        markup=True,
        tmp_dir=tmp_dir,
    )
    right_png = render_pango(
        right_markup,
        tmp_dir / "two_col_right.png",
        font="Liberation Serif 11",
        dpi=DEFAULT_DPI,
        width_pt=col_width_pt,
        margin_px=0,
        spacing_pt=5,
        markup=True,
        tmp_dir=tmp_dir,
    )
    lw, lh = image_dims(left_png)
    rw, rh = image_dims(right_png)
    col_w = max(lw, rw)
    col_h = max(lh, rh)
    content_w = col_w * 2 + gutter
    banner_width_pt = int(round(content_w * 72.0 / DEFAULT_DPI))

    banner_png = render_pango(
        banner_markup,
        tmp_dir / "two_col_banner.png",
        font="Liberation Sans 11",
        dpi=DEFAULT_DPI,
        width_pt=banner_width_pt,
        margin_px=0,
        spacing_pt=4,
        align="center",
        markup=True,
        tmp_dir=tmp_dir,
    )
    bw, bh = image_dims(banner_png)

    rule_pad_top = 28
    rule_thick = 5
    rule_pad_bot = 42

    canvas_w = max(content_w, bw) + 2 * margin
    rule_y = margin + bh + rule_pad_top
    cols_y = rule_y + rule_thick + rule_pad_bot
    canvas_h = cols_y + col_h + margin

    banner_x = (canvas_w - bw) // 2
    left_x = margin
    right_x = margin + col_w + gutter

    composed = tmp_dir / "two_col_composed.png"
    run_cmd(
        [
            "magick",
            "-size",
            f"{canvas_w}x{canvas_h}",
            "xc:white",
            str(banner_png),
            "-geometry",
            f"+{banner_x}+{margin}",
            "-composite",
            "-fill",
            "black",
            "-draw",
            f"rectangle {margin},{rule_y} {canvas_w - margin},{rule_y + rule_thick - 1}",
            str(left_png),
            "-geometry",
            f"+{left_x}+{cols_y}",
            "-composite",
            str(right_png),
            "-geometry",
            f"+{right_x}+{cols_y}",
            "-composite",
            str(composed),
        ]
    )
    w, h = finalize_gray_png(composed, out_png, DEFAULT_DPI)

    truth = "\n\n".join(
        [
            EN_TWO_COL_BANNER_TITLE,
            EN_TWO_COL_BANNER_SUBTITLE,
            EN_TWO_COL_LEFT_HEADING,
            *EN_TWO_COL_LEFT_PARAGRAPHS,
            EN_TWO_COL_RIGHT_HEADING,
            *EN_TWO_COL_RIGHT_PARAGRAPHS,
        ]
    )
    return {
        "id": page_id,
        "category": "synthetic",
        "lang": "eng",
        "layout": "two_col",
        "rtl": False,
        "dpi": DEFAULT_DPI,
        "width": w,
        "height": h,
        "gutter_px": gutter,
        "has_horizontal_rule": True,
        "image": rel_or_abs(out_png),
        "truth": truth,
        "eval_psms": [3],
        "eval_osd": False,
        "fonts": ["Liberation Sans Bold 17", "Liberation Sans Bold 13", "Liberation Serif 11"],
        "notes": "Two-column English page with full-width header, horizontal rule, and 120px gutter",
    }


def gen_skewed_page(out_dir: Path, tmp_dir: Path, skew_deg: float = 3.0) -> dict[str, Any]:
    page_id = "page_en_skewed"
    out_png = out_dir / f"{page_id}.png"
    raw_png = tmp_dir / f"{page_id}_upright.png"

    markup = make_heading_and_body_markup(
        EN_SKEWED_TITLE,
        EN_SKEWED_PARAGRAPHS,
        title_font="Liberation Serif Bold 14",
        body_font="Liberation Serif 12",
    )
    render_pango(
        markup,
        raw_png,
        font="Liberation Serif 12",
        dpi=DEFAULT_DPI,
        width_pt=380,
        margin_px=90,
        spacing_pt=10,
        markup=True,
        tmp_dir=tmp_dir,
    )
    w, h = finalize_gray_png(
        raw_png,
        out_png,
        DEFAULT_DPI,
        extra_args=[
            "-background",
            "white",
            "-virtual-pixel",
            "white",
            "-rotate",
            f"{skew_deg}",
            "-bordercolor",
            "white",
            "-border",
            "40",
        ],
    )
    truth = "\n\n".join([EN_SKEWED_TITLE, *EN_SKEWED_PARAGRAPHS])
    return {
        "id": page_id,
        "category": "synthetic",
        "lang": "eng",
        "layout": "skewed",
        "skew_deg": skew_deg,
        "rtl": False,
        "dpi": DEFAULT_DPI,
        "width": w,
        "height": h,
        "image": rel_or_abs(out_png),
        "truth": truth,
        "eval_psms": [3, 6],
        "eval_osd": False,
        "fonts": ["Liberation Serif Bold 14", "Liberation Serif 12"],
        "notes": f"English multi-paragraph page rotated +{skew_deg} degrees clockwise",
    }


def gen_osd_series(
    *,
    prefix: str,
    lang: str,
    script: str,
    title: str,
    paragraphs: list[str],
    title_font: str,
    body_font: str,
    rtl: bool,
    spacing_pt: int,
    out_dir: Path,
    tmp_dir: Path,
) -> list[dict[str, Any]]:
    base_png = tmp_dir / f"{prefix}_base.png"
    truth = "\n\n".join([title, *paragraphs])
    if rtl:
        render_pango(
            truth,
            base_png,
            font=body_font,
            dpi=DEFAULT_DPI,
            width_pt=420,
            margin_px=90,
            spacing_pt=spacing_pt,
            rtl=True,
            markup=False,
            tmp_dir=tmp_dir,
        )
    else:
        markup = make_heading_and_body_markup(
            title, paragraphs, title_font=title_font, body_font=body_font
        )
        render_pango(
            markup,
            base_png,
            font=body_font,
            dpi=DEFAULT_DPI,
            width_pt=420,
            margin_px=90,
            spacing_pt=spacing_pt,
            rtl=False,
            markup=True,
            tmp_dir=tmp_dir,
        )

    entries: list[dict[str, Any]] = []
    for deg in (0, 90, 180, 270):
        page_id = f"{prefix}_{deg}"
        out_png = out_dir / f"{page_id}.png"
        extra = ["-rotate", str(deg)] if deg != 0 else []
        w, h = finalize_gray_png(base_png, out_png, DEFAULT_DPI, extra_args=extra)
        rotate_to_upright = (360 - deg) % 360
        entries.append(
            {
                "id": page_id,
                "category": "osd",
                "lang": lang,
                "layout": "osd",
                "rtl": rtl,
                "dpi": DEFAULT_DPI,
                "width": w,
                "height": h,
                "rotation_cw_deg": deg,
                "osd_expected": {
                    "orientation_deg": deg,
                    "rotate_deg": rotate_to_upright,
                    "script": script,
                },
                "image": rel_or_abs(out_png),
                "truth": truth,
                "eval_psms": [1],
                "eval_osd": True,
                "fonts": [body_font] if rtl else [title_font, body_font],
                "notes": (
                    f"{script} multi-paragraph page rotated {deg} deg clockwise "
                    f"(expected OSD Orientation={deg}, Rotate={rotate_to_upright}, Script={script})"
                ),
            }
        )
    return entries


def gen_sparse_page(out_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    page_id = "page_en_sparse"
    out_png = out_dir / f"{page_id}.png"
    canvas_w, canvas_h = 1900, 2300

    cmd: list[str] = ["magick", "-size", f"{canvas_w}x{canvas_h}", "xc:white"]
    truth_lines: list[str] = []
    for idx, (text, font, x, y) in enumerate(SPARSE_BLOCKS):
        blk_png = render_pango(
            text,
            tmp_dir / f"sparse_blk_{idx}.png",
            font=font,
            dpi=DEFAULT_DPI,
            width_pt=None,
            margin_px=8,
            spacing_pt=0,
            rtl=False,
            markup=False,
            tmp_dir=tmp_dir,
        )
        cmd.extend([str(blk_png), "-geometry", f"+{x}+{y}", "-composite"])
        truth_lines.append(text)

    composed = tmp_dir / f"{page_id}_composed.png"
    cmd.append(str(composed))
    run_cmd(cmd)
    w, h = finalize_gray_png(composed, out_png, DEFAULT_DPI)

    return {
        "id": page_id,
        "category": "synthetic",
        "lang": "eng",
        "layout": "sparse",
        "rtl": False,
        "dpi": DEFAULT_DPI,
        "width": w,
        "height": h,
        "image": rel_or_abs(out_png),
        "truth": "\n\n".join(truth_lines),
        "eval_psms": [11],
        "eval_osd": False,
        "fonts": sorted({f for _, f, _, _ in SPARSE_BLOCKS}),
        "notes": "Six scattered text blocks on a 1900x2300 white canvas for --psm 11 sparse text mode",
    }


def register_real_scans(
    raw_scans_dir: Path | None, out_dir: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    if raw_scans_dir is None:
        warnings.append(
            "Real Apache-2.0 scans not found in testdata/downloads/raw/. "
            "Run `python3 tools/compare/fetch_open_scans.py` or pass --raw-scans-dir DIR."
        )
        return entries, warnings

    for spec in REAL_SCAN_SPECS:
        tif_path = raw_scans_dir / spec["source_file"]
        txt_path = raw_scans_dir / spec["truth_file"]
        if not tif_path.is_file():
            warnings.append(f"Skipping {spec['id']}: missing {tif_path}")
            continue
        if not txt_path.is_file():
            warnings.append(f"Skipping {spec['id']}: missing {txt_path}")
            continue

        out_png = out_dir / f"{spec['id']}.png"
        w, h = finalize_gray_png(tif_path, out_png, spec["dpi"])
        truth = txt_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
        entries.append(
            {
                "id": spec["id"],
                "category": "scan",
                "lang": spec["lang"],
                "layout": spec["layout"],
                "rtl": spec["rtl"],
                "dpi": spec["dpi"],
                "width": w,
                "height": h,
                "image": rel_or_abs(out_png),
                "source_tif": rel_or_abs(tif_path),
                "source_file": spec["source_file"],
                "truth_file": rel_or_abs(txt_path),
                "source_url": f"{TESS_TEST_BASE_URL}/{spec['source_file']}",
                "project": TESS_TEST_PROJECT,
                "license": TESS_TEST_LICENSE,
                "truth": truth,
                "eval_psms": spec["eval_psms"],
                "eval_osd": False,
                "notes": spec["notes"],
            }
        )
    return entries, warnings


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Phase 4 full-page synthetic & real-scan OCR/OSD test corpus."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for generated PNGs and manifest.json (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--raw-scans-dir",
        type=Path,
        default=None,
        help="Optional directory containing Apache-2.0 scans from fetch_open_scans.py.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_scans_dir = discover_raw_scans_dir(args.raw_scans_dir)

    entries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tess_gen_pages_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # 1. Single-column English (3 paragraphs + heading, 300 DPI)
        entries.append(
            gen_single_col_page(
                page_id="page_en_single_col",
                lang="eng",
                title=EN_SINGLE_COL_TITLE,
                paragraphs=EN_SINGLE_COL_PARAGRAPHS,
                title_font="Liberation Sans Bold 16",
                body_font="Liberation Serif 12",
                out_dir=out_dir,
                tmp_dir=tmp_dir,
                spacing_pt=6,
                notes="Multi-paragraph English page (heading + 3 body paragraphs, 300 DPI)",
            )
        )

        # 2. Genuine two-column English layout (gutter + horizontal rule separator)
        entries.append(gen_two_col_page(out_dir, tmp_dir))

        # 3. Skewed English page (+3.0 deg clockwise)
        entries.append(gen_skewed_page(out_dir, tmp_dir, skew_deg=3.0))

        # 4. Single-column French page (accents, guillemets, digits)
        entries.append(
            gen_single_col_page(
                page_id="page_fr_single_col",
                lang="fra",
                title=FR_SINGLE_COL_TITLE,
                paragraphs=FR_SINGLE_COL_PARAGRAPHS,
                title_font="Noto Sans Bold 15",
                body_font="Liberation Serif 12",
                out_dir=out_dir,
                tmp_dir=tmp_dir,
                spacing_pt=6,
                notes="Multi-paragraph French page with accents, guillemets, digits (300 DPI)",
            )
        )

        # 5. Single-column RTL Arabic page
        entries.append(
            gen_single_col_page(
                page_id="page_ar_single_col",
                lang="ara",
                title=AR_SINGLE_COL_TITLE,
                paragraphs=AR_SINGLE_COL_PARAGRAPHS,
                title_font="Noto Naskh Arabic 16",
                body_font="Noto Naskh Arabic 16",
                out_dir=out_dir,
                tmp_dir=tmp_dir,
                width_pt=420,
                spacing_pt=14,
                rtl=True,
                notes="Multi-paragraph RTL Arabic page rendered with Noto Naskh Arabic (300 DPI)",
            )
        )

        # 6. 4 rotated English OSD pages (0/90/180/270 deg CW)
        entries.extend(
            gen_osd_series(
                prefix="page_osd_en",
                lang="eng",
                script="Latin",
                title=OSD_EN_TITLE,
                paragraphs=OSD_EN_PARAGRAPHS,
                title_font="Liberation Sans Bold 15",
                body_font="Liberation Serif 12",
                rtl=False,
                spacing_pt=6,
                out_dir=out_dir,
                tmp_dir=tmp_dir,
            )
        )

        # 7. 4 rotated Arabic OSD pages (0/90/180/270 deg CW)
        entries.extend(
            gen_osd_series(
                prefix="page_osd_ar",
                lang="ara",
                script="Arabic",
                title=OSD_AR_TITLE,
                paragraphs=OSD_AR_PARAGRAPHS,
                title_font="Noto Naskh Arabic 16",
                body_font="Noto Naskh Arabic 16",
                rtl=True,
                spacing_pt=14,
                out_dir=out_dir,
                tmp_dir=tmp_dir,
            )
        )

        # 8. Sparse English page (--psm 11)
        entries.append(gen_sparse_page(out_dir, tmp_dir))

        # 9. Real Apache-2.0 full scanned pages (phototest, eurotext, 8071_093.3B)
        scan_entries, warnings = register_real_scans(raw_scans_dir, out_dir)
        entries.extend(scan_entries)

    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    n_synth = sum(1 for e in entries if e["category"] == "synthetic")
    n_osd = sum(1 for e in entries if e["category"] == "osd")
    n_scan = sum(1 for e in entries if e["category"] == "scan")
    print(
        f"Generated {len(entries)} Phase 4 pages in {out_dir} "
        f"(synthetic={n_synth}, osd={n_osd}, scans={n_scan})"
    )
    print(f"Manifest written to: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
