#!/usr/bin/env python3
"""Phase 5 output-format & CLI comparison harness:
C++ Tesseract 5.5.5 vs Pure-Blood Tesseract.

Validates and compares every Phase 5 output format, multi-page TIFF handling,
and CLI feature:
  1. Six representative pages across languages and layouts (`--oem 1 --psm 3`):
       - page_en_single_col (eng)
       - page_en_two_col    (eng, multi-column + horizontal rule)
       - page_fr_single_col (fra, accents + guillemets)
       - page_ar_single_col (ara, RTL)
       - scan_phototest     (eng, real Apache-2.0 scan)
       - scan_eurotext      (eng, real Apache-2.0 multilingual scan)
     across all 8 output formats:
       `txt`, `tsv`, `hocr`, `alto`, `pdf`, `makebox`, `wordstrbox`, `lstmbox`.
  2. Multi-page TIFF (deterministic 2-page lossless Baseline TIFF 6.0 combining
     `scan_phototest.png` + `page_en_single_col.png`, built in pure Python with
     no external imaging dependency) across `txt`, `tsv`, `hocr`, `alto`, `pdf`,
     `textonly_pdf=1`, `makebox`, `wordstrbox`, and `lstmbox`.
  3. CLI features:
       - `stdin` -> `stdout`
       - multiple simultaneous output format arguments in one invocation
       - `-c hocr_font_info=1`
       - `-c hocr_char_boxes=1`
       - `-c textonly_pdf=1`
       - `--user-words <file>`

Supports `--cpp-only` baseline validation and `--blood-bin PATH` comparison mode.
Measures wall-clock latency and per-process peak RSS (`ru_maxrss` KB via
`os.wait4`), validates PDFs via `qpdf --check` and `pdftotext` when available,
and writes a structured JSON report to `tools/compare/out/phase5_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET
import zlib

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_JSON = ROOT / "tools" / "compare" / "out" / "phase5_report.json"

DEFAULT_TESSDATA_DIRS = [
    ROOT / "testdata" / "tessdata",
    Path("/usr/share/tessdata"),
    Path("/usr/share/tesseract-ocr/5/tessdata"),
    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
]

# Representative pages covering EN/FR/AR, single/two-column, and real scans.
REPRESENTATIVE_PAGES: list[tuple[str, str, int, bool]] = [
    ("page_en_single_col", "eng", 3, False),
    ("page_en_two_col", "eng", 3, False),
    ("page_fr_single_col", "fra", 3, False),
    ("page_ar_single_col", "ara", 3, True),
    ("scan_phototest", "eng", 3, False),
    ("scan_eurotext", "eng", 3, False),
]

MULTIPAGE_SOURCE_IDS = ("scan_phototest", "page_en_single_col")

PRIMARY_FORMATS = ("txt", "tsv", "hocr", "alto", "pdf")
BOX_FORMATS = ("makebox", "wordstrbox", "lstmbox")
ALL_FORMATS = PRIMARY_FORMATS + BOX_FORMATS

FORMAT_EXT = {
    "txt": ".txt",
    "tsv": ".tsv",
    "hocr": ".hocr",
    "alto": ".xml",
    "pdf": ".pdf",
    "makebox": ".box",
    "wordstrbox": ".box",
    "lstmbox": ".box",
}

TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
    "left\ttop\twidth\theight\tconf\ttext"
)

ALTO_NS = "http://www.loc.gov/standards/alto/ns-v3#"

RE_HOCR_BBOX = re.compile(r"\bbbox\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\b")
RE_HOCR_XBBOXES = re.compile(r"\bx_bboxes\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\b")
RE_HOCR_WCONF = re.compile(r"\bx_wconf\s+([+-]?\d+(?:\.\d+)?)\b")
RE_HOCR_XCONF = re.compile(r"\bx_conf\s+([+-]?\d+(?:\.\d+)?)\b")
RE_HOCR_PPAGENO = re.compile(r"\bppageno\s+(\d+)\b")
RE_HOCR_FSIZE = re.compile(r"\bx_fsize\s+(-?\d+)\b")
RE_HOCR_FONT = re.compile(r"\bx_font\s+[^;]+")
RE_PDF_PAGES_FALLBACK = re.compile(rb"/Type\s*/Page\b(?![\s/]*s)")
RE_PDFINFO_PAGES = re.compile(r"^Pages:\s*(\d+)\s*$", re.MULTILINE)

BIDI_CONTROLS = str.maketrans(
    "",
    "",
    "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069",
)


# ---------------------------------------------------------------------------
# Exact Myers bit-parallel Levenshtein & text metrics
# ---------------------------------------------------------------------------


def levenshtein(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    """Exact Levenshtein edit distance using Myers' (1999) bit-parallel algorithm."""
    if seq_a == seq_b:
        return 0
    la = len(seq_a)
    lb = len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    start = 0
    limit = min(la, lb)
    while start < limit and seq_a[start] == seq_b[start]:
        start += 1
    end_a = la
    end_b = lb
    while end_a > start and end_b > start and seq_a[end_a - 1] == seq_b[end_b - 1]:
        end_a -= 1
        end_b -= 1

    a = seq_a[start:end_a]
    b = seq_b[start:end_b]
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) > len(b):
        a, b = b, a

    m = len(a)
    peq: dict[Any, int] = {}
    for i, item in enumerate(a):
        peq[item] = peq.get(item, 0) | (1 << i)

    mask = (1 << m) - 1
    pv = mask
    mv = 0
    score = m
    high_bit = 1 << (m - 1)

    for item in b:
        eq = peq.get(item, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) ^ pv) | eq) & mask
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv

    return score


def normalize_raw(text: str) -> str:
    """Normalize CRLF and strip form-feeds/surrounding whitespace for raw comparison."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "").strip()


def normalize_whitespace(text: str, strip_bidi: bool = True) -> str:
    """Collapse whitespace runs to single spaces (optionally stripping BiDi marks)."""
    cleaned = text.translate(BIDI_CONTROLS) if strip_bidi else text
    return " ".join(cleaned.replace("\x0c", " ").split())


def text_metrics(ref: str, hyp: str, strip_bidi: bool = True) -> dict[str, Any]:
    """Compute exact whitespace-normalized CER & WER alongside raw CER."""
    ref_norm = normalize_whitespace(ref, strip_bidi=strip_bidi)
    hyp_norm = normalize_whitespace(hyp, strip_bidi=strip_bidi)

    c_edits = levenshtein(ref_norm, hyp_norm)
    c_len = len(ref_norm)
    cer = (c_edits / c_len) if c_len > 0 else (0.0 if len(hyp_norm) == 0 else 1.0)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    w_edits = levenshtein(ref_words, hyp_words)
    w_len = len(ref_words)
    wer = (w_edits / w_len) if w_len > 0 else (0.0 if len(hyp_words) == 0 else 1.0)

    ref_raw = normalize_raw(ref.translate(BIDI_CONTROLS) if strip_bidi else ref)
    hyp_raw = normalize_raw(hyp.translate(BIDI_CONTROLS) if strip_bidi else hyp)
    raw_edits = levenshtein(ref_raw, hyp_raw)
    raw_len = len(ref_raw)
    raw_cer = (raw_edits / raw_len) if raw_len > 0 else (0.0 if len(hyp_raw) == 0 else 1.0)

    return {
        "char_edits": c_edits,
        "char_ref_len": c_len,
        "cer": cer,
        "word_edits": w_edits,
        "word_ref_len": w_len,
        "wer": wer,
        "exact_match": ref_norm == hyp_norm,
        "raw_char_edits": raw_edits,
        "raw_char_ref_len": raw_len,
        "raw_cer": raw_cer,
        "raw_exact_match": ref_raw == hyp_raw,
    }


def aggregate_text_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {
            "count": 0,
            "cer_micro": None,
            "cer_mean": None,
            "wer_micro": None,
            "wer_mean": None,
            "raw_cer_micro": None,
            "raw_cer_mean": None,
            "exact_matches": 0,
        }
    tot_c_edits = sum(m["char_edits"] for m in items)
    tot_c_len = sum(m["char_ref_len"] for m in items)
    tot_w_edits = sum(m["word_edits"] for m in items)
    tot_w_len = sum(m["word_ref_len"] for m in items)
    tot_r_edits = sum(m["raw_char_edits"] for m in items)
    tot_r_len = sum(m["raw_char_ref_len"] for m in items)
    return {
        "count": len(items),
        "cer_micro": (tot_c_edits / tot_c_len) if tot_c_len > 0 else 0.0,
        "cer_mean": statistics.fmean(m["cer"] for m in items),
        "wer_micro": (tot_w_edits / tot_w_len) if tot_w_len > 0 else 0.0,
        "wer_mean": statistics.fmean(m["wer"] for m in items),
        "raw_cer_micro": (tot_r_edits / tot_r_len) if tot_r_len > 0 else 0.0,
        "raw_cer_mean": statistics.fmean(m["raw_cer"] for m in items),
        "exact_matches": sum(1 for m in items if m["exact_match"]),
    }


# ---------------------------------------------------------------------------
# Subprocess measurement via os.wait4
# ---------------------------------------------------------------------------


def run_measured(
    cmd: list[str],
    stdin_bytes: bytes | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute `cmd` and measure wall-clock latency (ms) and peak RSS (KB via os.wait4)."""
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        in_f = tempfile.TemporaryFile() if stdin_bytes is not None else None
        try:
            if in_f is not None and stdin_bytes is not None:
                in_f.write(stdin_bytes)
                in_f.seek(0)
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                cmd,
                stdin=in_f if in_f is not None else subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                env=env,
            )
            _, status, rusage = os.wait4(proc.pid, 0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            proc.returncode = os.waitstatus_to_exitcode(status)
        finally:
            if in_f is not None:
                in_f.close()
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        return {
            "returncode": proc.returncode,
            "wall_ms": elapsed_ms,
            "maxrss_kb": int(rusage.ru_maxrss),
            "user_ms": rusage.ru_utime * 1000.0,
            "sys_ms": rusage.ru_stime * 1000.0,
            "stdout": stdout,
            "stderr": stderr,
        }


def run_measured_repeated(
    cmd: list[str],
    runs: int,
    stdin_bytes: bytes | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    times: list[float] = []
    rss_vals: list[int] = []
    last: dict[str, Any] = {}
    for _ in range(max(1, runs)):
        res = run_measured(cmd, stdin_bytes=stdin_bytes, env=env)
        last = res
        if res["returncode"] != 0:
            break
        times.append(res["wall_ms"])
        rss_vals.append(res["maxrss_kb"])
    return {
        "returncode": last.get("returncode", -1),
        "runs": len(times),
        "wall_ms_median": statistics.median(times) if times else None,
        "wall_ms_mean": statistics.fmean(times) if times else None,
        "wall_ms_samples": times,
        "maxrss_kb": max(rss_vals) if rss_vals else None,
        "stdout": last.get("stdout", ""),
        "stderr": last.get("stderr", ""),
    }


def strip_io_fields(perf: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in perf.items() if k not in ("stdout", "stderr")}


def aggregate_perf(perf_list: list[dict[str, Any]]) -> dict[str, Any]:
    medians = [p["wall_ms_median"] for p in perf_list if p.get("wall_ms_median") is not None]
    means = [p["wall_ms_mean"] for p in perf_list if p.get("wall_ms_mean") is not None]
    rss_vals = [p["maxrss_kb"] for p in perf_list if p.get("maxrss_kb") is not None]
    return {
        "count": len(medians),
        "wall_ms_median": statistics.median(medians) if medians else None,
        "wall_ms_mean": statistics.fmean(means) if means else None,
        "maxrss_kb_peak": max(rss_vals) if rss_vals else None,
        "maxrss_kb_median": int(statistics.median(rss_vals)) if rss_vals else None,
    }


# ---------------------------------------------------------------------------
# Pure-Python deterministic multi-page lossless Baseline TIFF 6.0 writer
# ---------------------------------------------------------------------------


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_pure_python(path: Path) -> tuple[int, int, int, int, int, bytes]:
    """Decode an 8-bit non-interlaced Grayscale/RGB/RGBA PNG using Python stdlib only.

    Returns `(width, height, samples_per_pixel, x_dpi, y_dpi, raw_pixels)`.
    RGBA inputs are flattened to RGB (3 samples per pixel).
    """
    data = path.read_bytes()
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = compression = filter_method = interlace = 0
    saw_ihdr = False
    x_dpi = 300
    y_dpi = 300
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from(">I4s", data, pos)
        chunk_start = pos + 8
        chunk_end = chunk_start + chunk_len
        if chunk_end + 4 > len(data):
            raise ValueError(f"{path}: truncated PNG chunk {chunk_type!r}")
        chunk_body = data[chunk_start:chunk_end]
        pos = chunk_end + 4

        if chunk_type == b"IHDR":
            if chunk_len != 13:
                raise ValueError(f"{path}: invalid IHDR length {chunk_len}")
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack(">IIBBBBB", chunk_body)
            )
            saw_ihdr = True
        elif chunk_type == b"pHYs" and chunk_len == 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_body)
            if unit == 1 and ppu_x > 0 and ppu_y > 0:
                x_dpi = max(1, int(round(ppu_x * 0.0254)))
                y_dpi = max(1, int(round(ppu_y * 0.0254)))
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_body)
        elif chunk_type == b"IEND":
            break

    if not saw_ihdr:
        raise ValueError(f"{path}: missing IHDR chunk")
    if bit_depth != 8 or compression != 0 or filter_method != 0 or interlace != 0:
        raise ValueError(
            f"{path}: unsupported PNG parameters "
            f"(bit_depth={bit_depth}, color_type={color_type}, interlace={interlace})"
        )
    bpp_map = {0: 1, 2: 3, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"{path}: unsupported PNG color_type={color_type}")
    bpp = bpp_map[color_type]

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * bpp
    expected_len = height * (1 + stride)
    if len(raw) != expected_len:
        raise ValueError(f"{path}: decompressed PNG length {len(raw)} != {expected_len}")

    out = bytearray(height * stride)
    prev_row = bytearray(stride)

    src_pos = 0
    for y in range(height):
        ftype = raw[src_pos]
        src_pos += 1
        row_slice = raw[src_pos : src_pos + stride]
        src_pos += stride
        cur = bytearray(stride)

        if ftype == 0:
            cur[:] = row_slice
        elif ftype == 1:
            for x in range(stride):
                left = cur[x - bpp] if x >= bpp else 0
                cur[x] = (row_slice[x] + left) & 0xFF
        elif ftype == 2:
            for x in range(stride):
                cur[x] = (row_slice[x] + prev_row[x]) & 0xFF
        elif ftype == 3:
            for x in range(stride):
                left = cur[x - bpp] if x >= bpp else 0
                up = prev_row[x]
                cur[x] = (row_slice[x] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(stride):
                left = cur[x - bpp] if x >= bpp else 0
                up = prev_row[x]
                up_left = prev_row[x - bpp] if x >= bpp else 0
                cur[x] = (row_slice[x] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"{path}: unknown PNG filter type {ftype} at row {y}")

        out[y * stride : (y + 1) * stride] = cur
        prev_row = cur

    if color_type == 6:
        # Strip alpha channel -> RGB (3 samples per pixel).
        rgb = bytearray(width * height * 3)
        dst = 0
        for i in range(0, len(out), 4):
            rgb[dst] = out[i]
            rgb[dst + 1] = out[i + 1]
            rgb[dst + 2] = out[i + 2]
            dst += 3
        return width, height, 3, x_dpi, y_dpi, bytes(rgb)

    return width, height, bpp, x_dpi, y_dpi, bytes(out)


def write_multipage_tiff(png_paths: list[Path], out_path: Path) -> dict[str, Any]:
    """Build a deterministic lossless multi-page Baseline TIFF 6.0 file from PNG pages.

    Uses pure Python (`zlib` + `struct`) with zero external dependencies when inputs
    are standard 8-bit PNGs, falling back to Pillow or `magick` if an exotic PNG
    encoding is supplied.
    """
    if not png_paths:
        raise ValueError("write_multipage_tiff requires at least one input image")

    try:
        decoded_pages = [_decode_png_pure_python(p) for p in png_paths]
    except ValueError:
        # Fallback for palette/interlaced/16-bit PNGs: Pillow, then ImageMagick.
        try:
            from PIL import Image  # type: ignore[import-not-found]

            imgs = [Image.open(p) for p in png_paths]
            try:
                imgs[0].save(
                    out_path,
                    format="TIFF",
                    compression="raw",
                    save_all=True,
                    append_images=imgs[1:],
                )
            finally:
                for im in imgs:
                    im.close()
            return {
                "generator": "pillow",
                "pages": len(png_paths),
                "size_bytes": out_path.stat().st_size,
            }
        except ImportError:
            magick = shutil.which("magick")
            if magick is None:
                raise
            subprocess.run(
                [magick, *[str(p) for p in png_paths], "-compress", "None", str(out_path)],
                check=True,
                capture_output=True,
            )
            return {
                "generator": "magick",
                "pages": len(png_paths),
                "size_bytes": out_path.stat().st_size,
            }

    # Assemble canonical little-endian ("II", version 42) multi-page Baseline TIFF 6.0.
    buf = bytearray()
    buf.extend(b"II")
    buf.extend(struct.pack("<H", 42))
    first_ifd_ptr_pos = len(buf)
    buf.extend(struct.pack("<I", 0))  # patched with offset of IFD 0

    prev_next_ifd_ptr_pos = first_ifd_ptr_pos
    page_summaries: list[dict[str, Any]] = []

    for width, height, spp, x_dpi, y_dpi, pixels in decoded_pages:
        photometric = 1 if spp == 1 else 2  # 1 = BlackIsZero, 2 = RGB

        # Pad to 4-byte alignment before writing external tag values and pixel strip.
        while len(buf) % 4 != 0:
            buf.append(0)

        xres_off = len(buf)
        buf.extend(struct.pack("<II", x_dpi, 1))
        yres_off = len(buf)
        buf.extend(struct.pack("<II", y_dpi, 1))

        bps_off = 0
        if spp == 3:
            bps_off = len(buf)
            buf.extend(struct.pack("<HHH", 8, 8, 8))
            while len(buf) % 4 != 0:
                buf.append(0)

        strip_off = len(buf)
        buf.extend(pixels)
        while len(buf) % 4 != 0:
            buf.append(0)

        ifd_off = len(buf)
        struct.pack_into("<I", buf, prev_next_ifd_ptr_pos, ifd_off)

        # Tags strictly sorted in ascending tag ID order (TIFF 6.0 requirement).
        # Format: (tag, field_type, count, value_or_offset)
        # Types: 3 = SHORT, 4 = LONG, 5 = RATIONAL
        entries: list[tuple[int, int, int, int]] = [
            (256, 4, 1, width),  # ImageWidth
            (257, 4, 1, height),  # ImageLength
            (258, 3, spp, 8 if spp == 1 else bps_off),  # BitsPerSample
            (259, 3, 1, 1),  # Compression = 1 (Uncompressed)
            (262, 3, 1, photometric),  # PhotometricInterpretation
            (273, 4, 1, strip_off),  # StripOffsets
            (277, 3, 1, spp),  # SamplesPerPixel
            (278, 4, 1, height),  # RowsPerStrip
            (279, 4, 1, len(pixels)),  # StripByteCounts
            (282, 5, 1, xres_off),  # XResolution
            (283, 5, 1, yres_off),  # YResolution
            (296, 3, 1, 2),  # ResolutionUnit = 2 (Inch)
        ]

        buf.extend(struct.pack("<H", len(entries)))
        for tag, ftype, count, val in entries:
            if ftype == 3 and count == 1:
                buf.extend(struct.pack("<HHIHH", tag, ftype, count, val, 0))
            else:
                buf.extend(struct.pack("<HHII", tag, ftype, count, val))

        prev_next_ifd_ptr_pos = len(buf)
        buf.extend(struct.pack("<I", 0))  # NextIFDOffset (0 for final page)

        page_summaries.append(
            {"width": width, "height": height, "samples_per_pixel": spp, "dpi": x_dpi}
        )

    out_path.write_bytes(bytes(buf))
    return {
        "generator": "pure_python_tiff6",
        "pages": len(decoded_pages),
        "size_bytes": len(buf),
        "page_specs": page_summaries,
    }


# ---------------------------------------------------------------------------
# Path discovery & merged tessdata directory
# ---------------------------------------------------------------------------


def discover_common_repo_root() -> Path | None:
    try:
        common_git = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if common_git:
            return (ROOT / common_git).resolve().parent
    except (subprocess.CalledProcessError, OSError):
        pass
    return None


def default_pages_dir() -> Path:
    local = ROOT / "testdata" / "generated" / "pages"
    if local.is_dir():
        return local
    common_root = discover_common_repo_root()
    if common_root is not None:
        cand = common_root / "testdata" / "generated" / "pages"
        if cand.is_dir():
            return cand
    return local


def discover_common_tessdata_dirs() -> list[Path]:
    dirs: list[Path] = []
    common_root = discover_common_repo_root()
    if common_root is not None:
        cand = common_root / "testdata" / "tessdata"
        if cand.is_dir():
            dirs.append(cand)
    return dirs


def parse_traineddata_overrides(items: list[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for item in items:
        if "=" in item:
            lang, raw_path = item.split("=", 1)
            overrides[lang.strip()] = Path(raw_path).resolve()
        else:
            p = Path(item).resolve()
            overrides[p.stem] = p
    return overrides


def resolve_traineddata(
    lang: str, overrides: dict[str, Path], search_dirs: list[Path]
) -> Path | None:
    if lang in overrides:
        p = overrides[lang]
        return p if p.is_file() else None
    for d in search_dirs:
        cand = d / f"{lang}.traineddata"
        if cand.is_file():
            return cand.resolve()
    return None


def populate_merged_tessdata_dir(
    merged_dir: Path,
    langs: set[str],
    overrides: dict[str, Path],
    search_dirs: list[Path],
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Populate `merged_dir` with symlinks to resolved `<lang>.traineddata`, `osd.traineddata`,
    plus `pdf.ttf`, `configs/`, and `tessconfigs/` so C++ Tesseract output renderers work
    cleanly from a single `--tessdata-dir`."""
    resolved_models: dict[str, Path] = {}
    for name in sorted(langs | {"osd"}):
        p = resolve_traineddata(name, overrides, search_dirs)
        if p is not None:
            link_path = merged_dir / f"{name}.traineddata"
            if not link_path.exists():
                link_path.symlink_to(p)
            resolved_models[name] = p

    resolved_assets: dict[str, Path] = {}
    for asset_name, is_dir in (("pdf.ttf", False), ("configs", True), ("tessconfigs", True)):
        for d in search_dirs:
            cand = d / asset_name
            if (cand.is_dir() if is_dir else cand.is_file()):
                link_path = merged_dir / asset_name
                if not link_path.exists():
                    link_path.symlink_to(cand.resolve())
                resolved_assets[asset_name] = cand.resolve()
                break

    return resolved_models, resolved_assets


def detect_external_tools() -> dict[str, str | None]:
    return {
        "qpdf": shutil.which("qpdf"),
        "pdftotext": shutil.which("pdftotext"),
        "pdfinfo": shutil.which("pdfinfo"),
    }


# ---------------------------------------------------------------------------
# Format-specific structural & content validators
# ---------------------------------------------------------------------------


def _parse_int(raw: str) -> int | None:
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_finite_float(raw: str) -> float | None:
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def validate_txt(
    path: Path,
    expected_pages: int = 1,
    truth: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": "txt",
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
            "text": "",
        }

    size_bytes = path.stat().st_size
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return {
            "format": "txt",
            "valid": False,
            "errors": [f"invalid UTF-8: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
            "text": "",
        }

    norm = normalize_whitespace(content)
    if not norm:
        errors.append("txt output is empty after whitespace normalization")

    ff_count = content.count("\x0c")
    page_segments = [seg for seg in content.split("\x0c") if normalize_whitespace(seg)]
    if expected_pages > 1:
        if ff_count < expected_pages - 1:
            errors.append(
                f"expected at least {expected_pages - 1} form-feed page separator(s), found {ff_count}"
            )
        if len(page_segments) < expected_pages:
            errors.append(
                f"expected {expected_pages} non-empty page segment(s), found {len(page_segments)}"
            )

    res: dict[str, Any] = {
        "format": "txt",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": {
            "char_count": len(norm),
            "word_count": len(norm.split()),
            "line_count": len([ln for ln in content.splitlines() if ln.strip()]),
            "form_feed_count": ff_count,
            "non_empty_page_segments": len(page_segments),
        },
        "text": normalize_raw(content),
    }
    if truth is not None:
        res["vs_truth"] = text_metrics(truth, content)
    return res


def validate_tsv(
    path: Path,
    expected_pages: int = 1,
    ref_txt: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": "tsv",
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
        }

    size_bytes = path.stat().st_size
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return {
            "format": "tsv",
            "valid": False,
            "errors": [f"invalid UTF-8: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    lines = content.splitlines()
    if not lines:
        errors.append("tsv file is empty")
        return {
            "format": "tsv",
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "size_bytes": size_bytes,
            "stats": {},
        }

    if lines[0] != TSV_HEADER:
        errors.append(f"invalid TSV header: got {lines[0]!r}")

    level_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    page_nums_seen: set[int] = set()
    page_nonblank_words: dict[int, int] = {}
    words_extracted: list[str] = []
    blank_word_rows = 0
    row_count = 0

    for lineno, row in enumerate(lines[1:], start=2):
        if row == "":
            continue
        row_count += 1
        cols = row.split("\t")
        if len(cols) != 12:
            if len(errors) < 10:
                errors.append(f"line {lineno}: expected 12 TSV columns, got {len(cols)}")
            continue

        nums = [_parse_int(c) for c in cols[:10]]
        if any(v is None for v in nums):
            if len(errors) < 10:
                errors.append(f"line {lineno}: non-integer numeric column in {cols[:10]!r}")
            continue

        level, page_num, block_num, par_num, line_num, word_num, left, top, width, height = (
            nums  # type: ignore[misc]
        )
        conf = _parse_finite_float(cols[10])
        text_col = cols[11]

        if level not in (1, 2, 3, 4, 5):
            if len(errors) < 10:
                errors.append(f"line {lineno}: invalid level {level}")
            continue
        if page_num < 1:
            if len(errors) < 10:
                errors.append(f"line {lineno}: invalid page_num {page_num}")
        if block_num < 0 or par_num < 0 or line_num < 0 or word_num < 0:
            if len(errors) < 10:
                errors.append(f"line {lineno}: negative hierarchy index")
        if width < 0 or height < 0:
            if len(errors) < 10:
                errors.append(f"line {lineno}: negative dimensions width={width} height={height}")
        if level == 1 and (width <= 0 or height <= 0):
            if len(errors) < 10:
                errors.append(f"line {lineno}: page row has non-positive size {width}x{height}")

        if conf is None:
            if len(errors) < 10:
                errors.append(f"line {lineno}: non-numeric conf {cols[10]!r}")
        elif level < 5 and conf != -1.0:
            if len(errors) < 10:
                errors.append(f"line {lineno}: expected conf -1 for level {level}, got {conf}")
        elif level == 5 and not (-1.0 <= conf <= 100.0):
            if len(errors) < 10:
                errors.append(f"line {lineno}: level 5 conf {conf} out of [-1, 100]")

        level_counts[level] += 1
        page_nums_seen.add(page_num)
        if level == 5:
            if text_col.strip():
                words_extracted.append(text_col)
                page_nonblank_words[page_num] = page_nonblank_words.get(page_num, 0) + 1
            else:
                blank_word_rows += 1

    if row_count == 0:
        errors.append("tsv has no data rows")

    expected_page_set = set(range(1, expected_pages + 1))
    if page_nums_seen != expected_page_set:
        errors.append(
            f"tsv page_num set {sorted(page_nums_seen)} != expected {sorted(expected_page_set)}"
        )
    for lvl in (1, 2, 3, 4, 5):
        if level_counts[lvl] == 0:
            errors.append(f"tsv missing rows at level {lvl}")
    for pno in sorted(expected_page_set):
        if page_nonblank_words.get(pno, 0) == 0:
            errors.append(f"tsv page {pno} has zero non-blank words")

    extracted_joined = " ".join(words_extracted)
    text_matches_txt: bool | None = None
    vs_txt: dict[str, Any] | None = None
    if ref_txt is not None:
        vs_txt = text_metrics(ref_txt, extracted_joined)
        text_matches_txt = vs_txt["exact_match"]
        if not text_matches_txt:
            errors.append(
                f"tsv extracted word text differs from txt (CER={vs_txt['cer']:.4f}, "
                f"edits={vs_txt['char_edits']})"
            )

    res: dict[str, Any] = {
        "format": "tsv",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": {
            "data_rows": row_count,
            "page_nums": sorted(page_nums_seen),
            "pages": level_counts[1],
            "blocks": level_counts[2],
            "paragraphs": level_counts[3],
            "lines": level_counts[4],
            "words": len(words_extracted),
            "blank_word_rows": blank_word_rows,
            "text_matches_txt": text_matches_txt,
        },
    }
    if vs_txt is not None:
        res["vs_txt"] = vs_txt
    return res


def _check_hocr_bbox(title: str, require_positive: bool = False) -> str | None:
    m = RE_HOCR_BBOX.search(title)
    if not m:
        return f"missing bbox in title {title!r}"
    x0, y0, x1, y1 = (int(m.group(i)) for i in range(1, 5))
    if require_positive:
        if x1 <= x0 or y1 <= y0:
            return f"non-positive bbox ({x0} {y0} {x1} {y1})"
    else:
        if x1 < x0 or y1 < y0:
            return f"inverted bbox ({x0} {y0} {x1} {y1})"
    return None


def validate_hocr(
    path: Path,
    expected_pages: int = 1,
    ref_txt: str | None = None,
    expect_rtl: bool = False,
    expect_font_info: bool = False,
    expect_char_boxes: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": "hocr",
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
        }

    size_bytes = path.stat().st_size
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return {
            "format": "hocr",
            "valid": False,
            "errors": [f"invalid UTF-8: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        return {
            "format": "hocr",
            "valid": False,
            "errors": [f"malformed hOCR XML: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    pages: list[ET.Element] = []
    careas: list[ET.Element] = []
    pars: list[ET.Element] = []
    lines_el: list[ET.Element] = []
    words_el: list[ET.Element] = []
    cinfo_el: list[ET.Element] = []
    capabilities = ""

    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "meta" and el.attrib.get("name") == "ocr-capabilities":
            capabilities = el.attrib.get("content", "")
        classes = set(el.attrib.get("class", "").split())
        if "ocr_page" in classes:
            pages.append(el)
        if "ocr_carea" in classes:
            careas.append(el)
        if "ocr_par" in classes:
            pars.append(el)
        if "ocr_line" in classes:
            lines_el.append(el)
        if "ocrx_word" in classes:
            words_el.append(el)
        if "ocrx_cinfo" in classes:
            cinfo_el.append(el)

    for cname, elems in (
        ("ocr_page", pages),
        ("ocr_carea", careas),
        ("ocr_par", pars),
        ("ocr_line", lines_el),
        ("ocrx_word", words_el),
    ):
        if not elems:
            errors.append(f"hOCR missing required class '{cname}'")

    page_ids = [el.attrib.get("id", "") for el in pages]
    expected_page_ids = [f"page_{i}" for i in range(1, expected_pages + 1)]
    if len(pages) != expected_pages:
        errors.append(f"hOCR page count {len(pages)} != expected {expected_pages}")
    elif page_ids != expected_page_ids:
        errors.append(f"hOCR page IDs {page_ids} != expected {expected_page_ids}")

    for idx, el in enumerate(pages):
        title = el.attrib.get("title", "")
        err = _check_hocr_bbox(title, require_positive=True)
        if err and len(errors) < 10:
            errors.append(f"ocr_page[{idx}]: {err}")
        m_pno = RE_HOCR_PPAGENO.search(title)
        if m_pno and int(m_pno.group(1)) != idx and len(errors) < 10:
            errors.append(f"ocr_page[{idx}]: ppageno {m_pno.group(1)} != {idx}")

    for cname, elems in (
        ("ocr_carea", careas),
        ("ocr_par", pars),
        ("ocr_line", lines_el),
        ("ocrx_word", words_el),
    ):
        for idx, el in enumerate(elems):
            err = _check_hocr_bbox(el.attrib.get("title", ""), require_positive=False)
            if err and len(errors) < 10:
                errors.append(f"{cname}[{idx}]: {err}")

    font_info_words = 0
    words_extracted: list[str] = []
    for idx, el in enumerate(words_el):
        title = el.attrib.get("title", "")
        m_wc = RE_HOCR_WCONF.search(title)
        if m_wc:
            wconf = float(m_wc.group(1))
            if not (0.0 <= wconf <= 100.0) and len(errors) < 10:
                errors.append(f"ocrx_word[{idx}]: x_wconf {wconf} out of [0, 100]")
        if RE_HOCR_FSIZE.search(title) or RE_HOCR_FONT.search(title):
            font_info_words += 1
        child_cinfos = [
            child
            for child in el.iter()
            if child is not el and "ocrx_cinfo" in child.attrib.get("class", "").split()
        ]
        if child_cinfos:
            wtext = "".join("".join(c.itertext()) for c in child_cinfos).strip()
        else:
            wtext = "".join(el.itertext()).strip()
        if wtext:
            words_extracted.append(wtext)

    rtl_pars = sum(1 for el in pars if el.attrib.get("dir", "").lower() == "rtl")
    if expect_rtl and rtl_pars == 0:
        errors.append("expected dir='rtl' on Arabic ocr_par elements, found 0")

    if expect_font_info:
        cap_tokens = set(capabilities.split())
        if not ({"ocrp_font", "ocrp_fsize"} & cap_tokens):
            errors.append(
                f"hocr_font_info=1: ocr-capabilities missing ocrp_font/ocrp_fsize ({capabilities!r})"
            )
        if font_info_words == 0:
            errors.append("hocr_font_info=1: no ocrx_word carries x_fsize or x_font")

    if expect_char_boxes:
        if not cinfo_el:
            errors.append("hocr_char_boxes=1: no ocrx_cinfo spans found")
        else:
            for idx, el in enumerate(cinfo_el):
                title = el.attrib.get("title", "")
                m_xb = RE_HOCR_XBBOXES.search(title)
                if not m_xb:
                    if len(errors) < 10:
                        errors.append(f"ocrx_cinfo[{idx}]: missing x_bboxes in title {title!r}")
                else:
                    x0, y0, x1, y1 = (int(m_xb.group(i)) for i in range(1, 5))
                    if (x1 < x0 or y1 < y0) and len(errors) < 10:
                        errors.append(f"ocrx_cinfo[{idx}]: inverted x_bboxes ({x0} {y0} {x1} {y1})")
                m_xc = RE_HOCR_XCONF.search(title)
                if m_xc:
                    xc = float(m_xc.group(1))
                    if not (0.0 <= xc <= 100.0) and len(errors) < 10:
                        errors.append(f"ocrx_cinfo[{idx}]: x_conf {xc} out of [0, 100]")

    extracted_joined = " ".join(words_extracted)
    text_matches_txt: bool | None = None
    vs_txt: dict[str, Any] | None = None
    if ref_txt is not None:
        vs_txt = text_metrics(ref_txt, extracted_joined)
        text_matches_txt = vs_txt["exact_match"]
        if not text_matches_txt:
            errors.append(
                f"hOCR extracted word text differs from txt (CER={vs_txt['cer']:.4f}, "
                f"edits={vs_txt['char_edits']})"
            )

    res: dict[str, Any] = {
        "format": "hocr",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": {
            "pages": len(pages),
            "page_ids": page_ids,
            "careas": len(careas),
            "paragraphs": len(pars),
            "rtl_paragraphs": rtl_pars,
            "lines": len(lines_el),
            "words": len(words_el),
            "cinfo_count": len(cinfo_el),
            "font_info_words": font_info_words,
            "text_matches_txt": text_matches_txt,
        },
    }
    if vs_txt is not None:
        res["vs_txt"] = vs_txt
    return res


def validate_alto(
    path: Path,
    expected_pages: int = 1,
    ref_txt: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": "alto",
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
        }

    size_bytes = path.stat().st_size
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return {
            "format": "alto",
            "valid": False,
            "errors": [f"invalid UTF-8: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        return {
            "format": "alto",
            "valid": False,
            "errors": [f"malformed ALTO XML: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    expected_root = f"{{{ALTO_NS}}}alto"
    if root.tag != expected_root:
        errors.append(f"unexpected ALTO root tag {root.tag!r} (expected {expected_root!r})")

    ns = {"a": ALTO_NS}
    layouts = root.findall("a:Layout", ns)
    pages = root.findall(".//a:Layout/a:Page", ns)
    print_spaces = root.findall(".//a:Page/a:PrintSpace", ns)
    composed_blocks = root.findall(".//a:ComposedBlock", ns)
    text_blocks = root.findall(".//a:TextBlock", ns)
    text_lines = root.findall(".//a:TextLine", ns)
    strings = root.findall(".//a:String", ns)
    spaces = root.findall(".//a:SP", ns)

    for name, elems in (
        ("Layout", layouts),
        ("Page", pages),
        ("PrintSpace", print_spaces),
        ("TextBlock", text_blocks),
        ("TextLine", text_lines),
        ("String", strings),
    ):
        if not elems:
            errors.append(f"ALTO missing required <{name}> element(s)")

    page_ids = [el.attrib.get("ID", "") for el in pages]
    phys_nrs = [el.attrib.get("PHYSICAL_IMG_NR", "") for el in pages]
    if len(pages) != expected_pages:
        errors.append(f"ALTO page count {len(pages)} != expected {expected_pages}")
    else:
        expected_ids_0 = [f"page_{i}" for i in range(expected_pages)]
        expected_ids_1 = [f"page_{i}" for i in range(1, expected_pages + 1)]
        if page_ids not in (expected_ids_0, expected_ids_1):
            errors.append(
                f"ALTO page IDs {page_ids} != expected {expected_ids_0} (or {expected_ids_1})"
            )
        expected_phys_0 = [str(i) for i in range(expected_pages)]
        expected_phys_1 = [str(i) for i in range(1, expected_pages + 1)]
        if phys_nrs not in (expected_phys_0, expected_phys_1):
            errors.append(
                f"ALTO PHYSICAL_IMG_NR {phys_nrs} != expected {expected_phys_0} (or {expected_phys_1})"
            )

    for idx, el in enumerate(pages):
        w = _parse_int(el.attrib.get("WIDTH", ""))
        h = _parse_int(el.attrib.get("HEIGHT", ""))
        if (w is None or h is None or w <= 0 or h <= 0) and len(errors) < 10:
            errors.append(
                f"ALTO Page[{idx}] invalid dimensions WIDTH={el.attrib.get('WIDTH')!r} "
                f"HEIGHT={el.attrib.get('HEIGHT')!r}"
            )

    for name, elems in (
        ("PrintSpace", print_spaces),
        ("ComposedBlock", composed_blocks),
        ("TextBlock", text_blocks),
        ("TextLine", text_lines),
        ("String", strings),
    ):
        for idx, el in enumerate(elems):
            coords = [_parse_int(el.attrib.get(k, "")) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")]
            if any(v is None for v in coords):
                if len(errors) < 10:
                    errors.append(f"ALTO {name}[{idx}] missing/non-integer box attribute")
            elif coords[2] < 0 or coords[3] < 0:  # type: ignore[operator]
                if len(errors) < 10:
                    errors.append(
                        f"ALTO {name}[{idx}] negative size WIDTH={coords[2]} HEIGHT={coords[3]}"
                    )

    for idx, el in enumerate(spaces):
        sp_vals = [_parse_int(el.attrib.get(k, "")) for k in ("HPOS", "VPOS", "WIDTH")]
        if any(v is None for v in sp_vals) and len(errors) < 10:
            errors.append(f"ALTO SP[{idx}] missing/non-integer attribute")

    wc_vals: list[float] = []
    words_extracted: list[str] = []
    for idx, el in enumerate(strings):
        if "CONTENT" not in el.attrib:
            if len(errors) < 10:
                errors.append(f"ALTO String[{idx}] missing CONTENT attribute")
        else:
            c = el.attrib["CONTENT"].strip()
            if c:
                words_extracted.append(c)
        wc = _parse_finite_float(el.attrib.get("WC", ""))
        if wc is None:
            if len(errors) < 10:
                errors.append(f"ALTO String[{idx}] missing/non-numeric WC={el.attrib.get('WC')!r}")
        elif not (0.0 <= wc <= 1.0):
            if len(errors) < 10:
                errors.append(f"ALTO String[{idx}] WC={wc} out of [0, 1]")
        else:
            wc_vals.append(wc)

    extracted_joined = " ".join(words_extracted)
    text_matches_txt: bool | None = None
    vs_txt: dict[str, Any] | None = None
    if ref_txt is not None:
        vs_txt = text_metrics(ref_txt, extracted_joined)
        text_matches_txt = vs_txt["exact_match"]
        if not text_matches_txt:
            errors.append(
                f"ALTO extracted String[@CONTENT] differs from txt (CER={vs_txt['cer']:.4f}, "
                f"edits={vs_txt['char_edits']})"
            )

    res: dict[str, Any] = {
        "format": "alto",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": {
            "pages": len(pages),
            "page_ids": page_ids,
            "physical_img_nrs": phys_nrs,
            "print_spaces": len(print_spaces),
            "composed_blocks": len(composed_blocks),
            "text_blocks": len(text_blocks),
            "lines": len(text_lines),
            "strings": len(strings),
            "spaces": len(spaces),
            "wc_min": min(wc_vals) if wc_vals else None,
            "wc_max": max(wc_vals) if wc_vals else None,
            "text_matches_txt": text_matches_txt,
        },
    }
    if vs_txt is not None:
        res["vs_txt"] = vs_txt
    return res


def validate_pdf(
    path: Path,
    expected_pages: int,
    tools: dict[str, str | None],
    rtl: bool = False,
    text_only: bool = False,
    ref_txt: str | None = None,
    truth: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": "pdf",
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
            "extracted_text": "",
        }

    raw = path.read_bytes()
    size_bytes = len(raw)
    if size_bytes == 0:
        errors.append("PDF file is empty")
    if not raw.startswith(b"%PDF-"):
        errors.append("PDF missing '%PDF-' header")
    if not raw.rstrip().endswith(b"%%EOF"):
        errors.append("PDF missing '%%EOF' trailer")

    has_image = b"/Subtype /Image" in raw
    if text_only and has_image:
        errors.append("textonly_pdf=1 PDF unexpectedly contains '/Subtype /Image' XObject")

    qpdf_bin = tools.get("qpdf")
    qpdf_rc: int | None = None
    qpdf_msg = ""
    page_count: int | None = None

    if qpdf_bin:
        rq = subprocess.run([qpdf_bin, "--check", str(path)], capture_output=True, text=True)
        qpdf_rc = rq.returncode
        qpdf_msg = (rq.stdout + "\n" + rq.stderr).strip()
        if qpdf_rc != 0:
            errors.append(f"qpdf --check failed (exit {qpdf_rc}): {qpdf_msg[:240]}")

        rn = subprocess.run([qpdf_bin, "--show-npages", str(path)], capture_output=True, text=True)
        if rn.returncode == 0:
            page_count = _parse_int(rn.stdout.strip())
        else:
            errors.append(f"qpdf --show-npages failed (exit {rn.returncode})")
    else:
        warnings.append("qpdf not installed; verified %PDF-/%%EOF header/trailer only")

    if page_count is None and tools.get("pdfinfo"):
        ri = subprocess.run(
            [tools["pdfinfo"], str(path)],  # type: ignore[list-item]
            capture_output=True,
            text=True,
        )
        if ri.returncode == 0:
            m_pg = RE_PDFINFO_PAGES.search(ri.stdout)
            if m_pg:
                page_count = int(m_pg.group(1))
    if page_count is None:
        page_count = len(RE_PDF_PAGES_FALLBACK.findall(raw))

    if page_count != expected_pages:
        errors.append(f"PDF page count {page_count} != expected {expected_pages}")

    pdftotext_bin = tools.get("pdftotext")
    extracted_text = ""
    pdftotext_mode: str | None = None
    vs_truth: dict[str, Any] | None = None
    vs_txt: dict[str, Any] | None = None

    if pdftotext_bin:
        # Use `-raw` for LTR pages to preserve exact content-stream column reading order;
        # use default mode for RTL Arabic so poppler joins positioned Arabic glyphs into words.
        p2t_cmd = [pdftotext_bin, "-raw", str(path), "-"] if not rtl else [pdftotext_bin, str(path), "-"]
        pdftotext_mode = "raw" if not rtl else "default"
        rp = subprocess.run(p2t_cmd, capture_output=True, text=True)
        if rp.returncode != 0:
            errors.append(f"pdftotext exited {rp.returncode}: {rp.stderr.strip()[:200]}")
        else:
            extracted_text = rp.stdout
            if not normalize_whitespace(extracted_text):
                errors.append("pdftotext extracted empty text from PDF")
            else:
                if truth is not None:
                    vs_truth = text_metrics(truth, extracted_text)
                if ref_txt is not None:
                    vs_txt = text_metrics(ref_txt, extracted_text)
                    if not rtl and vs_txt["cer"] > 0.05:
                        errors.append(
                            f"PDF extracted text diverges from txt (CER={vs_txt['cer']:.4f})"
                        )
    else:
        warnings.append("pdftotext not installed; skipped PDF text layer extraction")

    norm_ext = normalize_whitespace(extracted_text)
    res: dict[str, Any] = {
        "format": "pdf",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": {
            "page_count": page_count,
            "has_embedded_image": has_image,
            "qpdf_available": qpdf_bin is not None,
            "qpdf_returncode": qpdf_rc,
            "pdftotext_available": pdftotext_bin is not None,
            "pdftotext_mode": pdftotext_mode,
            "extracted_char_count": len(norm_ext),
            "extracted_word_count": len(norm_ext.split()),
        },
        "extracted_text": normalize_raw(extracted_text),
    }
    if vs_truth is not None:
        res["vs_truth"] = vs_truth
    if vs_txt is not None:
        res["vs_txt"] = vs_txt
    return res


def validate_box(
    path: Path,
    box_format: str,
    expected_pages: int = 1,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file():
        return {
            "format": box_format,
            "valid": False,
            "errors": [f"missing output file: {path.name}"],
            "warnings": [],
            "size_bytes": 0,
            "stats": {},
        }

    size_bytes = path.stat().st_size
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return {
            "format": box_format,
            "valid": False,
            "errors": [f"invalid UTF-8: {exc}"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {},
        }

    lines = content.splitlines()
    if not lines:
        return {
            "format": box_format,
            "valid": False,
            "errors": [f"{box_format} .box file is empty"],
            "warnings": [],
            "size_bytes": size_bytes,
            "stats": {"line_count": 0},
        }

    pages_seen: set[int] = set()
    per_page_counts: dict[int, int] = {}
    wordstr_lines = 0
    tab_lines = 0
    space_lines = 0

    for lineno, line in enumerate(lines, start=1):
        if box_format == "wordstrbox":
            if line.startswith("WordStr "):
                if " #" not in line:
                    if len(errors) < 10:
                        errors.append(f"line {lineno}: WordStr row missing ' #' text payload")
                    continue
                prefix = line.split(" #", 1)[0]
                parts = prefix.split(" ")
                if len(parts) != 6 or parts[0] != "WordStr":
                    if len(errors) < 10:
                        errors.append(f"line {lineno}: malformed WordStr prefix {prefix!r}")
                    continue
                nums = [_parse_int(tok) for tok in parts[1:]]
                if any(v is None for v in nums):
                    if len(errors) < 10:
                        errors.append(f"line {lineno}: non-integer coords in {prefix!r}")
                    continue
                x1, y1, x2, y2, pg = nums  # type: ignore[misc]
                if (x2 < x1 or y2 < y1) and len(errors) < 10:
                    errors.append(f"line {lineno}: inverted box ({x1} {y1} {x2} {y2})")
                if not (0 <= pg < expected_pages) and len(errors) < 10:
                    errors.append(f"line {lineno}: page {pg} out of [0, {expected_pages - 1}]")
                wordstr_lines += 1
                pages_seen.add(pg)
                per_page_counts[pg] = per_page_counts.get(pg, 0) + 1
            elif line.startswith("\t "):
                parts = line[2:].split(" ")
                if len(parts) != 5:
                    if len(errors) < 10:
                        errors.append(f"line {lineno}: malformed tab row {line!r}")
                    continue
                nums = [_parse_int(tok) for tok in parts]
                if any(v is None for v in nums):
                    if len(errors) < 10:
                        errors.append(f"line {lineno}: non-integer coords in tab row {line!r}")
                    continue
                x1, y1, x2, y2, pg = nums  # type: ignore[misc]
                if (x2 < x1 or y2 < y1) and len(errors) < 10:
                    errors.append(f"line {lineno}: inverted tab box ({x1} {y1} {x2} {y2})")
                if not (0 <= pg < expected_pages) and len(errors) < 10:
                    errors.append(f"line {lineno}: tab page {pg} out of [0, {expected_pages - 1}]")
                tab_lines += 1
                pages_seen.add(pg)
            else:
                if len(errors) < 10:
                    errors.append(f"line {lineno}: unexpected wordstrbox line {line[:60]!r}")
        else:
            # `makebox` and `lstmbox`: `<symbol> x1 y1 x2 y2 page` (rsplit handles space/tab symbols).
            parts = line.rsplit(" ", 5)
            if len(parts) != 6:
                if len(errors) < 10:
                    errors.append(f"line {lineno}: expected 6 space-separated fields, got {line!r}")
                continue
            sym = parts[0]
            if not sym:
                if len(errors) < 10:
                    errors.append(f"line {lineno}: empty symbol")
                continue
            if box_format == "makebox" and " " in sym:
                if len(errors) < 10:
                    errors.append(f"line {lineno}: makebox symbol contains space {sym!r}")
            nums = [_parse_int(tok) for tok in parts[1:]]
            if any(v is None for v in nums):
                if len(errors) < 10:
                    errors.append(f"line {lineno}: non-integer box coordinates {parts[1:]!r}")
                continue
            x1, y1, x2, y2, pg = nums  # type: ignore[misc]
            if (x2 < x1 or y2 < y1) and len(errors) < 10:
                errors.append(f"line {lineno}: inverted box ({x1} {y1} {x2} {y2})")
            if not (0 <= pg < expected_pages) and len(errors) < 10:
                errors.append(f"line {lineno}: page {pg} out of [0, {expected_pages - 1}]")
            if sym == "\t":
                tab_lines += 1
            elif sym == " ":
                space_lines += 1
            pages_seen.add(pg)
            per_page_counts[pg] = per_page_counts.get(pg, 0) + 1

    expected_page_set = set(range(expected_pages))
    if pages_seen != expected_page_set:
        errors.append(
            f"{box_format} page set {sorted(pages_seen)} != expected {sorted(expected_page_set)}"
        )

    if box_format == "wordstrbox":
        if wordstr_lines == 0:
            errors.append("wordstrbox has 0 WordStr lines")
        if tab_lines != wordstr_lines:
            errors.append(f"wordstrbox tab count ({tab_lines}) != WordStr count ({wordstr_lines})")
    elif box_format == "lstmbox":
        if tab_lines < expected_pages:
            errors.append(
                f"lstmbox expected at least {expected_pages} EOL tab row(s), found {tab_lines}"
            )

    stats: dict[str, Any] = {
        "line_count": len(lines),
        "pages_seen": sorted(pages_seen),
        "per_page_counts": {str(k): v for k, v in sorted(per_page_counts.items())},
    }
    if box_format == "wordstrbox":
        stats["wordstr_lines"] = wordstr_lines
        stats["tab_lines"] = tab_lines
    elif box_format == "lstmbox":
        stats["tab_lines"] = tab_lines
        stats["space_lines"] = space_lines

    return {
        "format": box_format,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size_bytes": size_bytes,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Engine execution & comparison helpers
# ---------------------------------------------------------------------------


def build_base_cmd(
    binary: str,
    input_arg: str,
    output_arg: str,
    tessdata_dir: Path,
    lang: str,
    psm: int,
    extra_args: list[str] | None = None,
) -> list[str]:
    cmd = [
        binary,
        input_arg,
        output_arg,
        "--tessdata-dir",
        str(tessdata_dir),
        "-l",
        lang,
        "--oem",
        "1",
        "--psm",
        str(psm),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_all_formats_for_input(
    binary: str,
    input_path: Path,
    work_dir: Path,
    prefix: str,
    tessdata_dir: Path,
    lang: str,
    psm: int,
    expected_pages: int,
    rtl: bool,
    truth: str | None,
    tools: dict[str, str | None],
    runs: int,
) -> dict[str, Any]:
    """Run primary multi-format invocation (`txt tsv hocr alto pdf`) plus the three
    `.box` formats (`makebox`, `wordstrbox`, `lstmbox`) and validate every output."""
    errors: list[str] = []
    formats_out: dict[str, Any] = {}

    out_base = work_dir / f"{prefix}_multi"
    multi_cmd = build_base_cmd(
        binary,
        str(input_path),
        str(out_base),
        tessdata_dir,
        lang,
        psm,
        list(PRIMARY_FORMATS),
    )
    multi_perf = run_measured_repeated(multi_cmd, runs=runs)
    if multi_perf["returncode"] != 0:
        errors.append(
            f"multi-format run exited {multi_perf['returncode']}: {multi_perf['stderr'].strip()[:200]}"
        )

    txt_res = validate_txt(
        out_base.with_suffix(".txt"),
        expected_pages=expected_pages,
        truth=truth,
    )
    formats_out["txt"] = txt_res
    ref_txt = txt_res["text"] if txt_res["valid"] else None

    formats_out["tsv"] = validate_tsv(
        out_base.with_suffix(".tsv"),
        expected_pages=expected_pages,
        ref_txt=ref_txt,
    )
    formats_out["hocr"] = validate_hocr(
        out_base.with_suffix(".hocr"),
        expected_pages=expected_pages,
        ref_txt=ref_txt,
        expect_rtl=rtl,
    )
    formats_out["alto"] = validate_alto(
        out_base.with_suffix(".xml"),
        expected_pages=expected_pages,
        ref_txt=ref_txt,
    )
    formats_out["pdf"] = validate_pdf(
        out_base.with_suffix(".pdf"),
        expected_pages=expected_pages,
        tools=tools,
        rtl=rtl,
        text_only=False,
        ref_txt=ref_txt,
        truth=truth,
    )

    box_perfs: dict[str, Any] = {}
    for bfmt in BOX_FORMATS:
        b_base = work_dir / f"{prefix}_{bfmt}"
        b_cmd = build_base_cmd(
            binary,
            str(input_path),
            str(b_base),
            tessdata_dir,
            lang,
            psm,
            [bfmt],
        )
        b_perf = run_measured_repeated(b_cmd, runs=runs)
        box_perfs[bfmt] = strip_io_fields(b_perf)
        if b_perf["returncode"] != 0:
            errors.append(
                f"{bfmt} exited {b_perf['returncode']}: {b_perf['stderr'].strip()[:200]}"
            )
        formats_out[bfmt] = validate_box(
            b_base.with_suffix(".box"),
            box_format=bfmt,
            expected_pages=expected_pages,
        )

    for fmt, fres in formats_out.items():
        if not fres["valid"]:
            for e in fres["errors"]:
                errors.append(f"{fmt}: {e}")

    return {
        "perf_multi": strip_io_fields(multi_perf),
        "perf_boxes": box_perfs,
        "formats": formats_out,
        "errors": errors,
    }


def _safe_ratio(a: int | None, b: int | None) -> float | None:
    if a is None or b is None:
        return None
    if b == 0:
        return 1.0 if a == 0 else None
    return a / b


def compare_engine_runs(
    cpp_run: dict[str, Any],
    blood_run: dict[str, Any],
    rtl: bool,
) -> dict[str, Any]:
    """Compare Blood vs C++ outputs across text, PDF text, and structural counts."""
    cf = cpp_run["formats"]
    bf = blood_run["formats"]

    txt_vs_cpp = text_metrics(cf["txt"].get("text", ""), bf["txt"].get("text", ""))

    pdf_vs_cpp: dict[str, Any] | None = None
    c_pdf_txt = cf["pdf"].get("extracted_text", "")
    b_pdf_txt = bf["pdf"].get("extracted_text", "")
    if cf["pdf"].get("stats", {}).get("pdftotext_available") and c_pdf_txt:
        pdf_vs_cpp = text_metrics(c_pdf_txt, b_pdf_txt)

    def _stat(fmts: dict[str, Any], fmt: str, key: str) -> Any:
        return fmts.get(fmt, {}).get("stats", {}).get(key)

    structural: dict[str, Any] = {
        "tsv": {
            "pages_match": _stat(bf, "tsv", "pages") == _stat(cf, "tsv", "pages"),
            "lines_cpp": _stat(cf, "tsv", "lines"),
            "lines_blood": _stat(bf, "tsv", "lines"),
            "words_cpp": _stat(cf, "tsv", "words"),
            "words_blood": _stat(bf, "tsv", "words"),
            "word_ratio": _safe_ratio(_stat(bf, "tsv", "words"), _stat(cf, "tsv", "words")),
        },
        "hocr": {
            "pages_match": _stat(bf, "hocr", "pages") == _stat(cf, "hocr", "pages"),
            "lines_cpp": _stat(cf, "hocr", "lines"),
            "lines_blood": _stat(bf, "hocr", "lines"),
            "words_cpp": _stat(cf, "hocr", "words"),
            "words_blood": _stat(bf, "hocr", "words"),
            "rtl_paragraphs_match": (
                (_stat(bf, "hocr", "rtl_paragraphs") or 0) > 0
                if rtl
                else True
            ),
        },
        "alto": {
            "pages_match": _stat(bf, "alto", "pages") == _stat(cf, "alto", "pages"),
            "lines_cpp": _stat(cf, "alto", "lines"),
            "lines_blood": _stat(bf, "alto", "lines"),
            "strings_cpp": _stat(cf, "alto", "strings"),
            "strings_blood": _stat(bf, "alto", "strings"),
        },
        "pdf": {
            "pages_match": _stat(bf, "pdf", "page_count") == _stat(cf, "pdf", "page_count"),
            "size_cpp": cf["pdf"].get("size_bytes"),
            "size_blood": bf["pdf"].get("size_bytes"),
        },
        "boxes": {
            bfmt: {
                "pages_match": _stat(bf, bfmt, "pages_seen") == _stat(cf, bfmt, "pages_seen"),
                "lines_cpp": _stat(cf, bfmt, "line_count"),
                "lines_blood": _stat(bf, bfmt, "line_count"),
                "coverage_ratio": _safe_ratio(
                    _stat(bf, bfmt, "line_count"), _stat(cf, bfmt, "line_count")
                ),
            }
            for bfmt in BOX_FORMATS
        },
    }

    return {
        "txt_vs_cpp": txt_vs_cpp,
        "pdf_vs_cpp": pdf_vs_cpp,
        "structural": structural,
    }


def compact_run_for_json(run_rec: dict[str, Any]) -> dict[str, Any]:
    """Keep full validation stats & text metrics while dropping redundant large PDF text copies."""
    out = dict(run_rec)
    fmts = {}
    for fmt, fres in run_rec["formats"].items():
        fc = dict(fres)
        if fmt == "pdf":
            fc.pop("extracted_text", None)
        fmts[fmt] = fc
    out["formats"] = fmts
    return out


# ---------------------------------------------------------------------------
# CLI features test suite
# ---------------------------------------------------------------------------


def run_cli_features_for_engine(
    binary: str,
    sample_img: Path,
    sample_truth: str,
    work_dir: Path,
    tag: str,
    tessdata_dir: Path,
    tools: dict[str, str | None],
    runs: int,
    ref_normal_pdf_size: int | None = None,
) -> dict[str, Any]:
    """Run all Phase 5 CLI feature checks for one engine (`cpp` or `blood`)."""
    features: dict[str, Any] = {}
    img_bytes = sample_img.read_bytes()

    # 1. Multiple simultaneous output formats in a single invocation
    multi_base = work_dir / f"{tag}_cli_multi"
    multi_cmd = build_base_cmd(
        binary,
        str(sample_img),
        str(multi_base),
        tessdata_dir,
        "eng",
        3,
        list(PRIMARY_FORMATS),
    )
    multi_perf = run_measured_repeated(multi_cmd, runs=runs)
    multi_errors: list[str] = []
    if multi_perf["returncode"] != 0:
        multi_errors.append(
            f"multi-format CLI exited {multi_perf['returncode']}: {multi_perf['stderr'].strip()[:200]}"
        )
    multi_txt = validate_txt(multi_base.with_suffix(".txt"), 1, truth=sample_truth)
    ref_txt = multi_txt["text"] if multi_txt["valid"] else None
    multi_checks = {
        "txt": multi_txt,
        "tsv": validate_tsv(multi_base.with_suffix(".tsv"), 1, ref_txt=ref_txt),
        "hocr": validate_hocr(multi_base.with_suffix(".hocr"), 1, ref_txt=ref_txt),
        "alto": validate_alto(multi_base.with_suffix(".xml"), 1, ref_txt=ref_txt),
        "pdf": validate_pdf(
            multi_base.with_suffix(".pdf"), 1, tools, rtl=False, ref_txt=ref_txt, truth=sample_truth
        ),
    }
    for fmt, res in multi_checks.items():
        if not res["valid"]:
            multi_errors.extend(f"{fmt}: {e}" for e in res["errors"])
    normal_pdf_size = (
        multi_checks["pdf"]["size_bytes"]
        if multi_checks["pdf"]["valid"]
        else ref_normal_pdf_size
    )
    features["multi_format_single_run"] = {
        "valid": len(multi_errors) == 0,
        "errors": multi_errors,
        "perf": strip_io_fields(multi_perf),
        "formats_valid": {fmt: res["valid"] for fmt, res in multi_checks.items()},
        "text": multi_txt.get("text", ""),
    }

    # 2. stdin -> stdout
    stdin_cmd = build_base_cmd(binary, "stdin", "stdout", tessdata_dir, "eng", 3)
    stdin_perf = run_measured_repeated(stdin_cmd, runs=runs, stdin_bytes=img_bytes)
    stdin_errors: list[str] = []
    if stdin_perf["returncode"] != 0:
        stdin_errors.append(
            f"stdin->stdout exited {stdin_perf['returncode']}: {stdin_perf['stderr'].strip()[:200]}"
        )
    stdin_text = normalize_raw(stdin_perf["stdout"])
    if not normalize_whitespace(stdin_text):
        stdin_errors.append("stdin->stdout produced empty text")
    stdin_vs_file = text_metrics(ref_txt, stdin_text) if ref_txt is not None else None
    if stdin_vs_file is not None and not stdin_vs_file["exact_match"]:
        stdin_errors.append(
            f"stdin->stdout differs from file input (CER={stdin_vs_file['cer']:.4f})"
        )
    features["stdin_to_stdout"] = {
        "valid": len(stdin_errors) == 0,
        "errors": stdin_errors,
        "perf": strip_io_fields(stdin_perf),
        "vs_truth": text_metrics(sample_truth, stdin_text),
        "vs_file_input": stdin_vs_file,
        "text": stdin_text,
    }

    # 3. -c hocr_font_info=1
    fi_base = work_dir / f"{tag}_cli_hocr_font"
    fi_cmd = build_base_cmd(
        binary,
        str(sample_img),
        str(fi_base),
        tessdata_dir,
        "eng",
        3,
        ["-c", "hocr_font_info=1", "hocr"],
    )
    fi_perf = run_measured_repeated(fi_cmd, runs=runs)
    fi_errors: list[str] = []
    if fi_perf["returncode"] != 0:
        fi_errors.append(
            f"hocr_font_info=1 exited {fi_perf['returncode']}: {fi_perf['stderr'].strip()[:200]}"
        )
    fi_val = validate_hocr(
        fi_base.with_suffix(".hocr"),
        expected_pages=1,
        ref_txt=ref_txt,
        expect_font_info=True,
    )
    if not fi_val["valid"]:
        fi_errors.extend(fi_val["errors"])
    features["config_hocr_font_info"] = {
        "valid": len(fi_errors) == 0,
        "errors": fi_errors,
        "perf": strip_io_fields(fi_perf),
        "validation": fi_val,
    }

    # 4. -c hocr_char_boxes=1
    cb_base = work_dir / f"{tag}_cli_hocr_char"
    cb_cmd = build_base_cmd(
        binary,
        str(sample_img),
        str(cb_base),
        tessdata_dir,
        "eng",
        3,
        ["-c", "hocr_char_boxes=1", "hocr"],
    )
    cb_perf = run_measured_repeated(cb_cmd, runs=runs)
    cb_errors: list[str] = []
    if cb_perf["returncode"] != 0:
        cb_errors.append(
            f"hocr_char_boxes=1 exited {cb_perf['returncode']}: {cb_perf['stderr'].strip()[:200]}"
        )
    cb_val = validate_hocr(
        cb_base.with_suffix(".hocr"),
        expected_pages=1,
        ref_txt=ref_txt,
        expect_char_boxes=True,
    )
    if not cb_val["valid"]:
        cb_errors.extend(cb_val["errors"])
    features["config_hocr_char_boxes"] = {
        "valid": len(cb_errors) == 0,
        "errors": cb_errors,
        "perf": strip_io_fields(cb_perf),
        "validation": cb_val,
    }

    # 5. -c textonly_pdf=1
    to_base = work_dir / f"{tag}_cli_textonly_pdf"
    to_cmd = build_base_cmd(
        binary,
        str(sample_img),
        str(to_base),
        tessdata_dir,
        "eng",
        3,
        ["-c", "textonly_pdf=1", "pdf"],
    )
    to_perf = run_measured_repeated(to_cmd, runs=runs)
    to_errors: list[str] = []
    if to_perf["returncode"] != 0:
        to_errors.append(
            f"textonly_pdf=1 exited {to_perf['returncode']}: {to_perf['stderr'].strip()[:200]}"
        )
    to_val = validate_pdf(
        to_base.with_suffix(".pdf"),
        expected_pages=1,
        tools=tools,
        rtl=False,
        text_only=True,
        ref_txt=ref_txt,
        truth=sample_truth,
    )
    if not to_val["valid"]:
        to_errors.extend(to_val["errors"])
    if (
        normal_pdf_size is not None
        and to_val["size_bytes"] > 0
        and to_val["size_bytes"] >= normal_pdf_size
    ):
        to_errors.append(
            f"textonly_pdf size ({to_val['size_bytes']} B) not smaller than normal PDF ({normal_pdf_size} B)"
        )
    to_val_clean = dict(to_val)
    to_extracted = to_val_clean.pop("extracted_text", "")
    features["config_textonly_pdf"] = {
        "valid": len(to_errors) == 0,
        "errors": to_errors,
        "perf": strip_io_fields(to_perf),
        "validation": to_val_clean,
        "extracted_text": to_extracted,
    }

    # 6. --user-words <file>
    user_words_path = work_dir / "user_words.txt"
    if not user_words_path.exists():
        user_words_path.write_text("Tesseract\nLeptonica\nphototest\n", encoding="utf-8")
    uw_cmd = build_base_cmd(
        binary,
        str(sample_img),
        "stdout",
        tessdata_dir,
        "eng",
        3,
        ["--user-words", str(user_words_path)],
    )
    uw_perf = run_measured_repeated(uw_cmd, runs=runs)
    uw_errors: list[str] = []
    if uw_perf["returncode"] != 0:
        uw_errors.append(
            f"--user-words exited {uw_perf['returncode']}: {uw_perf['stderr'].strip()[:200]}"
        )
    uw_text = normalize_raw(uw_perf["stdout"])
    if not normalize_whitespace(uw_text):
        uw_errors.append("--user-words produced empty text")
    features["user_words"] = {
        "valid": len(uw_errors) == 0,
        "errors": uw_errors,
        "perf": strip_io_fields(uw_perf),
        "vs_truth": text_metrics(sample_truth, uw_text),
        "text": uw_text,
    }

    return features


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------


def load_page_manifest(pages_dir: Path, manifest_path: Path) -> dict[str, dict[str, Any]]:
    raw_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw_entries:
        img_name = Path(entry["image"]).name
        cand = pages_dir / img_name
        if not cand.is_file():
            alt = Path(entry["image"])
            cand = alt if alt.is_absolute() else (ROOT / alt)
        by_id[entry["id"]] = {
            "id": entry["id"],
            "lang": entry["lang"],
            "layout": entry.get("layout", "single_col"),
            "rtl": bool(entry.get("rtl", False)),
            "dpi": entry.get("dpi"),
            "image": cand,
            "truth": entry.get("truth", ""),
        }
    return by_id


# ---------------------------------------------------------------------------
# Pretty console summary
# ---------------------------------------------------------------------------


def fmt_float(val: float | None, fmt: str = ".1f") -> str:
    if val is None:
        return "-"
    if math.isnan(val):
        return "NaN"
    return format(val, fmt)


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.2f}%"


def _fmt_badges(formats: dict[str, Any]) -> str:
    short = {
        "txt": "T",
        "tsv": "V",
        "hocr": "H",
        "alto": "A",
        "pdf": "P",
        "makebox": "M",
        "wordstrbox": "W",
        "lstmbox": "L",
    }
    return "".join(
        short[f] if formats.get(f, {}).get("valid") else "!"
        for f in ALL_FORMATS
    )


def print_report(report: dict[str, Any]) -> None:
    cpp_only = report["cpp_only"]
    tools = report["external_tools"]
    page_results = report["page_results"]
    multipage = report.get("multipage_tiff")
    cli_features = report.get("cli_features", {})

    print(
        f"\nPhase 5 Output-Format & CLI Report  "
        f"(mode={'cpp-only' if cpp_only else 'cpp-vs-blood'}, "
        f"pages={len(page_results)}, runs={report['runs']})"
    )
    print(
        f"External PDF tools: qpdf={'yes' if tools['qpdf'] else 'no'}, "
        f"pdftotext={'yes' if tools['pdftotext'] else 'no'}, "
        f"pdfinfo={'yes' if tools['pdfinfo'] else 'no'}"
    )

    # ---- Table 1: Representative Pages ----
    if page_results:
        print("\n[Representative Pages — 8 Formats (T=txt V=tsv H=hocr A=alto P=pdf M=makebox W=wordstr L=lstm)]")
        if cpp_only:
            hdr = (
                f"{'Page':<20} {'Lang':<4} {'TxtCER':>7} {'TxtWER':>7} {'PdfCER':>7} "
                f"{'Fmts':<8} {'C++ms':>7} {'RSS KB':>8} {'St':<4}"
            )
            print("=" * len(hdr))
            print(hdr)
            print("-" * len(hdr))
            for r in page_results:
                lang = r["lang"] + ("*" if r["rtl"] else "")
                cf = r["cpp"]["formats"]
                tm = cf["txt"].get("vs_truth") or {}
                pm = cf["pdf"].get("vs_truth") or {}
                perf = r["cpp"]["perf_multi"]
                st = "PASS" if not r["errors"] else "FAIL"
                print(
                    f"{r['id']:<20} {lang:<4} {fmt_pct(tm.get('cer')):>7} {fmt_pct(tm.get('wer')):>7} "
                    f"{fmt_pct(pm.get('cer')):>7} {_fmt_badges(cf):<8} "
                    f"{fmt_float(perf.get('wall_ms_median')):>7} "
                    f"{str(perf.get('maxrss_kb') or '-'):>8} {st:<4}"
                )
            print("=" * len(hdr))
        else:
            hdr = (
                f"{'Page':<18} {'Lang':<4} {'C++CER':>7} {'BldCER':>7} {'vsCpp':>7} "
                f"{'PdfCpp':>7} {'C++Fmt':<8} {'BldFmt':<8} {'C++ms':>6} {'Bldms':>6} {'BldKB':>7} {'St':<4}"
            )
            print("=" * len(hdr))
            print(hdr)
            print("-" * len(hdr))
            for r in page_results:
                lang = r["lang"] + ("*" if r["rtl"] else "")
                cf = r["cpp"]["formats"]
                bf = r["blood"]["formats"]
                cm = cf["txt"].get("vs_truth") or {}
                bm = bf["txt"].get("vs_truth") or {}
                cmp_d = r.get("comparison") or {}
                vc = cmp_d.get("txt_vs_cpp") or {}
                pc = cmp_d.get("pdf_vs_cpp") or {}
                cp = r["cpp"]["perf_multi"]
                bp = r["blood"]["perf_multi"]
                st = "PASS" if not r["errors"] else "FAIL"
                print(
                    f"{r['id']:<18} {lang:<4} {fmt_pct(cm.get('cer')):>7} {fmt_pct(bm.get('cer')):>7} "
                    f"{fmt_pct(vc.get('cer')):>7} {fmt_pct(pc.get('cer')):>7} "
                    f"{_fmt_badges(cf):<8} {_fmt_badges(bf):<8} "
                    f"{fmt_float(cp.get('wall_ms_median')):>6} {fmt_float(bp.get('wall_ms_median')):>6} "
                    f"{str(bp.get('maxrss_kb') or '-'):>7} {st:<4}"
                )
            print("=" * len(hdr))

    # ---- Table 2: Multi-Page TIFF ----
    if multipage:
        print(
            f"\n[Multi-Page TIFF — {multipage['expected_pages']} pages "
            f"({', '.join(multipage['source_pages'])}, {multipage['tiff_meta']['generator']})]"
        )
        hdr = f"{'Format':<15} {'C++ Valid':<10} {'C++ Pages':<15}"
        if not cpp_only:
            hdr += f" {'Blood Valid':<12} {'Blood Pages':<15}"
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        all_mp_fmts = list(ALL_FORMATS) + ["textonly_pdf"]
        for fmt in all_mp_fmts:
            cf = multipage["cpp"]["formats"].get(fmt, {})
            c_ok = "PASS" if cf.get("valid") else "FAIL"
            c_pg = _extract_page_summary(fmt, cf)
            line = f"{fmt:<15} {c_ok:<10} {c_pg:<15}"
            if not cpp_only:
                bf = multipage["blood"]["formats"].get(fmt, {})
                b_ok = "PASS" if bf.get("valid") else "FAIL"
                b_pg = _extract_page_summary(fmt, bf)
                line += f" {b_ok:<12} {b_pg:<15}"
            print(line)
        print("=" * len(hdr))

    # ---- Table 3: CLI Features ----
    if cli_features:
        print("\n[CLI Features]")
        if cpp_only:
            hdr = f"{'Feature':<26} {'C++':<6} {'C++ms':>7} {'RSS KB':>8}"
            print("=" * len(hdr))
            print(hdr)
            print("-" * len(hdr))
            for fname, frec in cli_features.items():
                c_f = frec["cpp"]
                perf = c_f.get("perf") or {}
                print(
                    f"{fname:<26} {'PASS' if c_f['valid'] else 'FAIL':<6} "
                    f"{fmt_float(perf.get('wall_ms_median')):>7} "
                    f"{str(perf.get('maxrss_kb') or '-'):>8}"
                )
            print("=" * len(hdr))
        else:
            hdr = (
                f"{'Feature':<26} {'C++':<5} {'Blood':<5} {'vsCpp':>7} "
                f"{'C++ms':>6} {'Bldms':>6} {'BldKB':>7}"
            )
            print("=" * len(hdr))
            print(hdr)
            print("-" * len(hdr))
            for fname, frec in cli_features.items():
                c_f = frec["cpp"]
                b_f = frec["blood"]
                cp = c_f.get("perf") or {}
                bp = b_f.get("perf") or {}
                vc = frec.get("vs_cpp") or {}
                print(
                    f"{fname:<26} {'PASS' if c_f['valid'] else 'FAIL':<5} "
                    f"{'PASS' if b_f['valid'] else 'FAIL':<5} "
                    f"{fmt_pct(vc.get('cer')):>7} "
                    f"{fmt_float(cp.get('wall_ms_median')):>6} "
                    f"{fmt_float(bp.get('wall_ms_median')):>6} "
                    f"{str(bp.get('maxrss_kb') or '-'):>7}"
                )
            print("=" * len(hdr))

    # ---- Summary ----
    s = report["summary"]
    print("\n[Summary]")
    cp = s["cpp_perf_multi"]
    ct = s["cpp_txt_vs_truth"]
    print(
        f"C++ Pages (n={s['pages_total']}): "
        f"TXT CER={fmt_pct(ct['cer_micro'])} WER={fmt_pct(ct['wer_micro'])} | "
        f"multi-fmt latency median={fmt_float(cp['wall_ms_median'])} ms, "
        f"mean={fmt_float(cp['wall_ms_mean'])} ms, peak RSS={cp['maxrss_kb_peak']} KB"
    )
    if not cpp_only and s.get("blood_perf_multi", {}).get("count"):
        bp = s["blood_perf_multi"]
        bt = s["blood_txt_vs_truth"]
        bc = s["blood_txt_vs_cpp"]
        print(
            f"Blood Pages (n={s['pages_total']}): "
            f"TXT CER={fmt_pct(bt['cer_micro'])} WER={fmt_pct(bt['wer_micro'])} | "
            f"vs C++ CER={fmt_pct(bc['cer_micro'])} WER={fmt_pct(bc['wer_micro'])} | "
            f"multi-fmt latency median={fmt_float(bp['wall_ms_median'])} ms, "
            f"mean={fmt_float(bp['wall_ms_mean'])} ms, peak RSS={bp['maxrss_kb_peak']} KB"
        )

    fmt_pass_str = ", ".join(
        f"{fmt}={cnt['passed']}/{cnt['total']}"
        for fmt, cnt in s["cpp_format_pass_counts"].items()
    )
    print(f"C++ format checks:   {fmt_pass_str}")
    if not cpp_only and "blood_format_pass_counts" in s:
        bfmt_pass_str = ", ".join(
            f"{fmt}={cnt['passed']}/{cnt['total']}"
            for fmt, cnt in s["blood_format_pass_counts"].items()
        )
        print(f"Blood format checks: {bfmt_pass_str}")
    print(
        f"Overall checks:      pages={s['pages_passed']}/{s['pages_total']}, "
        f"multipage={'PASS' if s['multipage_passed'] else 'FAIL'}, "
        f"cli_features={s['cli_features_passed']}/{s['cli_features_total']}"
    )

    if report["skipped_langs"]:
        for lang, count in sorted(report["skipped_langs"].items()):
            print(f"Skipped {count} '{lang}' page(s): {lang}.traineddata not found.")

    if report["failed_count"] > 0:
        print(f"\nFAILURES ({report['failed_count']} check(s)):")
        for r in page_results:
            if r["errors"]:
                print(f"  - Page {r['id']}: {'; '.join(r['errors'])}")
        if multipage and multipage["errors"]:
            print(f"  - Multi-page TIFF: {'; '.join(multipage['errors'])}")
        for fname, frec in cli_features.items():
            if frec["errors"]:
                print(f"  - CLI {fname}: {'; '.join(frec['errors'])}")


def _extract_page_summary(fmt: str, fres: dict[str, Any]) -> str:
    st = fres.get("stats") or {}
    if fmt == "txt":
        return str(st.get("non_empty_page_segments", "-"))
    if fmt == "tsv":
        return ",".join(str(p) for p in st.get("page_nums", [])) or "-"
    if fmt in ("hocr", "alto"):
        return ",".join(st.get("page_ids", [])) or "-"
    if fmt in ("pdf", "textonly_pdf"):
        return str(st.get("page_count", "-"))
    return ",".join(str(p) for p in st.get("pages_seen", [])) or "-"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5 output-format & CLI comparison harness (C++ Tesseract 5.5.5 vs Blood)."
    )
    parser.add_argument(
        "--blood-bin",
        type=Path,
        default=None,
        help="Path to Blood Tesseract CLI binary supporting standard flags and output formats.",
    )
    parser.add_argument(
        "--cpp-only",
        action="store_true",
        help="Validate C++ Tesseract 5.5.5 baseline only without invoking a Blood binary.",
    )
    parser.add_argument(
        "--cpp-bin",
        default="tesseract",
        help="C++ Tesseract executable name or path (default: tesseract).",
    )
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=default_pages_dir(),
        help="Directory containing generated/scanned page PNGs and manifest.json.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit path to page manifest.json (default: <pages-dir>/manifest.json).",
    )
    parser.add_argument(
        "--tessdata-dir",
        action="append",
        default=[],
        help="Additional directory to search for <lang>.traineddata and tessdata assets (repeatable).",
    )
    parser.add_argument(
        "--traineddata",
        action="append",
        default=[],
        help="Explicit model override: <lang>=<path> or <path> (repeatable).",
    )
    parser.add_argument(
        "--lang",
        default="",
        help="Optional comma-separated language filter for representative pages (e.g. eng,fra,ara).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Timing repetitions per invocation for median/mean latency measurement (default: 1).",
    )
    parser.add_argument(
        "--max-blood-vs-cpp-cer",
        type=float,
        default=None,
        help="Optional threshold: fail if Blood vs C++ normalized txt (or LTR pdf) CER exceeds this fraction.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Path to write structured JSON report (default: {DEFAULT_OUT_JSON}).",
    )
    args = parser.parse_args()

    if not args.cpp_only and args.blood_bin is None:
        parser.error("Specify either --blood-bin PATH or --cpp-only.")
    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if args.blood_bin is not None and not args.blood_bin.is_file():
        print(f"Error: Blood binary not found: {args.blood_bin}", file=sys.stderr)
        return 2

    cpp_resolved = shutil.which(args.cpp_bin)
    if cpp_resolved is None:
        print(f"Error: C++ tesseract binary not found: {args.cpp_bin}", file=sys.stderr)
        return 2

    pages_dir = args.pages_dir.resolve()
    manifest_path = (args.manifest.resolve() if args.manifest else (pages_dir / "manifest.json"))
    if not manifest_path.is_file():
        print(
            f"Error: page manifest not found at {manifest_path}. "
            "Pass --pages-dir / --manifest or run `python3 tools/compare/gen_pages.py` first.",
            file=sys.stderr,
        )
        return 2

    pages_by_id = load_page_manifest(pages_dir, manifest_path)
    lang_filter = {x.strip() for x in args.lang.split(",") if x.strip()}

    search_dirs = (
        [Path(d).resolve() for d in args.tessdata_dir]
        + discover_common_tessdata_dirs()
        + DEFAULT_TESSDATA_DIRS
    )
    overrides = parse_traineddata_overrides(args.traineddata)
    tools = detect_external_tools()

    needed_langs = {lang for _, lang, _, _ in REPRESENTATIVE_PAGES} | {"eng"}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    page_results: list[dict[str, Any]] = []
    skipped_langs: dict[str, int] = {}
    multipage_result: dict[str, Any] | None = None
    cli_features_result: dict[str, Any] = {}
    failed_count = 0

    with tempfile.TemporaryDirectory(prefix="tess_phase5_") as tmp_s:
        tmp_dir = Path(tmp_s)
        merged_dir = tmp_dir / "tessdata"
        merged_dir.mkdir()
        work_dir = tmp_dir / "work"
        work_dir.mkdir()

        resolved_models, resolved_assets = populate_merged_tessdata_dir(
            merged_dir, needed_langs, overrides, search_dirs
        )
        if "eng" not in resolved_models:
            print("Error: eng.traineddata not found in tessdata search paths.", file=sys.stderr)
            return 2

        # ---- 1. Representative pages across all 8 formats ----
        for page_id, lang, psm, rtl in REPRESENTATIVE_PAGES:
            if lang_filter and lang not in lang_filter:
                continue
            if lang not in resolved_models:
                skipped_langs[lang] = skipped_langs.get(lang, 0) + 1
                continue
            if page_id not in pages_by_id:
                failed_count += 1
                page_results.append(
                    {
                        "id": page_id,
                        "lang": lang,
                        "psm": psm,
                        "rtl": rtl,
                        "errors": [f"page '{page_id}' missing from manifest {manifest_path}"],
                        "cpp": {"perf_multi": {}, "perf_boxes": {}, "formats": {}},
                    }
                )
                continue

            entry = pages_by_id[page_id]
            img_path = entry["image"]
            truth = entry["truth"]
            errors: list[str] = []

            if not img_path.is_file():
                errors.append(f"missing image file: {img_path}")
                failed_count += 1
                page_results.append(
                    {
                        "id": page_id,
                        "lang": lang,
                        "psm": psm,
                        "rtl": rtl,
                        "image": str(img_path),
                        "errors": errors,
                        "cpp": {"perf_multi": {}, "perf_boxes": {}, "formats": {}},
                    }
                )
                continue

            cpp_run = run_all_formats_for_input(
                binary=cpp_resolved,
                input_path=img_path,
                work_dir=work_dir,
                prefix=f"cpp_{page_id}",
                tessdata_dir=merged_dir,
                lang=lang,
                psm=psm,
                expected_pages=1,
                rtl=rtl,
                truth=truth,
                tools=tools,
                runs=args.runs,
            )
            errors.extend(f"cpp: {e}" for e in cpp_run["errors"])

            rec: dict[str, Any] = {
                "id": page_id,
                "lang": lang,
                "layout": entry["layout"],
                "psm": psm,
                "rtl": rtl,
                "image": str(img_path),
                "model": str(resolved_models[lang]),
                "cpp": compact_run_for_json(cpp_run),
            }

            if not args.cpp_only and args.blood_bin is not None:
                blood_run = run_all_formats_for_input(
                    binary=str(args.blood_bin),
                    input_path=img_path,
                    work_dir=work_dir,
                    prefix=f"blood_{page_id}",
                    tessdata_dir=merged_dir,
                    lang=lang,
                    psm=psm,
                    expected_pages=1,
                    rtl=rtl,
                    truth=truth,
                    tools=tools,
                    runs=args.runs,
                )
                errors.extend(f"blood: {e}" for e in blood_run["errors"])
                cmp_res = compare_engine_runs(cpp_run, blood_run, rtl=rtl)
                if args.max_blood_vs_cpp_cer is not None:
                    if cmp_res["txt_vs_cpp"]["cer"] > args.max_blood_vs_cpp_cer:
                        errors.append(
                            f"blood_vs_cpp txt CER={cmp_res['txt_vs_cpp']['cer']:.4f} "
                            f"exceeds {args.max_blood_vs_cpp_cer}"
                        )
                    if (
                        not rtl
                        and cmp_res["pdf_vs_cpp"] is not None
                        and cmp_res["pdf_vs_cpp"]["cer"] > args.max_blood_vs_cpp_cer
                    ):
                        errors.append(
                            f"blood_vs_cpp pdf CER={cmp_res['pdf_vs_cpp']['cer']:.4f} "
                            f"exceeds {args.max_blood_vs_cpp_cer}"
                        )
                rec["blood"] = compact_run_for_json(blood_run)
                rec["comparison"] = cmp_res

            rec["errors"] = errors
            if errors:
                failed_count += 1
            page_results.append(rec)

        # ---- 2. Multi-page TIFF (2 lossless pages) ----
        mp_errors: list[str] = []
        mp_sources = [pages_by_id[pid] for pid in MULTIPAGE_SOURCE_IDS if pid in pages_by_id]
        if len(mp_sources) != len(MULTIPAGE_SOURCE_IDS):
            missing_ids = [pid for pid in MULTIPAGE_SOURCE_IDS if pid not in pages_by_id]
            mp_errors.append(f"multi-page TIFF source pages missing from manifest: {missing_ids}")
            failed_count += 1
            multipage_result = {
                "source_pages": list(MULTIPAGE_SOURCE_IDS),
                "expected_pages": len(MULTIPAGE_SOURCE_IDS),
                "tiff_meta": {"generator": "none"},
                "cpp": {"formats": {}},
                "errors": mp_errors,
            }
        else:
            mp_img_paths = [src["image"] for src in mp_sources]
            mp_truth = "\n\x0c\n".join(src["truth"] for src in mp_sources)
            mp_tiff = work_dir / "multipage_en_2p.tif"
            tiff_meta = write_multipage_tiff(mp_img_paths, mp_tiff)
            expected_mp = len(mp_sources)

            cpp_mp = run_all_formats_for_input(
                binary=cpp_resolved,
                input_path=mp_tiff,
                work_dir=work_dir,
                prefix="cpp_multipage",
                tessdata_dir=merged_dir,
                lang="eng",
                psm=3,
                expected_pages=expected_mp,
                rtl=False,
                truth=mp_truth,
                tools=tools,
                runs=args.runs,
            )
            # Also verify textonly_pdf=1 on multi-page TIFF.
            cpp_mp_to_base = work_dir / "cpp_multipage_textonly"
            cpp_mp_to_perf = run_measured_repeated(
                build_base_cmd(
                    cpp_resolved,
                    str(mp_tiff),
                    str(cpp_mp_to_base),
                    merged_dir,
                    "eng",
                    3,
                    ["-c", "textonly_pdf=1", "pdf"],
                ),
                runs=args.runs,
            )
            cpp_mp_ref_txt = (
                cpp_mp["formats"]["txt"]["text"] if cpp_mp["formats"]["txt"]["valid"] else None
            )
            cpp_mp_to_val = validate_pdf(
                cpp_mp_to_base.with_suffix(".pdf"),
                expected_pages=expected_mp,
                tools=tools,
                rtl=False,
                text_only=True,
                ref_txt=cpp_mp_ref_txt,
                truth=mp_truth,
            )
            cpp_mp["formats"]["textonly_pdf"] = cpp_mp_to_val
            cpp_mp["perf_textonly_pdf"] = strip_io_fields(cpp_mp_to_perf)
            if cpp_mp_to_perf["returncode"] != 0:
                cpp_mp["errors"].append(
                    f"textonly_pdf exited {cpp_mp_to_perf['returncode']}: "
                    f"{cpp_mp_to_perf['stderr'].strip()[:200]}"
                )
            if not cpp_mp_to_val["valid"]:
                cpp_mp["errors"].extend(f"textonly_pdf: {e}" for e in cpp_mp_to_val["errors"])
            mp_errors.extend(f"cpp: {e}" for e in cpp_mp["errors"])

            mp_rec: dict[str, Any] = {
                "source_pages": list(MULTIPAGE_SOURCE_IDS),
                "expected_pages": expected_mp,
                "tiff_meta": tiff_meta,
                "cpp": compact_run_for_json(cpp_mp),
            }
            # Remove extracted_text from textonly_pdf copy in JSON.
            mp_rec["cpp"]["formats"]["textonly_pdf"].pop("extracted_text", None)

            if not args.cpp_only and args.blood_bin is not None:
                blood_mp = run_all_formats_for_input(
                    binary=str(args.blood_bin),
                    input_path=mp_tiff,
                    work_dir=work_dir,
                    prefix="blood_multipage",
                    tessdata_dir=merged_dir,
                    lang="eng",
                    psm=3,
                    expected_pages=expected_mp,
                    rtl=False,
                    truth=mp_truth,
                    tools=tools,
                    runs=args.runs,
                )
                blood_mp_to_base = work_dir / "blood_multipage_textonly"
                blood_mp_to_perf = run_measured_repeated(
                    build_base_cmd(
                        str(args.blood_bin),
                        str(mp_tiff),
                        str(blood_mp_to_base),
                        merged_dir,
                        "eng",
                        3,
                        ["-c", "textonly_pdf=1", "pdf"],
                    ),
                    runs=args.runs,
                )
                blood_mp_ref_txt = (
                    blood_mp["formats"]["txt"]["text"]
                    if blood_mp["formats"]["txt"]["valid"]
                    else None
                )
                blood_mp_to_val = validate_pdf(
                    blood_mp_to_base.with_suffix(".pdf"),
                    expected_pages=expected_mp,
                    tools=tools,
                    rtl=False,
                    text_only=True,
                    ref_txt=blood_mp_ref_txt,
                    truth=mp_truth,
                )
                blood_mp["formats"]["textonly_pdf"] = blood_mp_to_val
                blood_mp["perf_textonly_pdf"] = strip_io_fields(blood_mp_to_perf)
                if blood_mp_to_perf["returncode"] != 0:
                    blood_mp["errors"].append(
                        f"textonly_pdf exited {blood_mp_to_perf['returncode']}: "
                        f"{blood_mp_to_perf['stderr'].strip()[:200]}"
                    )
                if not blood_mp_to_val["valid"]:
                    blood_mp["errors"].extend(
                        f"textonly_pdf: {e}" for e in blood_mp_to_val["errors"]
                    )
                mp_errors.extend(f"blood: {e}" for e in blood_mp["errors"])

                mp_cmp = compare_engine_runs(cpp_mp, blood_mp, rtl=False)
                if cpp_mp_to_val.get("extracted_text") and blood_mp_to_val.get("extracted_text"):
                    mp_cmp["textonly_pdf_vs_cpp"] = text_metrics(
                        cpp_mp_to_val["extracted_text"],
                        blood_mp_to_val["extracted_text"],
                    )
                if (
                    args.max_blood_vs_cpp_cer is not None
                    and mp_cmp["txt_vs_cpp"]["cer"] > args.max_blood_vs_cpp_cer
                ):
                    mp_errors.append(
                        f"blood_vs_cpp multi-page txt CER={mp_cmp['txt_vs_cpp']['cer']:.4f} "
                        f"exceeds {args.max_blood_vs_cpp_cer}"
                    )

                mp_rec["blood"] = compact_run_for_json(blood_mp)
                mp_rec["blood"]["formats"]["textonly_pdf"].pop("extracted_text", None)
                mp_rec["comparison"] = mp_cmp

            mp_rec["errors"] = mp_errors
            if mp_errors:
                failed_count += 1
            multipage_result = mp_rec

        # ---- 3. CLI features suite ----
        cli_sample_id = "scan_phototest" if "scan_phototest" in pages_by_id else next(iter(pages_by_id))
        cli_entry = pages_by_id[cli_sample_id]
        cpp_cli = run_cli_features_for_engine(
            binary=cpp_resolved,
            sample_img=cli_entry["image"],
            sample_truth=cli_entry["truth"],
            work_dir=work_dir,
            tag="cpp",
            tessdata_dir=merged_dir,
            tools=tools,
            runs=args.runs,
        )
        blood_cli: dict[str, Any] = {}
        if not args.cpp_only and args.blood_bin is not None:
            blood_cli = run_cli_features_for_engine(
                binary=str(args.blood_bin),
                sample_img=cli_entry["image"],
                sample_truth=cli_entry["truth"],
                work_dir=work_dir,
                tag="blood",
                tessdata_dir=merged_dir,
                tools=tools,
                runs=args.runs,
            )

        for fname, c_frec in cpp_cli.items():
            f_errors = [f"cpp: {e}" for e in c_frec["errors"]]
            entry_out: dict[str, Any] = {
                "cpp": {k: v for k, v in c_frec.items() if k != "extracted_text"},
            }
            if not args.cpp_only and fname in blood_cli:
                b_frec = blood_cli[fname]
                f_errors.extend(f"blood: {e}" for e in b_frec["errors"])
                entry_out["blood"] = {k: v for k, v in b_frec.items() if k != "extracted_text"}
                if "text" in c_frec and "text" in b_frec:
                    vc = text_metrics(c_frec["text"], b_frec["text"])
                    entry_out["vs_cpp"] = vc
                    if (
                        args.max_blood_vs_cpp_cer is not None
                        and vc["cer"] > args.max_blood_vs_cpp_cer
                    ):
                        f_errors.append(
                            f"blood_vs_cpp CER={vc['cer']:.4f} exceeds {args.max_blood_vs_cpp_cer}"
                        )
                elif "extracted_text" in c_frec and "extracted_text" in b_frec:
                    if c_frec["extracted_text"]:
                        vc = text_metrics(c_frec["extracted_text"], b_frec["extracted_text"])
                        entry_out["vs_cpp"] = vc
            entry_out["errors"] = f_errors
            if f_errors:
                failed_count += 1
            cli_features_result[fname] = entry_out

        resolved_models_json = {k: str(v) for k, v in sorted(resolved_models.items())}
        resolved_assets_json = {k: str(v) for k, v in sorted(resolved_assets.items())}

    # ---- Aggregate summary ----
    def _format_pass_counts(engine_key: str) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {
            f: {"passed": 0, "total": 0} for f in list(ALL_FORMATS) + ["textonly_pdf"]
        }
        for r in page_results:
            fmts = r.get(engine_key, {}).get("formats", {})
            for f in ALL_FORMATS:
                if f in fmts:
                    counts[f]["total"] += 1
                    if fmts[f].get("valid"):
                        counts[f]["passed"] += 1
        if multipage_result:
            fmts = multipage_result.get(engine_key, {}).get("formats", {})
            for f in list(ALL_FORMATS) + ["textonly_pdf"]:
                if f in fmts:
                    counts[f]["total"] += 1
                    if fmts[f].get("valid"):
                        counts[f]["passed"] += 1
        if "config_textonly_pdf" in cli_features_result:
            counts["textonly_pdf"]["total"] += 1
            if cli_features_result["config_textonly_pdf"].get(engine_key, {}).get("valid"):
                counts["textonly_pdf"]["passed"] += 1
        return counts

    cpp_txt_truth = [
        r["cpp"]["formats"]["txt"]["vs_truth"]
        for r in page_results
        if "vs_truth" in r.get("cpp", {}).get("formats", {}).get("txt", {})
    ]
    cpp_pdf_truth = [
        r["cpp"]["formats"]["pdf"]["vs_truth"]
        for r in page_results
        if "vs_truth" in r.get("cpp", {}).get("formats", {}).get("pdf", {})
    ]
    cpp_perfs = [
        r["cpp"]["perf_multi"]
        for r in page_results
        if r.get("cpp", {}).get("perf_multi")
    ]

    summary: dict[str, Any] = {
        "pages_total": len(page_results),
        "pages_passed": sum(1 for r in page_results if not r["errors"]),
        "multipage_passed": bool(multipage_result and not multipage_result["errors"]),
        "cli_features_total": len(cli_features_result),
        "cli_features_passed": sum(1 for v in cli_features_result.values() if not v["errors"]),
        "cpp_txt_vs_truth": aggregate_text_metrics(cpp_txt_truth),
        "cpp_pdf_vs_truth": aggregate_text_metrics(cpp_pdf_truth),
        "cpp_perf_multi": aggregate_perf(cpp_perfs),
        "cpp_format_pass_counts": _format_pass_counts("cpp"),
    }

    if not args.cpp_only:
        b_txt_truth = [
            r["blood"]["formats"]["txt"]["vs_truth"]
            for r in page_results
            if "vs_truth" in r.get("blood", {}).get("formats", {}).get("txt", {})
        ]
        b_pdf_truth = [
            r["blood"]["formats"]["pdf"]["vs_truth"]
            for r in page_results
            if "vs_truth" in r.get("blood", {}).get("formats", {}).get("pdf", {})
        ]
        b_txt_cpp = [
            r["comparison"]["txt_vs_cpp"]
            for r in page_results
            if "comparison" in r and "txt_vs_cpp" in r["comparison"]
        ]
        b_pdf_cpp = [
            r["comparison"]["pdf_vs_cpp"]
            for r in page_results
            if "comparison" in r and r["comparison"].get("pdf_vs_cpp") is not None
        ]
        b_perfs = [
            r["blood"]["perf_multi"]
            for r in page_results
            if r.get("blood", {}).get("perf_multi")
        ]
        summary["blood_txt_vs_truth"] = aggregate_text_metrics(b_txt_truth)
        summary["blood_pdf_vs_truth"] = aggregate_text_metrics(b_pdf_truth)
        summary["blood_txt_vs_cpp"] = aggregate_text_metrics(b_txt_cpp)
        summary["blood_pdf_vs_cpp"] = aggregate_text_metrics(b_pdf_cpp)
        summary["blood_perf_multi"] = aggregate_perf(b_perfs)
        summary["blood_format_pass_counts"] = _format_pass_counts("blood")

    report: dict[str, Any] = {
        "schema_version": 1,
        "phase": 5,
        "cpp_only": args.cpp_only,
        "cpp_bin": cpp_resolved,
        "blood_bin": str(args.blood_bin) if args.blood_bin else None,
        "pages_dir": str(pages_dir),
        "manifest": str(manifest_path),
        "runs": args.runs,
        "external_tools": tools,
        "resolved_models": resolved_models_json,
        "resolved_assets": resolved_assets_json,
        "skipped_langs": skipped_langs,
        "failed_count": failed_count,
        "summary": summary,
        "page_results": page_results,
        "multipage_tiff": multipage_result,
        "cli_features": cli_features_result,
    }

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nJSON report written to: {args.out}")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
