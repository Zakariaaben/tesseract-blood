#!/usr/bin/env python3
"""Phase 4 full-page layout, PSM, and OSD comparison harness:
C++ Tesseract 5.5.5 vs Pure-Blood Tesseract.

Evaluates:
  1. Full-page OCR across `--psm 3` (auto), `--psm 6` (single block),
     `--psm 1` (auto+OSD), and `--psm 11` (sparse text) on English, French,
     and Arabic generated pages plus real Apache-2.0 scanned pages
     (`phototest.tif`, `eurotext.tif`, `8071_093.3B.tif`).
  2. Orientation & Script Detection (`--psm 0`) accuracy across all 8 rotated
     (0/90/180/270 deg CW) English and Arabic OSD pages by parsing
     `Orientation in degrees:`, `Rotate:`, and `Script:` from stdout/stderr.
  3. Exact Levenshtein CER & WER (whitespace-normalized for multi-paragraph
     evaluation AND raw CER preserving line/paragraph breaks), median/mean
     wall-clock latency (ms), and per-process peak RSS (`ru_maxrss` KB via
     `os.wait4`).

Supports `--cpp-only` baseline mode and `--blood-bin PATH` comparison mode.
Writes a structured JSON report to `tools/compare/out/phase4_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "testdata" / "generated" / "pages" / "manifest.json"
DEFAULT_OUT_JSON = ROOT / "tools" / "compare" / "out" / "phase4_report.json"

DEFAULT_TESSDATA_DIRS = [
    ROOT / "testdata" / "tessdata",
    Path("/usr/share/tessdata"),
    Path("/usr/share/tesseract-ocr/5/tessdata"),
    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
]

RE_ORIENTATION = re.compile(r"Orientation\s+in\s+degrees\s*:\s*(-?\d+)", re.IGNORECASE)
RE_ROTATE = re.compile(r"Rotate\s*:\s*(-?\d+)", re.IGNORECASE)
RE_ORIENT_CONF = re.compile(
    r"Orientation\s+confidence\s*:\s*([+-]?\d+(?:\.\d+)?)", re.IGNORECASE
)
RE_SCRIPT = re.compile(r"Script\s*:\s*([^\r\n]+)", re.IGNORECASE)
RE_SCRIPT_CONF = re.compile(
    r"Script\s+confidence\s*:\s*([+-]?\d+(?:\.\d+)?)", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Exact Myers bit-parallel Levenshtein & text metrics
# ---------------------------------------------------------------------------


def levenshtein(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    """Exact Levenshtein edit distance using Myers' (1999) bit-parallel algorithm.

    In Python, arbitrary-precision `int` bitvectors run in C, making 4,000-char
    full-page edit distances complete in ~1 ms while remaining 100% exact.
    """
    if seq_a == seq_b:
        return 0
    la = len(seq_a)
    lb = len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    # Strip identical prefix and suffix (preserves exact edit distance).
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

    # Keep pattern `a` shorter to minimize bitvector width.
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
    """Minimal cleanup for raw comparison: normalize CRLF and drop trailing form-feed."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "").strip()


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs (newlines, tabs, form-feeds, multiple spaces) to single spaces."""
    return " ".join(text.replace("\x0c", " ").split())


def text_metrics(ref: str, hyp: str) -> dict[str, Any]:
    """Compute exact whitespace-normalized CER & WER alongside raw CER."""
    ref_norm = normalize_whitespace(ref)
    hyp_norm = normalize_whitespace(hyp)

    c_edits = levenshtein(ref_norm, hyp_norm)
    c_len = len(ref_norm)
    cer = (c_edits / c_len) if c_len > 0 else (0.0 if len(hyp_norm) == 0 else 1.0)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    w_edits = levenshtein(ref_words, hyp_words)
    w_len = len(ref_words)
    wer = (w_edits / w_len) if w_len > 0 else (0.0 if len(hyp_words) == 0 else 1.0)

    ref_raw = normalize_raw(ref)
    hyp_raw = normalize_raw(hyp)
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
            "raw_exact_matches": 0,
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
        "raw_exact_matches": sum(1 for m in items if m["raw_exact_match"]),
    }


# ---------------------------------------------------------------------------
# Subprocess measurement via os.wait4
# ---------------------------------------------------------------------------


def run_measured(cmd: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute `cmd` and measure wall-clock latency (ms) and peak RSS (KB via os.wait4)."""
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, env=env)
        _, status, rusage = os.wait4(proc.pid, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        proc.returncode = os.waitstatus_to_exitcode(status)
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
    cmd: list[str], runs: int, env: dict[str, str] | None = None
) -> dict[str, Any]:
    times: list[float] = []
    rss_vals: list[int] = []
    last: dict[str, Any] = {}
    for _ in range(max(1, runs)):
        res = run_measured(cmd, env=env)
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
# OSD parsing & evaluation
# ---------------------------------------------------------------------------


def parse_osd_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse `Orientation in degrees:`, `Rotate:`, `Script:`, and confidences from stdout/stderr."""
    combined = f"{stdout}\n{stderr}"
    m_ori = RE_ORIENTATION.search(combined)
    m_rot = RE_ROTATE.search(combined)
    m_oconf = RE_ORIENT_CONF.search(combined)
    m_scr = RE_SCRIPT.search(combined)
    m_sconf = RE_SCRIPT_CONF.search(combined)
    return {
        "orientation_deg": int(m_ori.group(1)) if m_ori else None,
        "rotate_deg": int(m_rot.group(1)) if m_rot else None,
        "orientation_conf": float(m_oconf.group(1)) if m_oconf else None,
        "script": m_scr.group(1).strip() if m_scr else None,
        "script_conf": float(m_sconf.group(1)) if m_sconf else None,
    }


def evaluate_osd(parsed: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    ori_ok = parsed["orientation_deg"] == expected["orientation_deg"]
    rot_ok = parsed["rotate_deg"] == expected["rotate_deg"]
    exp_script = str(expected["script"]).strip().lower()
    got_script = (parsed["script"] or "").strip().lower()
    scr_ok = got_script == exp_script
    parsed_complete = (
        parsed["orientation_deg"] is not None
        and parsed["rotate_deg"] is not None
        and parsed["script"] is not None
    )
    return {
        "parsed_complete": parsed_complete,
        "orientation_ok": ori_ok,
        "rotate_ok": rot_ok,
        "script_ok": scr_ok,
        "all_ok": parsed_complete and ori_ok and rot_ok and scr_ok,
    }


# ---------------------------------------------------------------------------
# Tessdata resolution & merged symlink directory
# ---------------------------------------------------------------------------


def discover_common_tessdata_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        common_git = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if common_git:
            cand = (ROOT / common_git).resolve().parent / "testdata" / "tessdata"
            if cand.is_dir():
                dirs.append(cand)
    except (subprocess.CalledProcessError, OSError):
        pass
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
) -> dict[str, Path]:
    """Populate `merged_dir` with symlinks to resolved `<lang>.traineddata` + `osd.traineddata`
    so `--psm 0` and `--psm 1` find both language and OSD models in a single `--tessdata-dir`."""
    resolved: dict[str, Path] = {}
    for name in sorted(langs | {"osd"}):
        p = resolve_traineddata(name, overrides, search_dirs)
        if p is not None:
            link_path = merged_dir / f"{name}.traineddata"
            if not link_path.exists():
                link_path.symlink_to(p)
            resolved[name] = p
    return resolved


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------


def load_pages(manifest_path: Path, use_source_tif: bool) -> list[dict[str, Any]]:
    raw_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = []
    for entry in raw_entries:
        chosen = entry["source_tif"] if (use_source_tif and entry.get("source_tif")) else entry["image"]
        img_path = Path(chosen)
        if not img_path.is_absolute():
            # A worktree has no downloads of its own, so `--manifest` may name another checkout.
            # Its paths are relative to that checkout's root, which holds `testdata/`.
            roots = [ROOT, *manifest_path.resolve().parents]
            img_path = next((r / img_path for r in roots if (r / img_path).is_file()), ROOT / img_path)
        pages.append(
            {
                "id": entry["id"],
                "category": entry.get("category", "synthetic"),
                "lang": entry["lang"],
                "layout": entry.get("layout", "single_col"),
                "rtl": bool(entry.get("rtl", False)),
                "dpi": entry.get("dpi"),
                "image": img_path,
                "source_file": entry.get("source_file"),
                "truth": entry.get("truth", ""),
                "eval_psms": [int(p) for p in entry.get("eval_psms", [3])],
                "eval_osd": bool(entry.get("eval_osd", False)),
                "rotation_cw_deg": entry.get("rotation_cw_deg"),
                "osd_expected": entry.get("osd_expected"),
            }
        )
    return pages


# ---------------------------------------------------------------------------
# Formatting & summary output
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


def print_report(report: dict[str, Any]) -> None:
    cpp_only = report["cpp_only"]
    ocr_results = report["ocr_results"]
    osd_results = report["osd_results"]

    print(
        f"\nPhase 4 Full-Page Layout & OSD Report  "
        f"(mode={'cpp-only' if cpp_only else 'cpp-vs-blood'}, "
        f"ocr_cases={len(ocr_results)}, osd_cases={len(osd_results)}, runs={report['runs']})"
    )

    # ---- Table 1: Full-Page OCR ----
    if ocr_results:
        if cpp_only:
            hdr = (
                f"{'Page':<22} {'Lang':<4} {'Cat':<5} {'PSM':>3} "
                f"{'NormCER':>8} {'WER':>8} {'RawCER':>8} "
                f"{'C++(ms)':>8} {'RSS(KB)':>8} {'St':<4}"
            )
            bar_len = len(hdr)
            print("\n[Full-Page OCR]")
            print("=" * bar_len)
            print(hdr)
            print("-" * bar_len)
            for r in ocr_results:
                lang = r["lang"] + ("*" if r["rtl"] else "")
                cat = r["category"][:5]
                m = r["cpp"].get("vs_truth") or {}
                perf = r["cpp"].get("perf") or {}
                st = "OK" if not r["errors"] else "FAIL"
                print(
                    f"{r['id']:<22} {lang:<4} {cat:<5} {r['psm']:>3} "
                    f"{fmt_pct(m.get('cer')):>8} {fmt_pct(m.get('wer')):>8} "
                    f"{fmt_pct(m.get('raw_cer')):>8} "
                    f"{fmt_float(perf.get('wall_ms_median'), '.1f'):>8} "
                    f"{str(perf.get('maxrss_kb') or '-'):>8} {st:<4}"
                )
            print("=" * bar_len)
        else:
            hdr = (
                f"{'Page':<20} {'Lang':<4} {'PSM':>3} "
                f"{'C++CER':>7} {'BldCER':>7} {'vsCpp':>7} {'BldWER':>7} {'RawCER':>7} "
                f"{'C++ms':>7} {'Bldms':>7} {'C++KB':>7} {'BldKB':>7} {'St':<4}"
            )
            bar_len = len(hdr)
            print("\n[Full-Page OCR]")
            print("=" * bar_len)
            print(hdr)
            print("-" * bar_len)
            for r in ocr_results:
                lang = r["lang"] + ("*" if r["rtl"] else "")
                cm = r["cpp"].get("vs_truth") or {}
                bm = (r.get("blood") or {}).get("vs_truth") or {}
                vc = (r.get("blood") or {}).get("vs_cpp") or {}
                cp = r["cpp"].get("perf") or {}
                bp = (r.get("blood") or {}).get("perf") or {}
                st = "OK" if not r["errors"] else "FAIL"
                print(
                    f"{r['id']:<20} {lang:<4} {r['psm']:>3} "
                    f"{fmt_pct(cm.get('cer')):>7} {fmt_pct(bm.get('cer')):>7} "
                    f"{fmt_pct(vc.get('cer')):>7} {fmt_pct(bm.get('wer')):>7} "
                    f"{fmt_pct(bm.get('raw_cer')):>7} "
                    f"{fmt_float(cp.get('wall_ms_median'), '.1f'):>7} "
                    f"{fmt_float(bp.get('wall_ms_median'), '.1f'):>7} "
                    f"{str(cp.get('maxrss_kb') or '-'):>7} "
                    f"{str(bp.get('maxrss_kb') or '-'):>7} {st:<4}"
                )
            print("=" * bar_len)

    # ---- Table 2: OSD (--psm 0) ----
    if osd_results:
        if cpp_only:
            hdr = (
                f"{'OSD Page':<18} {'Expected (Ori/Rot/Scr)':<24} "
                f"{'C++ (Ori/Rot/Scr)':<24} {'OConf':>6} {'SConf':>6} "
                f"{'C++(ms)':>8} {'RSS(KB)':>8} {'Res':<6}"
            )
            bar_len = len(hdr)
            print("\n[OSD (--psm 0)]")
            print("=" * bar_len)
            print(hdr)
            print("-" * bar_len)
            for r in osd_results:
                exp = r["expected"]
                exp_s = f"{exp['orientation_deg']:>3}/{exp['rotate_deg']:>3}/{exp['script']}"
                cp = r["cpp"]["parsed"]
                got_s = f"{str(cp['orientation_deg']):>3}/{str(cp['rotate_deg']):>3}/{cp['script'] or '-'}"
                ev = r["cpp"]["eval"]
                perf = r["cpp"]["perf"]
                res_tag = "PASS" if (ev["all_ok"] and not r["errors"]) else "FAIL"
                print(
                    f"{r['id']:<18} {exp_s:<24} {got_s:<24} "
                    f"{fmt_float(cp['orientation_conf'], '.2f'):>6} "
                    f"{fmt_float(cp['script_conf'], '.2f'):>6} "
                    f"{fmt_float(perf.get('wall_ms_median'), '.1f'):>8} "
                    f"{str(perf.get('maxrss_kb') or '-'):>8} {res_tag:<6}"
                )
            print("=" * bar_len)
        else:
            hdr = (
                f"{'OSD Page':<16} {'Expected':<18} {'C++':<18} {'Blood':<18} "
                f"{'C++ms':>7} {'Bldms':>7} {'BldKB':>7} {'Res':<8}"
            )
            bar_len = len(hdr)
            print("\n[OSD (--psm 0)]")
            print("=" * bar_len)
            print(hdr)
            print("-" * bar_len)
            for r in osd_results:
                exp = r["expected"]
                exp_s = f"{exp['orientation_deg']}/{exp['rotate_deg']}/{exp['script']}"
                cp = r["cpp"]["parsed"]
                c_s = f"{cp['orientation_deg']}/{cp['rotate_deg']}/{cp['script'] or '-'}"
                bp_d = (r.get("blood") or {}).get("parsed") or {}
                b_s = f"{bp_d.get('orientation_deg')}/{bp_d.get('rotate_deg')}/{bp_d.get('script') or '-'}"
                cperf = r["cpp"]["perf"]
                bperf = (r.get("blood") or {}).get("perf") or {}
                bev = (r.get("blood") or {}).get("eval") or {}
                res_tag = "PASS" if (bev.get("all_ok") and not r["errors"]) else ("ERR" if r["errors"] else "MISMATCH")
                print(
                    f"{r['id']:<16} {exp_s:<18} {c_s:<18} {b_s:<18} "
                    f"{fmt_float(cperf.get('wall_ms_median'), '.1f'):>7} "
                    f"{fmt_float(bperf.get('wall_ms_median'), '.1f'):>7} "
                    f"{str(bperf.get('maxrss_kb') or '-'):>7} {res_tag:<8}"
                )
            print("=" * bar_len)

    # ---- Aggregate Summary ----
    ocr_sum = report["ocr_summary"]
    osd_sum = report["osd_summary"]

    print("\n[Summary]")
    if ocr_sum["total_cases"]:
        cp = ocr_sum["cpp_perf"]
        ct = ocr_sum["cpp_vs_truth"]
        print(
            f"C++ OCR (n={ocr_sum['total_cases']}): "
            f"norm CER={fmt_pct(ct['cer_micro'])} (mean {fmt_pct(ct['cer_mean'])}), "
            f"WER={fmt_pct(ct['wer_micro'])}, raw CER={fmt_pct(ct['raw_cer_micro'])} | "
            f"latency median={fmt_float(cp['wall_ms_median'], '.1f')} ms, "
            f"mean={fmt_float(cp['wall_ms_mean'], '.1f')} ms, "
            f"peak RSS={cp['maxrss_kb_peak']} KB"
        )
        if not cpp_only and ocr_sum.get("blood_perf", {}).get("count"):
            bp = ocr_sum["blood_perf"]
            bt = ocr_sum["blood_vs_truth"]
            bc = ocr_sum["blood_vs_cpp"]
            print(
                f"Blood OCR (n={bp['count']}): "
                f"norm CER={fmt_pct(bt['cer_micro'])}, WER={fmt_pct(bt['wer_micro'])}, "
                f"raw CER={fmt_pct(bt['raw_cer_micro'])} | "
                f"vs C++ CER={fmt_pct(bc['cer_micro'])} WER={fmt_pct(bc['wer_micro'])} | "
                f"latency median={fmt_float(bp['wall_ms_median'], '.1f')} ms, "
                f"mean={fmt_float(bp['wall_ms_mean'], '.1f')} ms, "
                f"peak RSS={bp['maxrss_kb_peak']} KB"
            )

        for lang, lsum in sorted(ocr_sum["by_lang"].items()):
            ct = lsum["cpp_vs_truth"]
            line = (
                f"  Lang '{lang}' (n={lsum['count']}): "
                f"C++ norm CER={fmt_pct(ct['cer_micro'])} WER={fmt_pct(ct['wer_micro'])} "
                f"raw CER={fmt_pct(ct['raw_cer_micro'])}"
            )
            if not cpp_only and lsum.get("blood_vs_truth", {}).get("count"):
                bt = lsum["blood_vs_truth"]
                bc = lsum["blood_vs_cpp"]
                line += (
                    f" | Blood CER={fmt_pct(bt['cer_micro'])} WER={fmt_pct(bt['wer_micro'])} "
                    f"(vs C++ CER={fmt_pct(bc['cer_micro'])})"
                )
            print(line)

        for cat, csum in sorted(ocr_sum["by_category"].items()):
            ct = csum["cpp_vs_truth"]
            line = (
                f"  Category '{cat}' (n={csum['count']}): "
                f"C++ norm CER={fmt_pct(ct['cer_micro'])} WER={fmt_pct(ct['wer_micro'])} "
                f"raw CER={fmt_pct(ct['raw_cer_micro'])}"
            )
            if not cpp_only and csum.get("blood_vs_truth", {}).get("count"):
                bt = csum["blood_vs_truth"]
                bc = csum["blood_vs_cpp"]
                line += (
                    f" | Blood CER={fmt_pct(bt['cer_micro'])} WER={fmt_pct(bt['wer_micro'])} "
                    f"(vs C++ CER={fmt_pct(bc['cer_micro'])})"
                )
            print(line)

        for psm_s, psum in sorted(ocr_sum["by_psm"].items(), key=lambda kv: int(kv[0])):
            ct = psum["cpp_vs_truth"]
            line = (
                f"  PSM {psm_s:<2} (n={psum['count']}): "
                f"C++ norm CER={fmt_pct(ct['cer_micro'])} WER={fmt_pct(ct['wer_micro'])} "
                f"raw CER={fmt_pct(ct['raw_cer_micro'])}"
            )
            if not cpp_only and psum.get("blood_vs_truth", {}).get("count"):
                bt = psum["blood_vs_truth"]
                bc = psum["blood_vs_cpp"]
                line += (
                    f" | Blood CER={fmt_pct(bt['cer_micro'])} WER={fmt_pct(bt['wer_micro'])} "
                    f"(vs C++ CER={fmt_pct(bc['cer_micro'])})"
                )
            print(line)

    if osd_sum["total_cases"]:
        n_osd = osd_sum["total_cases"]
        cp = osd_sum["cpp_perf"]
        print(
            f"C++ OSD (n={n_osd}): "
            f"exact={osd_sum['cpp_exact_matches']}/{n_osd} "
            f"({100.0 * osd_sum['cpp_exact_matches'] / n_osd:.1f}%) "
            f"[ori={osd_sum['cpp_orientation_matches']}/{n_osd}, "
            f"rot={osd_sum['cpp_rotate_matches']}/{n_osd}, "
            f"script={osd_sum['cpp_script_matches']}/{n_osd}] | "
            f"latency median={fmt_float(cp['wall_ms_median'], '.1f')} ms, "
            f"mean={fmt_float(cp['wall_ms_mean'], '.1f')} ms, "
            f"peak RSS={cp['maxrss_kb_peak']} KB"
        )
        if not cpp_only and osd_sum.get("blood_perf", {}).get("count"):
            bp = osd_sum["blood_perf"]
            print(
                f"Blood OSD (n={n_osd}): "
                f"exact={osd_sum['blood_exact_matches']}/{n_osd} "
                f"({100.0 * osd_sum['blood_exact_matches'] / n_osd:.1f}%) "
                f"[ori={osd_sum['blood_orientation_matches']}/{n_osd}, "
                f"rot={osd_sum['blood_rotate_matches']}/{n_osd}, "
                f"script={osd_sum['blood_script_matches']}/{n_osd}, "
                f"match_cpp={osd_sum['blood_matches_cpp']}/{n_osd}] | "
                f"latency median={fmt_float(bp['wall_ms_median'], '.1f')} ms, "
                f"mean={fmt_float(bp['wall_ms_mean'], '.1f')} ms, "
                f"peak RSS={bp['maxrss_kb_peak']} KB"
            )

    if report["skipped_langs"]:
        for lang, count in sorted(report["skipped_langs"].items()):
            print(
                f"Skipped {count} '{lang}' page(s): {lang}.traineddata not found in tessdata search paths."
            )

    if report["failed_count"] > 0:
        print(f"\nFAILURES ({report['failed_count']} case(s)):")
        for r in ocr_results:
            if r["errors"]:
                print(f"  - OCR {r['case_id']}: {'; '.join(r['errors'])}")
        for r in osd_results:
            if r["errors"]:
                print(f"  - OSD {r['id']}: {'; '.join(r['errors'])}")


# ---------------------------------------------------------------------------
# Summary group helper
# ---------------------------------------------------------------------------


def build_group_summary(
    rows: list[dict[str, Any]], cpp_only: bool
) -> dict[str, Any]:
    cpp_metrics = [r["cpp"]["vs_truth"] for r in rows if "vs_truth" in r["cpp"]]
    out: dict[str, Any] = {
        "count": len(rows),
        "cpp_vs_truth": aggregate_text_metrics(cpp_metrics),
        "cpp_perf": aggregate_perf([r["cpp"]["perf"] for r in rows if "perf" in r["cpp"]]),
    }
    if not cpp_only:
        b_truth = [
            r["blood"]["vs_truth"]
            for r in rows
            if "blood" in r and "vs_truth" in r["blood"]
        ]
        b_cpp = [
            r["blood"]["vs_cpp"]
            for r in rows
            if "blood" in r and "vs_cpp" in r["blood"]
        ]
        out["blood_vs_truth"] = aggregate_text_metrics(b_truth)
        out["blood_vs_cpp"] = aggregate_text_metrics(b_cpp)
        out["blood_perf"] = aggregate_perf(
            [r["blood"]["perf"] for r in rows if "blood" in r and "perf" in r["blood"]]
        )
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4 full-page layout, PSM, and OSD comparison harness (C++ Tesseract 5.5.5 vs Blood)."
    )
    parser.add_argument(
        "--blood-bin",
        type=Path,
        default=None,
        help="Path to Blood Tesseract CLI binary supporting standard flags: <bin> <img|stdin> stdout --tessdata-dir DIR [-l LANG] [--oem 1] --psm N",
    )
    parser.add_argument(
        "--cpp-only",
        action="store_true",
        help="Run C++ Tesseract 5.5.5 baseline only without invoking a Blood binary.",
    )
    parser.add_argument(
        "--cpp-bin",
        default="tesseract",
        help="C++ Tesseract executable name or path (default: tesseract).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to Phase 4 page manifest JSON (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--tessdata-dir",
        action="append",
        default=[],
        help="Additional directory to search for <lang>.traineddata and osd.traineddata (may be repeated).",
    )
    parser.add_argument(
        "--traineddata",
        action="append",
        default=[],
        help="Explicit model override: <lang>=<path> or <path> (may be repeated).",
    )
    parser.add_argument(
        "--lang",
        default="",
        help="Comma-separated language filter (e.g. eng,fra,ara). Default: all available models.",
    )
    parser.add_argument(
        "--category",
        default="",
        help="Comma-separated category filter (synthetic,osd,scan). Default: all.",
    )
    parser.add_argument(
        "--psm",
        default="",
        help="Comma-separated PSM filter (e.g. 0,1,3,6,11). Default: all manifest PSMs + OSD (0).",
    )
    parser.add_argument(
        "--use-source-tif",
        action="store_true",
        help="For real scanned pages, pass the original .tif file instead of the converted 8-bit PNG.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Timing repetitions per case for median/mean latency measurement (default: 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of OCR test cases (0 = all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Path to write structured JSON report (default: {DEFAULT_OUT_JSON}).",
    )
    parser.add_argument(
        "--require-osd-pass",
        action="store_true",
        help="Fail with non-zero exit code if any evaluated OSD case fails orientation/rotate/script accuracy.",
    )
    parser.add_argument(
        "--max-blood-vs-cpp-cer",
        type=float,
        default=None,
        help="Optional strict threshold: fail if any Blood vs C++ normalized CER exceeds this fraction (e.g. 0.05).",
    )
    args = parser.parse_args()

    if not args.cpp_only and args.blood_bin is None:
        parser.error("Specify either --blood-bin PATH or --cpp-only.")
    if args.blood_bin is not None and not args.blood_bin.is_file():
        print(f"Error: Blood binary not found: {args.blood_bin}", file=sys.stderr)
        return 2
    if not args.manifest.is_file():
        print(
            f"Error: page manifest not found at {args.manifest}. "
            "Run `python3 tools/compare/gen_pages.py` first.",
            file=sys.stderr,
        )
        return 2

    search_dirs = (
        [Path(d).resolve() for d in args.tessdata_dir]
        + discover_common_tessdata_dirs()
        + DEFAULT_TESSDATA_DIRS
    )
    overrides = parse_traineddata_overrides(args.traineddata)
    lang_filter = {x.strip() for x in args.lang.split(",") if x.strip()}
    cat_filter = {x.strip() for x in args.category.split(",") if x.strip()}
    psm_filter: set[int] = set()
    if args.psm.strip():
        try:
            psm_filter = {int(x.strip()) for x in args.psm.split(",") if x.strip()}
        except ValueError:
            parser.error(f"Invalid --psm filter: {args.psm!r}")

    pages = load_pages(args.manifest, use_source_tif=args.use_source_tif)
    if not pages:
        print(f"Error: no pages listed in {args.manifest}.", file=sys.stderr)
        return 2

    all_langs = {p["lang"] for p in pages}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    ocr_results: list[dict[str, Any]] = []
    osd_results: list[dict[str, Any]] = []
    skipped_langs: dict[str, int] = {}
    failed_count = 0

    with tempfile.TemporaryDirectory(prefix="tessdata_phase4_") as merged_s:
        merged_dir = Path(merged_s)
        resolved_models = populate_merged_tessdata_dir(
            merged_dir, all_langs, overrides, search_dirs
        )

        # ---- 1. Full-page OCR cases ----
        ocr_queue: list[tuple[dict[str, Any], int]] = []
        for page in pages:
            if cat_filter and page["category"] not in cat_filter:
                continue
            if lang_filter and page["lang"] not in lang_filter:
                continue
            if page["lang"] not in resolved_models:
                skipped_langs[page["lang"]] = skipped_langs.get(page["lang"], 0) + 1
                continue
            if not page["image"].is_file():
                print(f"[warn] image missing for {page['id']}: {page['image']}", file=sys.stderr)
                continue
            for psm in page["eval_psms"]:
                if psm == 0:
                    continue
                if psm_filter and psm not in psm_filter:
                    continue
                ocr_queue.append((page, psm))
                if args.limit > 0 and len(ocr_queue) >= args.limit:
                    break
            if args.limit > 0 and len(ocr_queue) >= args.limit:
                break

        for page, psm in ocr_queue:
            sid = page["id"]
            lang = page["lang"]
            img_path = page["image"]
            truth = page["truth"]
            case_id = f"{sid}@psm{psm}"
            errors: list[str] = []

            if psm == 1 and "osd" not in resolved_models:
                errors.append("osd.traineddata not found for --psm 1")

            cpp_cmd = [
                args.cpp_bin,
                str(img_path),
                "stdout",
                "--tessdata-dir",
                str(merged_dir),
                "-l",
                lang,
                "--oem",
                "1",
                "--psm",
                str(psm),
            ]
            cpp_perf = run_measured_repeated(cpp_cmd, runs=args.runs)
            if cpp_perf["returncode"] != 0:
                errors.append(
                    f"cpp tesseract exited {cpp_perf['returncode']}: {cpp_perf['stderr'].strip()}"
                )
            cpp_text = normalize_raw(cpp_perf["stdout"])
            cpp_vs_truth = text_metrics(truth, cpp_text)

            rec: dict[str, Any] = {
                "id": sid,
                "case_id": case_id,
                "category": page["category"],
                "lang": lang,
                "layout": page["layout"],
                "rtl": page["rtl"],
                "psm": psm,
                "image": str(img_path),
                "source_file": page["source_file"],
                "model": str(resolved_models[lang]),
                "cpp": {
                    "perf": strip_io_fields(cpp_perf),
                    "text": cpp_text,
                    "vs_truth": cpp_vs_truth,
                },
            }

            if not args.cpp_only and args.blood_bin is not None:
                blood_cmd = [
                    str(args.blood_bin),
                    str(img_path),
                    "stdout",
                    "--tessdata-dir",
                    str(merged_dir),
                    "-l",
                    lang,
                    "--oem",
                    "1",
                    "--psm",
                    str(psm),
                ]
                blood_perf = run_measured_repeated(blood_cmd, runs=args.runs)
                if blood_perf["returncode"] != 0:
                    errors.append(
                        f"blood exited {blood_perf['returncode']}: {blood_perf['stderr'].strip()}"
                    )
                blood_text = normalize_raw(blood_perf["stdout"])
                b_vs_truth = text_metrics(truth, blood_text)
                b_vs_cpp = text_metrics(cpp_text, blood_text)
                if (
                    args.max_blood_vs_cpp_cer is not None
                    and b_vs_cpp["cer"] > args.max_blood_vs_cpp_cer
                ):
                    errors.append(
                        f"blood_vs_cpp CER={b_vs_cpp['cer']:.4f} exceeds {args.max_blood_vs_cpp_cer}"
                    )
                rec["blood"] = {
                    "perf": strip_io_fields(blood_perf),
                    "text": blood_text,
                    "vs_truth": b_vs_truth,
                    "vs_cpp": b_vs_cpp,
                }

            rec["errors"] = errors
            if errors:
                failed_count += 1
            ocr_results.append(rec)

        # ---- 2. OSD (--psm 0) cases ----
        run_osd = (not psm_filter) or (0 in psm_filter)
        if run_osd:
            osd_pages = [
                p
                for p in pages
                if p["eval_osd"]
                and p.get("osd_expected")
                and (not cat_filter or p["category"] in cat_filter)
                and (not lang_filter or p["lang"] in lang_filter)
            ]
            for page in osd_pages:
                sid = page["id"]
                img_path = page["image"]
                expected = page["osd_expected"]
                errors = []

                if not img_path.is_file():
                    errors.append(f"missing image {img_path}")
                if "osd" not in resolved_models:
                    errors.append("osd.traineddata not found in tessdata search paths")

                if errors:
                    failed_count += 1
                    osd_results.append(
                        {
                            "id": sid,
                            "lang": page["lang"],
                            "rtl": page["rtl"],
                            "rotation_cw_deg": page["rotation_cw_deg"],
                            "image": str(img_path),
                            "expected": expected,
                            "cpp": {
                                "perf": {},
                                "parsed": parse_osd_output("", ""),
                                "eval": evaluate_osd(parse_osd_output("", ""), expected),
                            },
                            "errors": errors,
                        }
                    )
                    continue

                cpp_osd_cmd = [
                    args.cpp_bin,
                    str(img_path),
                    "stdout",
                    "--tessdata-dir",
                    str(merged_dir),
                    "--psm",
                    "0",
                ]
                cpp_perf = run_measured_repeated(cpp_osd_cmd, runs=args.runs)
                if cpp_perf["returncode"] != 0:
                    errors.append(
                        f"cpp osd exited {cpp_perf['returncode']}: {cpp_perf['stderr'].strip()}"
                    )
                cpp_parsed = parse_osd_output(cpp_perf["stdout"], cpp_perf["stderr"])
                cpp_eval = evaluate_osd(cpp_parsed, expected)
                if not cpp_eval["parsed_complete"]:
                    errors.append(f"cpp osd output incomplete: {cpp_parsed}")
                elif args.require_osd_pass and not cpp_eval["all_ok"]:
                    errors.append(f"cpp osd mismatch: got {cpp_parsed}, expected {expected}")

                osd_rec: dict[str, Any] = {
                    "id": sid,
                    "lang": page["lang"],
                    "rtl": page["rtl"],
                    "rotation_cw_deg": page["rotation_cw_deg"],
                    "image": str(img_path),
                    "model": str(resolved_models["osd"]),
                    "expected": expected,
                    "cpp": {
                        "perf": strip_io_fields(cpp_perf),
                        "parsed": cpp_parsed,
                        "eval": cpp_eval,
                        "raw_output": f"{cpp_perf['stdout']}\n{cpp_perf['stderr']}".strip(),
                    },
                }

                if not args.cpp_only and args.blood_bin is not None:
                    blood_osd_cmd = [
                        str(args.blood_bin),
                        str(img_path),
                        "stdout",
                        "--tessdata-dir",
                        str(merged_dir),
                        "--psm",
                        "0",
                    ]
                    blood_perf = run_measured_repeated(blood_osd_cmd, runs=args.runs)
                    if blood_perf["returncode"] != 0:
                        errors.append(
                            f"blood osd exited {blood_perf['returncode']}: {blood_perf['stderr'].strip()}"
                        )
                    blood_parsed = parse_osd_output(blood_perf["stdout"], blood_perf["stderr"])
                    blood_eval = evaluate_osd(blood_parsed, expected)
                    if not blood_eval["parsed_complete"]:
                        errors.append(f"blood osd output incomplete: {blood_parsed}")
                    elif args.require_osd_pass and not blood_eval["all_ok"]:
                        errors.append(
                            f"blood osd mismatch: got {blood_parsed}, expected {expected}"
                        )
                    matches_cpp = (
                        blood_parsed["orientation_deg"] == cpp_parsed["orientation_deg"]
                        and blood_parsed["rotate_deg"] == cpp_parsed["rotate_deg"]
                        and (blood_parsed["script"] or "").lower()
                        == (cpp_parsed["script"] or "").lower()
                    )
                    osd_rec["blood"] = {
                        "perf": strip_io_fields(blood_perf),
                        "parsed": blood_parsed,
                        "eval": blood_eval,
                        "matches_cpp": matches_cpp,
                        "raw_output": f"{blood_perf['stdout']}\n{blood_perf['stderr']}".strip(),
                    }

                osd_rec["errors"] = errors
                if errors:
                    failed_count += 1
                osd_results.append(osd_rec)

        resolved_models_json = {k: str(v) for k, v in sorted(resolved_models.items())}

    if not ocr_results and not osd_results:
        print(
            f"Error: no runnable Phase 4 cases matched filters/models (skipped_langs={skipped_langs}).",
            file=sys.stderr,
        )
        return 2

    # ---- Aggregate OCR summary ----
    by_lang: dict[str, Any] = {}
    for lang in sorted({r["lang"] for r in ocr_results}):
        by_lang[lang] = build_group_summary(
            [r for r in ocr_results if r["lang"] == lang], args.cpp_only
        )

    by_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in ocr_results}):
        by_category[cat] = build_group_summary(
            [r for r in ocr_results if r["category"] == cat], args.cpp_only
        )

    by_psm: dict[str, Any] = {}
    for psm in sorted({r["psm"] for r in ocr_results}):
        by_psm[str(psm)] = build_group_summary(
            [r for r in ocr_results if r["psm"] == psm], args.cpp_only
        )

    ocr_overall = build_group_summary(ocr_results, args.cpp_only)
    ocr_failed = sum(1 for r in ocr_results if r["errors"])
    ocr_summary: dict[str, Any] = {
        "total_cases": len(ocr_results),
        "passed_cases": len(ocr_results) - ocr_failed,
        "failed_cases": ocr_failed,
        "cpp_vs_truth": ocr_overall["cpp_vs_truth"],
        "cpp_perf": ocr_overall["cpp_perf"],
        "by_lang": by_lang,
        "by_category": by_category,
        "by_psm": by_psm,
    }
    if not args.cpp_only:
        ocr_summary["blood_vs_truth"] = ocr_overall["blood_vs_truth"]
        ocr_summary["blood_vs_cpp"] = ocr_overall["blood_vs_cpp"]
        ocr_summary["blood_perf"] = ocr_overall["blood_perf"]

    # ---- Aggregate OSD summary ----
    osd_failed = sum(1 for r in osd_results if r["errors"])
    osd_summary: dict[str, Any] = {
        "total_cases": len(osd_results),
        "passed_cases": len(osd_results) - osd_failed,
        "failed_cases": osd_failed,
        "cpp_exact_matches": sum(1 for r in osd_results if r["cpp"]["eval"]["all_ok"]),
        "cpp_orientation_matches": sum(
            1 for r in osd_results if r["cpp"]["eval"]["orientation_ok"]
        ),
        "cpp_rotate_matches": sum(1 for r in osd_results if r["cpp"]["eval"]["rotate_ok"]),
        "cpp_script_matches": sum(1 for r in osd_results if r["cpp"]["eval"]["script_ok"]),
        "cpp_perf": aggregate_perf([r["cpp"]["perf"] for r in osd_results if r["cpp"].get("perf")]),
    }
    if not args.cpp_only:
        b_osd = [r["blood"] for r in osd_results if "blood" in r]
        osd_summary["blood_exact_matches"] = sum(1 for b in b_osd if b["eval"]["all_ok"])
        osd_summary["blood_orientation_matches"] = sum(
            1 for b in b_osd if b["eval"]["orientation_ok"]
        )
        osd_summary["blood_rotate_matches"] = sum(1 for b in b_osd if b["eval"]["rotate_ok"])
        osd_summary["blood_script_matches"] = sum(1 for b in b_osd if b["eval"]["script_ok"])
        osd_summary["blood_matches_cpp"] = sum(1 for b in b_osd if b.get("matches_cpp"))
        osd_summary["blood_perf"] = aggregate_perf([b["perf"] for b in b_osd if b.get("perf")])

    report: dict[str, Any] = {
        "schema_version": 1,
        "phase": 4,
        "cpp_only": args.cpp_only,
        "cpp_bin": args.cpp_bin,
        "blood_bin": str(args.blood_bin) if args.blood_bin else None,
        "manifest": str(args.manifest),
        "use_source_tif": args.use_source_tif,
        "runs": args.runs,
        "resolved_models": resolved_models_json,
        "skipped_langs": skipped_langs,
        "failed_count": failed_count,
        "ocr_summary": ocr_summary,
        "osd_summary": osd_summary,
        "ocr_results": ocr_results,
        "osd_results": osd_results,
    }

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nJSON report written to: {args.out}")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
