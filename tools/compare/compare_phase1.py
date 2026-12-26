#!/usr/bin/env python3
"""Phase 1 comparison harness: C++ Tesseract 5.5.5 vs Pure-Blood Tesseract.

Compares:
  - C++ reference oracle (`tools/compare/bin/ref_probe`) and `tesseract --oem 1 --psm 13`
  - Blood binary (`<blood-bin> --probe <traineddata> <image> <out_prefix> [--dump-layers] [--no-invert]`)

Supports `--cpp-only` mode to validate the harness, binary tensor format,
datasets, and C++ baselines before wiring up the Blood binary, plus
`--mode full|isolated|both` to compare both the full pipeline (PNG -> prescaled
-> input -> layers -> softmax -> text) and the isolated LSTM forward pass
starting from the exact same `.prescaled.pgm`.
"""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REF_PROBE = ROOT / "tools" / "compare" / "bin" / "ref_probe"
DEFAULT_GENERATED_MANIFEST = ROOT / "testdata" / "generated" / "lines" / "manifest.json"
DEFAULT_SCANS_MANIFEST = ROOT / "testdata" / "downloads" / "scans" / "manifest.json"
DEFAULT_OUT_JSON = ROOT / "tools" / "compare" / "out" / "phase1_report.json"
DEFAULT_RUNS_DIR = ROOT / "tools" / "compare" / "out" / "runs"

DEFAULT_TESSDATA_DIRS = [
    ROOT / "testdata" / "tessdata",
    Path("/usr/share/tessdata"),
    Path("/usr/share/tesseract-ocr/5/tessdata"),
    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
]

INT8_SCALE = 1.0 / 127.0


class NetworkIOTensor:
    __slots__ = ("int_mode", "batch", "height", "width", "total_t", "depth", "values", "raw_payload")

    def __init__(
        self,
        int_mode: bool,
        batch: int,
        height: int,
        width: int,
        total_t: int,
        depth: int,
        values: array,
        raw_payload: bytes,
    ) -> None:
        self.int_mode = int_mode
        self.batch = batch
        self.height = height
        self.width = width
        self.total_t = total_t
        self.depth = depth
        self.values = values
        self.raw_payload = raw_payload

    @property
    def shape(self) -> list[int]:
        return [self.batch, self.height, self.width, self.total_t, self.depth]

    @property
    def shape_str(self) -> str:
        return f"{self.batch}x{self.height}x{self.width}x{self.depth} (T={self.total_t})"


def read_network_io(path: Path) -> NetworkIOTensor:
    data = path.read_bytes()
    if len(data) < 24:
        raise ValueError(f"{path}: truncated NetworkIO header ({len(data)} bytes)")
    int_mode, batch, height, width, total_t, depth = struct.unpack_from("<6i", data, 0)
    if batch < 0 or height < 0 or width < 0 or total_t < 0 or depth < 0:
        raise ValueError(
            f"{path}: negative dimension in header "
            f"({batch}, {height}, {width}, {total_t}, {depth})"
        )
    count = total_t * depth
    payload = data[24:]
    if int_mode:
        if len(payload) != count:
            raise ValueError(f"{path}: expected {count} int8 bytes, got {len(payload)}")
        vals = array("b")
        vals.frombytes(payload)
    else:
        expected = count * 4
        if len(payload) != expected:
            raise ValueError(f"{path}: expected {expected} float32 bytes, got {len(payload)}")
        vals = array("f")
        vals.frombytes(payload)
        if sys.byteorder != "little":
            vals.byteswap()
    return NetworkIOTensor(
        int_mode=bool(int_mode),
        batch=batch,
        height=height,
        width=width,
        total_t=total_t,
        depth=depth,
        values=vals,
        raw_payload=payload,
    )


def _argmax_row(row: array) -> int:
    best_i = 0
    best_v = row[0]
    for idx, val in enumerate(row):
        if val > best_v:
            best_v = val
            best_i = idx
    return best_i


def compare_network_io(a: NetworkIOTensor, b: NetworkIOTensor) -> dict[str, Any]:
    shape_match = a.shape == b.shape
    int_mode_match = a.int_mode == b.int_mode
    result: dict[str, Any] = {
        "shape_a": a.shape,
        "shape_b": b.shape,
        "shape_match": shape_match,
        "int_mode_a": a.int_mode,
        "int_mode_b": b.int_mode,
        "int_mode_match": int_mode_match,
    }
    if not shape_match:
        result.update(
            {
                "max_abs_diff": None,
                "mean_abs_diff": None,
                "rmse": None,
                "argmax_agree_pct": None,
                "non_finite_a": None,
                "non_finite_b": None,
            }
        )
        return result

    n = len(a.values)
    if n == 0:
        result.update(
            {
                "max_abs_diff": 0.0,
                "mean_abs_diff": 0.0,
                "rmse": 0.0,
                "argmax_agree_pct": 100.0,
                "non_finite_a": 0,
                "non_finite_b": 0,
            }
        )
        if a.int_mode and b.int_mode:
            result["max_abs_int_diff"] = 0
        return result

    non_finite_a = 0 if a.int_mode else sum(1 for v in a.values if not math.isfinite(v))
    non_finite_b = 0 if b.int_mode else sum(1 for v in b.values if not math.isfinite(v))

    # Fast path for identical payloads with all-finite values.
    if int_mode_match and non_finite_a == 0 and non_finite_b == 0 and a.raw_payload == b.raw_payload:
        result.update(
            {
                "max_abs_diff": 0.0,
                "mean_abs_diff": 0.0,
                "rmse": 0.0,
                "argmax_agree_pct": 100.0,
                "non_finite_a": 0,
                "non_finite_b": 0,
            }
        )
        if a.int_mode and b.int_mode:
            result["max_abs_int_diff"] = 0
        return result

    scale_a = INT8_SCALE if a.int_mode else 1.0
    scale_b = INT8_SCALE if b.int_mode else 1.0
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    finite_pairs = 0
    max_int_diff = 0

    if a.int_mode and b.int_mode:
        for va, vb in zip(a.values, b.values):
            idiff = abs(va - vb)
            if idiff > max_int_diff:
                max_int_diff = idiff
            diff = idiff * INT8_SCALE
            if diff > max_abs:
                max_abs = diff
            sum_abs += diff
            sum_sq += diff * diff
        finite_pairs = n
    else:
        for va, vb in zip(a.values, b.values):
            fa = va * scale_a
            fb = vb * scale_b
            if not (math.isfinite(fa) and math.isfinite(fb)):
                continue
            diff = abs(fa - fb)
            if diff > max_abs:
                max_abs = diff
            sum_abs += diff
            sum_sq += diff * diff
            finite_pairs += 1

    if finite_pairs > 0:
        mean_abs = sum_abs / finite_pairs
        rmse = math.sqrt(sum_sq / finite_pairs)
    else:
        mean_abs = float("nan")
        rmse = float("nan")

    # Argmax agreement across all timesteps.
    total_t = a.total_t
    depth = a.depth
    agree = 0
    if total_t > 0 and depth > 0:
        if depth == 1:
            agree = total_t
        else:
            a_vals = a.values
            b_vals = b.values
            for t in range(total_t):
                base = t * depth
                end = base + depth
                row_a = a_vals[base:end]
                row_b = b_vals[base:end]
                if non_finite_a == 0 and non_finite_b == 0:
                    idx_a = row_a.index(max(row_a))
                    idx_b = row_b.index(max(row_b))
                else:
                    idx_a = _argmax_row(row_a)
                    idx_b = _argmax_row(row_b)
                if idx_a == idx_b:
                    agree += 1
        argmax_agree_pct = 100.0 * agree / total_t
    else:
        argmax_agree_pct = 100.0

    result.update(
        {
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "rmse": rmse,
            "argmax_agree_pct": argmax_agree_pct,
            "non_finite_a": non_finite_a,
            "non_finite_b": non_finite_b,
        }
    )
    if a.int_mode and b.int_mode:
        result["max_abs_int_diff"] = max_int_diff
    return result


def read_pgm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    n = len(data)
    pos = 0

    def next_token() -> bytes:
        nonlocal pos
        while pos < n:
            b = data[pos]
            if b in b" \t\r\n":
                pos += 1
            elif b == ord("#"):
                while pos < n and data[pos] != ord("\n"):
                    pos += 1
            else:
                break
        start = pos
        while pos < n and data[pos] not in b" \t\r\n#":
            pos += 1
        return data[start:pos]

    magic = next_token()
    if magic != b"P5":
        raise ValueError(f"{path}: expected P5 binary PGM, got {magic!r}")
    w = int(next_token())
    h = int(next_token())
    maxval = int(next_token())
    if maxval != 255:
        raise ValueError(f"{path}: unsupported PGM maxval {maxval}")
    if pos >= n or data[pos] not in b" \t\r\n":
        raise ValueError(f"{path}: missing whitespace delimiter after PGM header")
    pos += 1
    pixels = data[pos:]
    if len(pixels) != w * h:
        raise ValueError(f"{path}: expected {w * h} pixel bytes, got {len(pixels)}")
    return w, h, pixels


def compare_pgm(path_a: Path, path_b: Path) -> dict[str, Any]:
    wa, ha, pa = read_pgm(path_a)
    wb, hb, pb = read_pgm(path_b)
    shape_match = (wa == wb) and (ha == hb)
    out: dict[str, Any] = {
        "shape_a": [wa, ha],
        "shape_b": [wb, hb],
        "shape_match": shape_match,
    }
    if not shape_match:
        out.update({"max_abs_diff": None, "mean_abs_diff": None, "rmse": None, "exact_pct": None})
        return out
    if pa == pb:
        out.update({"max_abs_diff": 0, "mean_abs_diff": 0.0, "rmse": 0.0, "exact_pct": 100.0})
        return out
    n = len(pa)
    max_d = 0
    sum_d = 0
    sum_sq = 0
    exact = 0
    for xa, xb in zip(pa, pb):
        d = abs(xa - xb)
        if d == 0:
            exact += 1
        if d > max_d:
            max_d = d
        sum_d += d
        sum_sq += d * d
    out.update(
        {
            "max_abs_diff": max_d,
            "mean_abs_diff": sum_d / n if n else 0.0,
            "rmse": math.sqrt(sum_sq / n) if n else 0.0,
            "exact_pct": 100.0 * exact / n if n else 100.0,
        }
    )
    return out


def levenshtein(seq_a: list[Any], seq_b: list[Any]) -> int:
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a, 1):
        curr = [i] + [0] * len(seq_b)
        for j, cb in enumerate(seq_b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def text_metrics(ref: str, hyp: str) -> dict[str, Any]:
    ref_c = ref.strip()
    hyp_c = hyp.strip()
    c_edits = levenshtein(list(ref_c), list(hyp_c))
    c_len = len(ref_c)
    cer = (c_edits / c_len) if c_len > 0 else (0.0 if len(hyp_c) == 0 else 1.0)

    ref_w = ref_c.split()
    hyp_w = hyp_c.split()
    w_edits = levenshtein(ref_w, hyp_w)
    w_len = len(ref_w)
    wer = (w_edits / w_len) if w_len > 0 else (0.0 if len(hyp_w) == 0 else 1.0)

    return {
        "char_edits": c_edits,
        "char_ref_len": c_len,
        "cer": cer,
        "word_edits": w_edits,
        "word_ref_len": w_len,
        "wer": wer,
        "exact_match": ref_c == hyp_c,
    }


def parse_meta_txt(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {"layers": []}
    layers_by_idx: dict[int, dict[str, str]] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in raw_line:
            continue
        key, val = raw_line.split("=", 1)
        if key.startswith("layer_"):
            try:
                idx = int(key[len("layer_") :])
            except ValueError:
                meta[key] = val
                continue
            parts = val.split("|", 2)
            layers_by_idx[idx] = {
                "index": idx,
                "spec": parts[0] if len(parts) > 0 else "",
                "name": parts[1] if len(parts) > 1 else "",
                "shape": parts[2] if len(parts) > 2 else "",
            }
        else:
            meta[key] = val
    meta["layers"] = [layers_by_idx[i] for i in sorted(layers_by_idx)]
    return meta


def run_measured(cmd: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run a command and measure wall time (ms) and per-child peak RSS (KB) via os.wait4."""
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


def resolve_traineddata(
    lang: str, overrides: dict[str, Path], search_dirs: list[Path]
) -> Path | None:
    if lang in overrides:
        p = overrides[lang]
        return p if p.is_file() else None
    for d in search_dirs:
        cand = d / f"{lang}.traineddata"
        if cand.is_file():
            return cand
    return None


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


def load_samples(dataset: str, extra_manifests: list[str]) -> list[dict[str, Any]]:
    manifests: list[tuple[str, Path]] = []
    if extra_manifests:
        for m in extra_manifests:
            p = Path(m).resolve()
            manifests.append((p.parent.name, p))
    else:
        if dataset in ("generated", "all") and DEFAULT_GENERATED_MANIFEST.is_file():
            manifests.append(("generated", DEFAULT_GENERATED_MANIFEST))
        if dataset in ("scans", "all") and DEFAULT_SCANS_MANIFEST.is_file():
            manifests.append(("scans", DEFAULT_SCANS_MANIFEST))

    samples: list[dict[str, Any]] = []
    for ds_name, mpath in manifests:
        entries = json.loads(mpath.read_text(encoding="utf-8"))
        for entry in entries:
            img_path = Path(entry["image"])
            if not img_path.is_absolute():
                img_path = ROOT / img_path
            samples.append(
                {
                    "id": entry["id"],
                    "dataset": ds_name,
                    "lang": entry["lang"],
                    "image": img_path,
                    "truth": entry.get("truth", ""),
                    "rtl": bool(entry.get("rtl", False)),
                }
            )
    return samples


def compare_probe_outputs(
    prefix_a: Path,
    meta_a: dict[str, Any],
    prefix_b: Path,
    meta_b: dict[str, Any],
    dump_layers: bool,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    tensors: dict[str, Any] = {}

    # 1. Input tensor
    in_a = Path(f"{prefix_a}.input.bin")
    in_b = Path(f"{prefix_b}.input.bin")
    if in_a.is_file() and in_b.is_file():
        tensors["input"] = compare_network_io(read_network_io(in_a), read_network_io(in_b))
        if not tensors["input"]["shape_match"]:
            errors.append(f"input shape mismatch: {tensors['input']['shape_a']} vs {tensors['input']['shape_b']}")
    else:
        errors.append(f"missing input tensor ({in_a.exists()=}, {in_b.exists()=})")

    # 2. Per-layer tensors
    layer_comparisons: list[dict[str, Any]] = []
    if dump_layers:
        layers_a = meta_a.get("layers", [])
        layers_b = meta_b.get("layers", [])
        n_layers = max(len(layers_a), len(layers_b))
        for idx in range(n_layers):
            la = Path(f"{prefix_a}.layer_{idx}.bin")
            lb = Path(f"{prefix_b}.layer_{idx}.bin")
            info_a = layers_a[idx] if idx < len(layers_a) else {}
            info_b = layers_b[idx] if idx < len(layers_b) else {}
            entry: dict[str, Any] = {
                "index": idx,
                "spec_a": info_a.get("spec", ""),
                "name_a": info_a.get("name", ""),
                "spec_b": info_b.get("spec", ""),
                "name_b": info_b.get("name", ""),
            }
            if la.is_file() and lb.is_file():
                cmp_res = compare_network_io(read_network_io(la), read_network_io(lb))
                entry.update(cmp_res)
                if not cmp_res["shape_match"]:
                    errors.append(
                        f"layer_{idx} shape mismatch: {cmp_res['shape_a']} vs {cmp_res['shape_b']}"
                    )
            else:
                entry["missing"] = True
                errors.append(f"missing layer_{idx} tensor ({la.exists()=}, {lb.exists()=})")
            layer_comparisons.append(entry)
    tensors["layers"] = layer_comparisons

    # 3. Output softmax tensor
    out_a = Path(f"{prefix_a}.output.bin")
    out_b = Path(f"{prefix_b}.output.bin")
    if out_a.is_file() and out_b.is_file():
        tensors["output"] = compare_network_io(read_network_io(out_a), read_network_io(out_b))
        if not tensors["output"]["shape_match"]:
            errors.append(
                f"output shape mismatch: {tensors['output']['shape_a']} vs {tensors['output']['shape_b']}"
            )
    else:
        errors.append(f"missing output tensor ({out_a.exists()=}, {out_b.exists()=})")

    # 4. Prescaled grayscale image (if both produced .prescaled.pgm)
    pgm_a = Path(f"{prefix_a}.prescaled.pgm")
    pgm_b = Path(f"{prefix_b}.prescaled.pgm")
    if pgm_a.is_file() and pgm_b.is_file():
        tensors["prescaled_pgm"] = compare_pgm(pgm_a, pgm_b)

    return tensors, errors


def verify_cpp_self_consistency(
    cpp_prefix: Path, cpp_meta: dict[str, Any], dump_layers: bool
) -> tuple[dict[str, Any], list[str]]:
    """Validate C++ probe dumps internally: parse all tensors and check layer_last == output."""
    errors: list[str] = []
    summary: dict[str, Any] = {}

    in_path = Path(f"{cpp_prefix}.input.bin")
    out_path = Path(f"{cpp_prefix}.output.bin")
    pgm_path = Path(f"{cpp_prefix}.prescaled.pgm")

    in_t = read_network_io(in_path)
    out_t = read_network_io(out_path)
    summary["input_shape"] = in_t.shape
    summary["input_int_mode"] = in_t.int_mode
    summary["output_shape"] = out_t.shape
    summary["output_int_mode"] = out_t.int_mode

    if pgm_path.is_file():
        w, h, _ = read_pgm(pgm_path)
        summary["prescaled_pgm_shape"] = [w, h]
    else:
        errors.append(f"missing {pgm_path}")

    if dump_layers:
        layers = cpp_meta.get("layers", [])
        summary["num_layers"] = len(layers)
        if not layers:
            errors.append("no layers recorded in meta.txt despite --dump-layers")
        else:
            last_tensor = None
            for info in layers:
                lp = Path(f"{cpp_prefix}.layer_{info['index']}.bin")
                if not lp.is_file():
                    errors.append(f"missing {lp}")
                    continue
                lt = read_network_io(lp)
                last_tensor = lt
            if last_tensor is not None:
                last_vs_out = compare_network_io(last_tensor, out_t)
                summary["layer_last_vs_output"] = last_vs_out
                if not last_vs_out["shape_match"] or last_vs_out["max_abs_diff"] != 0.0:
                    errors.append(
                        f"layer_last != output (max_abs_diff={last_vs_out['max_abs_diff']})"
                    )
    return summary, errors


def aggregate_text_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {
            "count": 0,
            "cer_micro": None,
            "cer_mean": None,
            "wer_micro": None,
            "wer_mean": None,
            "exact_matches": 0,
        }
    tot_c_edits = sum(m["char_edits"] for m in items)
    tot_c_len = sum(m["char_ref_len"] for m in items)
    tot_w_edits = sum(m["word_edits"] for m in items)
    tot_w_len = sum(m["word_ref_len"] for m in items)
    return {
        "count": len(items),
        "cer_micro": (tot_c_edits / tot_c_len) if tot_c_len > 0 else 0.0,
        "cer_mean": statistics.fmean(m["cer"] for m in items),
        "wer_micro": (tot_w_edits / tot_w_len) if tot_w_len > 0 else 0.0,
        "wer_mean": statistics.fmean(m["wer"] for m in items),
        "exact_matches": sum(1 for m in items if m["exact_match"]),
    }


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


def fmt_float(val: float | None, fmt: str = ".4g") -> str:
    if val is None:
        return "-"
    if math.isnan(val):
        return "NaN"
    return format(val, fmt)


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.2f}%"


def print_table(report: dict[str, Any]) -> None:
    cpp_only = report["cpp_only"]
    mode = report["mode"]
    results = report["samples"]

    print(
        f"\nPhase 1 Comparison Report  "
        f"(mode={'cpp-only' if cpp_only else 'cpp-vs-blood'}, pipeline={mode}, "
        f"samples={len(results)}, runs={report['runs']})"
    )

    if cpp_only:
        hdr = (
            f"{'Sample':<24} {'Lang':<4} {'DS':<4} "
            f"{'Probe(ms)':>9} {'RSS(KB)':>8} {'Tess(ms)':>9} "
            f"{'Greedy CER':>10} {'Tess CER':>9} {'Layers':>6} {'Status':<8}"
        )
        bar_len = len(hdr)
        print("=" * bar_len)
        print(hdr)
        print("-" * bar_len)
        for r in results:
            lang = r["lang"] + ("*" if r["rtl"] else "")
            ds = r["dataset"][:4]
            p_ms = fmt_float(r["cpp_probe"]["perf"]["wall_ms_median"], ".1f")
            p_rss = str(r["cpp_probe"]["perf"]["maxrss_kb"] or "-")
            t_ms = fmt_float(r["cpp_tesseract"]["perf"]["wall_ms_median"], ".1f")
            g_cer = fmt_pct(r["cpp_probe"]["vs_truth"]["cer"])
            t_cer = fmt_pct(r["cpp_tesseract"]["vs_truth"]["cer"])
            nl = str(r["cpp_self_check"].get("num_layers", "-"))
            status = "OK" if not r["errors"] else "FAIL"
            print(
                f"{r['id']:<24} {lang:<4} {ds:<4} "
                f"{p_ms:>9} {p_rss:>8} {t_ms:>9} "
                f"{g_cer:>10} {t_cer:>9} {nl:>6} {status:<8}"
            )
    else:
        hdr = (
            f"{'Sample':<22} {'Lang':<4} "
            f"{'InMaxD':>8} {'OutMaxD':>8} {'ArgMax%':>8} "
            f"{'vsCppCER':>8} {'BldCER':>7} "
            f"{'C++ms':>7} {'Bldms':>7} {'C++KB':>7} {'BldKB':>7} {'St':<4}"
        )
        bar_len = len(hdr)
        print("=" * bar_len)
        print(hdr)
        print("-" * bar_len)
        for r in results:
            lang = r["lang"] + ("*" if r["rtl"] else "")
            cmp_key = "isolated_compare" if mode == "isolated" else "full_compare"
            cmp_block = r.get(cmp_key) or {}
            tensors = cmp_block.get("tensors") or {}
            in_d = fmt_float((tensors.get("input") or {}).get("max_abs_diff"), ".2e")
            out_t = tensors.get("output") or {}
            out_d = fmt_float(out_t.get("max_abs_diff"), ".2e")
            arg_p = fmt_float(out_t.get("argmax_agree_pct"), ".1f")
            vs_cpp = fmt_pct((cmp_block.get("blood_vs_cpp_greedy") or {}).get("cer"))
            bld_cer = fmt_pct((cmp_block.get("blood_vs_truth") or {}).get("cer"))
            c_ms = fmt_float(r["cpp_probe"]["perf"]["wall_ms_median"], ".1f")
            b_perf = cmp_block.get("blood_perf") or {}
            b_ms = fmt_float(b_perf.get("wall_ms_median"), ".1f")
            c_kb = str(r["cpp_probe"]["perf"]["maxrss_kb"] or "-")
            b_kb = str(b_perf.get("maxrss_kb") or "-")
            st = "OK" if not r["errors"] else "FAIL"
            print(
                f"{r['id']:<22} {lang:<4} "
                f"{in_d:>8} {out_d:>8} {arg_p:>8} "
                f"{vs_cpp:>8} {bld_cer:>7} "
                f"{c_ms:>7} {b_ms:>7} {c_kb:>7} {b_kb:>7} {st:<4}"
            )

    print("=" * bar_len)
    agg = report["summary"]
    print(
        f"C++ ref_probe : median={fmt_float(agg['cpp_probe_perf']['wall_ms_median'], '.1f')} ms, "
        f"mean={fmt_float(agg['cpp_probe_perf']['wall_ms_mean'], '.1f')} ms, "
        f"peak RSS={agg['cpp_probe_perf']['maxrss_kb_peak']} KB"
    )
    print(
        f"C++ tesseract : median={fmt_float(agg['cpp_tesseract_perf']['wall_ms_median'], '.1f')} ms, "
        f"mean={fmt_float(agg['cpp_tesseract_perf']['wall_ms_mean'], '.1f')} ms, "
        f"peak RSS={agg['cpp_tesseract_perf']['maxrss_kb_peak']} KB"
    )
    if not cpp_only and "blood_full_perf" in agg and agg["blood_full_perf"]["count"]:
        bp = agg["blood_full_perf"]
        print(
            f"Blood (full)  : median={fmt_float(bp['wall_ms_median'], '.1f')} ms, "
            f"mean={fmt_float(bp['wall_ms_mean'], '.1f')} ms, "
            f"peak RSS={bp['maxrss_kb_peak']} KB"
        )
    if not cpp_only and "blood_isolated_perf" in agg and agg["blood_isolated_perf"]["count"]:
        bp = agg["blood_isolated_perf"]
        print(
            f"Blood (iso)   : median={fmt_float(bp['wall_ms_median'], '.1f')} ms, "
            f"mean={fmt_float(bp['wall_ms_mean'], '.1f')} ms, "
            f"peak RSS={bp['maxrss_kb_peak']} KB"
        )

    for lang, lsum in sorted(agg["by_lang"].items()):
        rtl_tag = " [RTL: raw greedy_text is visual-order pre-BiDi; compare Blood vs C++ greedy_text directly]" if lsum.get("has_rtl") else ""
        line = (
            f"Lang '{lang}' (n={lsum['count']}): "
            f"C++ greedy CER={fmt_pct(lsum['cpp_greedy_vs_truth']['cer_micro'])} "
            f"WER={fmt_pct(lsum['cpp_greedy_vs_truth']['wer_micro'])} | "
            f"C++ tess CER={fmt_pct(lsum['cpp_tesseract_vs_truth']['cer_micro'])} "
            f"WER={fmt_pct(lsum['cpp_tesseract_vs_truth']['wer_micro'])}"
        )
        if lsum.get("cpp_greedy_vs_truth_reversed"):
            line += f" | C++ greedy vs rev-truth CER={fmt_pct(lsum['cpp_greedy_vs_truth_reversed']['cer_micro'])}"
        if not cpp_only and lsum.get("blood_vs_cpp_greedy"):
            line += (
                f" | Blood vs C++ greedy CER={fmt_pct(lsum['blood_vs_cpp_greedy']['cer_micro'])}"
                f" WER={fmt_pct(lsum['blood_vs_cpp_greedy']['wer_micro'])}"
            )
            if lsum.get("max_output_diff") is not None:
                line += (
                    f" | max_out_diff={lsum['max_output_diff']:.3e}"
                    f" min_argmax={lsum['min_output_argmax_pct']:.2f}%"
                )
            if lsum.get("isolated_max_output_diff") is not None and mode == "both":
                line += (
                    f" | iso_max_out_diff={lsum['isolated_max_output_diff']:.3e}"
                    f" iso_min_argmax={lsum['isolated_min_output_argmax_pct']:.2f}%"
                )
        print(line + rtl_tag)

    if report["skipped_langs"]:
        for lang, count in sorted(report["skipped_langs"].items()):
            print(f"Skipped {count} '{lang}' sample(s): {lang}.traineddata not found in tessdata search paths.")
    if report["failed_count"] > 0:
        print(f"\nFAILURES ({report['failed_count']} sample(s)):")
        for r in results:
            if r["errors"]:
                print(f"  - {r['id']}: {'; '.join(r['errors'])}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1 activation & text comparison harness (C++ Tesseract 5.5.5 vs Blood)."
    )
    parser.add_argument(
        "--blood-bin",
        type=Path,
        default=None,
        help="Path to Blood CLI binary supporting: <bin> --probe <traineddata> <image> <out_prefix> [--dump-layers] [--no-invert]",
    )
    parser.add_argument(
        "--cpp-only",
        action="store_true",
        help="Validate C++ Tesseract 5.5.5 oracle (ref_probe + tesseract) without running a Blood binary.",
    )
    parser.add_argument(
        "--ref-probe",
        type=Path,
        default=DEFAULT_REF_PROBE,
        help=f"Path to compiled C++ ref_probe binary (default: {DEFAULT_REF_PROBE}).",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "isolated", "both"],
        default="full",
        help="Comparison pipeline mode: full (from PNG), isolated (from C++ .prescaled.pgm), or both (default: full).",
    )
    parser.add_argument(
        "--dataset",
        choices=["generated", "scans", "all"],
        default="all",
        help="Built-in dataset manifests to run (default: all).",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=[],
        help="Custom manifest JSON path(s) (overrides --dataset).",
    )
    parser.add_argument(
        "--lang",
        default="",
        help="Comma-separated language filter (e.g. eng,fra,ara). Default: all available models.",
    )
    parser.add_argument(
        "--tessdata-dir",
        action="append",
        default=[],
        help="Additional directory to search for <lang>.traineddata (may be repeated).",
    )
    parser.add_argument(
        "--traineddata",
        action="append",
        default=[],
        help="Explicit model override: <lang>=<path> or <path> (may be repeated).",
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help="Pass --no-invert to ref_probe and Blood binary.",
    )
    parser.add_argument(
        "--no-dump-layers",
        action="store_true",
        help="Skip per-layer activation dumps (only compare .input.bin and .output.bin).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Timing repetitions per sample for median/mean wall-clock measurement (default: 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of samples to execute (0 = all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Path to write JSON report (default: {DEFAULT_OUT_JSON}).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Directory for intermediate probe artifacts (default: {DEFAULT_RUNS_DIR}).",
    )
    parser.add_argument(
        "--max-output-diff",
        type=float,
        default=None,
        help="Optional strict threshold: fail if Blood vs C++ output max_abs_diff exceeds this value.",
    )
    args = parser.parse_args()

    if not args.cpp_only and args.blood_bin is None:
        parser.error("Specify either --blood-bin PATH or --cpp-only.")
    if args.blood_bin is not None and not args.blood_bin.is_file():
        print(f"Error: Blood binary not found: {args.blood_bin}", file=sys.stderr)
        return 2
    if not args.ref_probe.is_file():
        print(
            f"Error: ref_probe binary not found at {args.ref_probe}. Build it first (see tools/compare/README.md).",
            file=sys.stderr,
        )
        return 2

    dump_layers = not args.no_dump_layers
    search_dirs = [Path(d).resolve() for d in args.tessdata_dir] + DEFAULT_TESSDATA_DIRS
    overrides = parse_traineddata_overrides(args.traineddata)
    lang_filter = {x.strip() for x in args.lang.split(",") if x.strip()}

    all_samples = load_samples(args.dataset, args.manifest)
    if not all_samples:
        print(
            "Error: no test samples found. Run `python3 tools/compare/gen_lines.py` "
            "and/or `python3 tools/compare/fetch_open_scans.py` first.",
            file=sys.stderr,
        )
        return 2

    selected: list[tuple[dict[str, Any], Path]] = []
    skipped_langs: dict[str, int] = {}
    for sample in all_samples:
        lang = sample["lang"]
        if lang_filter and lang not in lang_filter:
            continue
        model = resolve_traineddata(lang, overrides, search_dirs)
        if model is None:
            skipped_langs[lang] = skipped_langs.get(lang, 0) + 1
            continue
        if not sample["image"].is_file():
            print(f"[warn] image missing for {sample['id']}: {sample['image']}", file=sys.stderr)
            continue
        selected.append((sample, model))
        if args.limit > 0 and len(selected) >= args.limit:
            break

    if not selected:
        print(
            f"Error: no runnable samples matched available models (skipped_langs={skipped_langs}).",
            file=sys.stderr,
        )
        return 2

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    probe_extra = []
    if dump_layers:
        probe_extra.append("--dump-layers")
    if args.no_invert:
        probe_extra.append("--no-invert")

    sample_reports: list[dict[str, Any]] = []
    failed_count = 0

    for sample, model_path in selected:
        sid = sample["id"]
        lang = sample["lang"]
        img_path = sample["image"]
        truth = sample["truth"]
        rtl = sample["rtl"]
        errors: list[str] = []

        sample_dir = args.runs_dir / sid
        sample_dir.mkdir(parents=True, exist_ok=True)
        cpp_prefix = sample_dir / "cpp"

        # 1. C++ ref_probe
        cpp_cmd = [str(args.ref_probe), str(model_path), str(img_path), str(cpp_prefix), *probe_extra]
        cpp_perf = run_measured_repeated(cpp_cmd, runs=args.runs)
        if cpp_perf["returncode"] != 0:
            errors.append(f"ref_probe exited {cpp_perf['returncode']}: {cpp_perf['stderr'].strip()}")
            sample_reports.append(
                {
                    "id": sid,
                    "dataset": sample["dataset"],
                    "lang": lang,
                    "rtl": rtl,
                    "image": str(img_path),
                    "model": str(model_path),
                    "truth": truth,
                    "cpp_probe": {"perf": cpp_perf},
                    "cpp_tesseract": {"perf": {}},
                    "cpp_self_check": {},
                    "errors": errors,
                }
            )
            failed_count += 1
            continue

        cpp_meta = parse_meta_txt(Path(f"{cpp_prefix}.meta.txt"))
        cpp_greedy = cpp_meta.get("greedy_text", "")
        cpp_rec = cpp_meta.get("rec_text", "")
        cpp_self_check, self_errs = verify_cpp_self_consistency(cpp_prefix, cpp_meta, dump_layers)
        errors.extend(self_errs)

        # 2. C++ tesseract CLI (--oem 1 --psm 13)
        tess_cmd = [
            "tesseract",
            str(img_path),
            "stdout",
            "--tessdata-dir",
            str(model_path.parent),
            "-l",
            model_path.stem,
            "--oem",
            "1",
            "--psm",
            "13",
        ]
        tess_perf = run_measured_repeated(tess_cmd, runs=args.runs)
        if tess_perf["returncode"] != 0:
            errors.append(f"tesseract exited {tess_perf['returncode']}: {tess_perf['stderr'].strip()}")
        tess_text = tess_perf["stdout"].strip()

        cpp_probe_record: dict[str, Any] = {
            "perf": {k: v for k, v in cpp_perf.items() if k not in ("stdout", "stderr")},
            "meta": {k: v for k, v in cpp_meta.items() if k != "layers"},
            "layers": cpp_meta.get("layers", []),
            "greedy_text": cpp_greedy,
            "rec_text": cpp_rec,
            "vs_truth": text_metrics(truth, cpp_greedy),
            "rec_vs_truth": text_metrics(truth, cpp_rec),
        }
        if rtl:
            cpp_probe_record["vs_truth_reversed"] = text_metrics(truth[::-1], cpp_greedy)
            cpp_probe_record["rtl_note"] = (
                "Phase 1 raw greedy_text is emitted before BiDi reordering (visual order for RTL models); "
                "compare Blood greedy_text directly against C++ greedy_text."
            )

        cpp_tess_record: dict[str, Any] = {
            "perf": {k: v for k, v in tess_perf.items() if k not in ("stdout", "stderr")},
            "text": tess_text,
            "vs_truth": text_metrics(truth, tess_text),
        }

        rec: dict[str, Any] = {
            "id": sid,
            "dataset": sample["dataset"],
            "lang": lang,
            "rtl": rtl,
            "image": str(img_path),
            "model": str(model_path),
            "truth": truth,
            "cpp_probe": cpp_probe_record,
            "cpp_tesseract": cpp_tess_record,
            "cpp_self_check": cpp_self_check,
        }

        prescaled_pgm = Path(f"{cpp_prefix}.prescaled.pgm")

        # Optional C++ isolated prescaled roundtrip check in --cpp-only mode when --mode isolated|both
        if args.cpp_only and args.mode in ("isolated", "both"):
            cpp_iso_prefix = sample_dir / "cpp_isolated"
            iso_cmd = [
                str(args.ref_probe),
                str(model_path),
                str(prescaled_pgm),
                str(cpp_iso_prefix),
                *probe_extra,
            ]
            iso_perf = run_measured_repeated(iso_cmd, runs=1)
            if iso_perf["returncode"] != 0:
                errors.append(f"ref_probe isolated failed: {iso_perf['stderr'].strip()}")
            else:
                iso_meta = parse_meta_txt(Path(f"{cpp_iso_prefix}.meta.txt"))
                iso_tensors, iso_errs = compare_probe_outputs(
                    cpp_prefix, cpp_meta, cpp_iso_prefix, iso_meta, dump_layers
                )
                errors.extend(f"cpp_isolated: {e}" for e in iso_errs)
                rec["cpp_isolated_roundtrip"] = {
                    "tensors": iso_tensors,
                    "vs_cpp_greedy": text_metrics(cpp_greedy, iso_meta.get("greedy_text", "")),
                }

        # 3. Blood binary comparison (full and/or isolated from .prescaled.pgm)
        if not args.cpp_only and args.blood_bin is not None:
            def run_blood_pass(tag: str, input_image: Path) -> dict[str, Any]:
                b_prefix = sample_dir / f"blood_{tag}"
                b_cmd = [
                    str(args.blood_bin),
                    "--probe",
                    str(model_path),
                    str(input_image),
                    str(b_prefix),
                    *probe_extra,
                ]
                b_perf = run_measured_repeated(b_cmd, runs=args.runs)
                block: dict[str, Any] = {
                    "input_image": str(input_image),
                    "blood_perf": {k: v for k, v in b_perf.items() if k not in ("stdout", "stderr")},
                }
                if b_perf["returncode"] != 0:
                    errors.append(
                        f"blood ({tag}) exited {b_perf['returncode']}: {b_perf['stderr'].strip()}"
                    )
                    return block
                b_meta_path = Path(f"{b_prefix}.meta.txt")
                if not b_meta_path.is_file():
                    errors.append(f"blood ({tag}) missing {b_meta_path}")
                    return block
                b_meta = parse_meta_txt(b_meta_path)
                b_greedy = b_meta.get("greedy_text", "")
                b_rec = b_meta.get("rec_text", "")
                tensors, t_errs = compare_probe_outputs(
                    cpp_prefix, cpp_meta, b_prefix, b_meta, dump_layers
                )
                errors.extend(f"{tag}: {e}" for e in t_errs)
                if args.max_output_diff is not None:
                    out_diff = (tensors.get("output") or {}).get("max_abs_diff")
                    if out_diff is None or math.isnan(out_diff) or out_diff > args.max_output_diff:
                        errors.append(
                            f"{tag}: output max_abs_diff={out_diff} exceeds threshold {args.max_output_diff}"
                        )
                block.update(
                    {
                        "blood_meta": {k: v for k, v in b_meta.items() if k != "layers"},
                        "blood_greedy_text": b_greedy,
                        "blood_rec_text": b_rec,
                        "blood_vs_truth": text_metrics(truth, b_greedy),
                        "blood_vs_cpp_greedy": text_metrics(cpp_greedy, b_greedy),
                        "blood_vs_cpp_tesseract": text_metrics(tess_text, b_greedy),
                        "tensors": tensors,
                    }
                )
                if b_rec:
                    block["blood_rec_vs_cpp_rec"] = text_metrics(cpp_rec, b_rec)
                if rtl:
                    block["blood_vs_truth_reversed"] = text_metrics(truth[::-1], b_greedy)
                return block

            if args.mode in ("full", "both"):
                rec["full_compare"] = run_blood_pass("full", img_path)
            if args.mode in ("isolated", "both"):
                rec["isolated_compare"] = run_blood_pass("isolated", prescaled_pgm)

        rec["errors"] = errors
        if errors:
            failed_count += 1
        sample_reports.append(rec)

    # Aggregate summary metrics
    by_lang: dict[str, Any] = {}
    langs_present = sorted({r["lang"] for r in sample_reports})
    for lang in langs_present:
        lr = [r for r in sample_reports if r["lang"] == lang and "vs_truth" in r["cpp_probe"]]
        has_rtl = any(r["rtl"] for r in lr)
        entry: dict[str, Any] = {
            "count": len(lr),
            "has_rtl": has_rtl,
            "cpp_greedy_vs_truth": aggregate_text_metrics([r["cpp_probe"]["vs_truth"] for r in lr]),
            "cpp_rec_vs_truth": aggregate_text_metrics([r["cpp_probe"]["rec_vs_truth"] for r in lr]),
            "cpp_tesseract_vs_truth": aggregate_text_metrics(
                [r["cpp_tesseract"]["vs_truth"] for r in lr]
            ),
        }
        if has_rtl:
            rev_metrics = [
                r["cpp_probe"]["vs_truth_reversed"]
                for r in lr
                if "vs_truth_reversed" in r["cpp_probe"]
            ]
            entry["cpp_greedy_vs_truth_reversed"] = aggregate_text_metrics(rev_metrics)

        if not args.cpp_only:
            def summarize_blood_key(cmp_key: str) -> tuple[dict[str, Any], dict[str, Any], float | None, float | None]:
                b_vs_cpp = [
                    r[cmp_key]["blood_vs_cpp_greedy"]
                    for r in lr
                    if cmp_key in r and "blood_vs_cpp_greedy" in r[cmp_key]
                ]
                b_vs_truth = [
                    r[cmp_key]["blood_vs_truth"]
                    for r in lr
                    if cmp_key in r and "blood_vs_truth" in r[cmp_key]
                ]
                out_diffs = [
                    r[cmp_key]["tensors"]["output"]["max_abs_diff"]
                    for r in lr
                    if cmp_key in r
                    and "tensors" in r[cmp_key]
                    and "output" in r[cmp_key]["tensors"]
                    and r[cmp_key]["tensors"]["output"]["max_abs_diff"] is not None
                ]
                out_argmax = [
                    r[cmp_key]["tensors"]["output"]["argmax_agree_pct"]
                    for r in lr
                    if cmp_key in r
                    and "tensors" in r[cmp_key]
                    and "output" in r[cmp_key]["tensors"]
                    and r[cmp_key]["tensors"]["output"]["argmax_agree_pct"] is not None
                ]
                return (
                    aggregate_text_metrics(b_vs_cpp),
                    aggregate_text_metrics(b_vs_truth),
                    max(out_diffs) if out_diffs else None,
                    min(out_argmax) if out_argmax else None,
                )

            primary_key = "isolated_compare" if args.mode == "isolated" else "full_compare"
            b_cpp, b_truth, max_d, min_am = summarize_blood_key(primary_key)
            entry["blood_vs_cpp_greedy"] = b_cpp
            entry["blood_vs_truth"] = b_truth
            entry["max_output_diff"] = max_d
            entry["min_output_argmax_pct"] = min_am
            if args.mode == "both":
                iso_cpp, iso_truth, iso_max_d, iso_min_am = summarize_blood_key("isolated_compare")
                entry["blood_isolated_vs_cpp_greedy"] = iso_cpp
                entry["blood_isolated_vs_truth"] = iso_truth
                entry["isolated_max_output_diff"] = iso_max_d
                entry["isolated_min_output_argmax_pct"] = iso_min_am
        by_lang[lang] = entry

    summary: dict[str, Any] = {
        "total_samples": len(sample_reports),
        "passed_samples": len(sample_reports) - failed_count,
        "failed_samples": failed_count,
        "cpp_probe_perf": aggregate_perf([r["cpp_probe"]["perf"] for r in sample_reports]),
        "cpp_tesseract_perf": aggregate_perf([r["cpp_tesseract"]["perf"] for r in sample_reports]),
        "by_lang": by_lang,
    }
    if not args.cpp_only:
        summary["blood_full_perf"] = aggregate_perf(
            [
                r["full_compare"]["blood_perf"]
                for r in sample_reports
                if "full_compare" in r and "blood_perf" in r["full_compare"]
            ]
        )
        summary["blood_isolated_perf"] = aggregate_perf(
            [
                r["isolated_compare"]["blood_perf"]
                for r in sample_reports
                if "isolated_compare" in r and "blood_perf" in r["isolated_compare"]
            ]
        )

    report = {
        "schema_version": 1,
        "cpp_only": args.cpp_only,
        "mode": args.mode,
        "runs": args.runs,
        "dump_layers": dump_layers,
        "no_invert": args.no_invert,
        "ref_probe": str(args.ref_probe),
        "blood_bin": str(args.blood_bin) if args.blood_bin else None,
        "skipped_langs": skipped_langs,
        "failed_count": failed_count,
        "summary": summary,
        "samples": sample_reports,
    }

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_table(report)
    print(f"\nJSON report written to: {args.out}")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
