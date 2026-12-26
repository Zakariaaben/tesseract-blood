#!/usr/bin/env python3
"""Phase 2 comparison: full single-line recognition, C++ Tesseract 5.5.5 vs pure-Blood.

Runs both command lines on the same line images with the same models:

  tesseract     <image> stdout -l LANG --tessdata-dir DIR --oem 1 --psm 13
  <blood-bin>   <image> stdout -l LANG --tessdata-dir DIR --psm 13

The cases are every English, French, and Arabic sample in its own language, then the same
samples with several languages loaded, then white- and blacklists and user words. For each group
it reports CER and WER against the ground truth and against each other, wall-clock latency, and
peak RSS. These runs are strictly sequential, alternating between the two programs, so that
timings are comparable.

Two known differences in what the recognizers get to see are then ruled out by further runs,
which are not timed:

  whole line   The reference passes --psm to its main language only. Each further language keeps
               the default mode and reads a crop around the detected text row, which needs page
               layout to reproduce. A config file sets the mode for all languages.
  isolated     Both programs read the line as scaled by the reference (through ref_probe), so
               differences in image scaling do not show.

Text is compared in reading order. Direction marks (U+200E, U+200F), which both programs print
but the ground truth lacks, count only when comparing the programs with each other.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

from compare_phase1 import (
    DEFAULT_REF_PROBE,
    DEFAULT_TESSDATA_DIRS,
    ROOT,
    resolve_traineddata,
    run_measured,
    text_metrics,
)

DEFAULT_OUT_JSON = ROOT / "tools" / "compare" / "out" / "phase2_report.json"
MANIFESTS = {
    "generated": Path("generated") / "lines" / "manifest.json",
    "scans": Path("downloads") / "scans" / "manifest.json",
}
LANGUAGE_NAMES = {"eng": "English", "fra": "French", "ara": "Arabic (reading order)"}
DIRECTION_MARKS = str.maketrans("", "", "\u200e\u200f")
DIGITS = "0123456789"
PARALLEL_RUNS = 6
RUN_TIMEOUT_S = 60


def load_samples(testdata: Path) -> list[dict[str, Any]]:
    samples = []
    for dataset, relative in MANIFESTS.items():
        manifest = testdata / relative
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            samples.append(
                {
                    "id": entry["id"],
                    "dataset": dataset,
                    "lang": entry["lang"],
                    "image": manifest.parent / Path(entry["image"]).name,
                    "truth": entry["truth"],
                }
            )
    return samples


def build_cases(samples: list[dict[str, Any]], user_words: Path) -> list[dict[str, Any]]:
    """Lists the runs to compare. Cases without a truth are only compared between programs."""
    cases = []

    def add(group: str, sample: dict[str, Any], lang: str, truth: str | None, *extra: str) -> None:
        cases.append(
            {
                "group": group,
                "id": sample["id"],
                "dataset": sample["dataset"],
                "lang": lang,
                "image": sample["image"],
                "truth": truth,
                "extra": list(extra),
            }
        )

    for lang, name in LANGUAGE_NAMES.items():
        for sample in samples:
            if sample["lang"] == lang:
                add(name, sample, lang, sample["truth"])
    for sample in samples:
        if sample["lang"] in ("eng", "fra"):
            add("eng+fra", sample, "eng+fra", sample["truth"])
    for sample in samples:
        if sample["lang"] == "ara" or sample["id"] in ("en_01_pangram", "en_02_digits"):
            add("eng+ara", sample, "eng+ara", sample["truth"])
    for sample in samples:
        # A whitelist without a space also removes the gaps between words.
        ascii_digits = "".join(c for c in sample["truth"] if c in DIGITS)
        if ascii_digits and sample["dataset"] == "generated" and sample["lang"] != "ara":
            whitelist = f"tessedit_char_whitelist={DIGITS}"
            add("whitelist 0-9", sample, sample["lang"], ascii_digits, "-c", whitelist)
    for sample in samples:
        if sample["id"] in ("en_01_pangram", "en_02_digits", "fr_01_accents"):
            add("blacklist eé0", sample, sample["lang"], None, "-c", "tessedit_char_blacklist=eé0")
    for sample in samples:
        if sample["id"].startswith("en_"):
            add("user words", sample, "eng", sample["truth"], "--user-words", str(user_words))
    return cases


def measure(command: list[str], runs: int) -> dict[str, Any]:
    results = [run_measured(command) for _ in range(runs)]
    failed = next((r for r in results if r["returncode"] != 0), None)
    texts = {r["stdout"] for r in results}
    return {
        "error": failed["stderr"].strip() if failed else None,
        "is_deterministic": len(texts) == 1,
        "text": results[-1]["stdout"].strip("\n\f"),
        "wall_ms": [r["wall_ms"] for r in results],
        "maxrss_kb": max(r["maxrss_kb"] for r in results),
    }


def run_text(command: list[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=True)
    return done.stdout.strip("\n\f")


def check_whole_line(case: dict[str, Any], blood: list[str], cpp: list[str], staging: Path) -> dict[str, Any]:
    """Runs C++ with the page mode set for all languages, against the text Blood already gave."""
    cpp_text = run_text([*cpp, str(staging / "raw-line")])
    return {"check": "whole line", "blood_text": case["blood"]["text"], "cpp_text": cpp_text}


def check_isolated(case: dict[str, Any], blood: list[str], cpp: list[str], staging: Path) -> dict[str, Any]:
    """Runs both programs on the line as C++ scales it for the case's main language."""
    main_language = case["lang"].split("+")[0]
    prefix = staging / f"{case['id']}-{main_language}-{case['number']}"
    model = staging / f"{main_language}.traineddata"
    run_text([str(DEFAULT_REF_PROBE), str(model), case["image"], str(prefix)])
    scaled = f"{prefix}.prescaled.pgm"
    return {
        "check": "isolated",
        "blood_text": run_text([blood[0], scaled, *blood[2:]]),
        "cpp_text": run_text([cpp[0], scaled, *cpp[2:], str(staging / "raw-line")]),
    }


def sum_rates(scored: list[dict[str, Any]]) -> dict[str, Any]:
    char_edits = sum(m["char_edits"] for m in scored)
    word_edits = sum(m["word_edits"] for m in scored)
    return {
        "samples": len(scored),
        "exact": sum(m["exact_match"] for m in scored),
        "char_edits": char_edits,
        "cer": char_edits / max(1, sum(m["char_ref_len"] for m in scored)),
        "word_edits": word_edits,
        "wer": word_edits / max(1, sum(m["word_ref_len"] for m in scored)),
    }


def score_group(cases: list[dict[str, Any]]) -> dict[str, Any]:
    def rates(key: str) -> dict[str, Any] | None:
        scored = [case[key] for case in cases if case[key] is not None]
        return sum_rates(scored) if scored else None

    def speed(program: str) -> dict[str, Any]:
        times = [ms for case in cases for ms in case[program]["wall_ms"]]
        return {
            "latency_ms_median": statistics.median(times),
            "latency_ms_mean": statistics.fmean(times),
            "peak_rss_kb": max(case[program]["maxrss_kb"] for case in cases),
        }

    return {
        "samples": len(cases),
        "blood_vs_cpp": rates("blood_vs_cpp"),
        "blood_vs_truth": rates("blood_vs_truth"),
        "cpp_vs_truth": rates("cpp_vs_truth"),
        "blood": speed("blood"),
        "cpp": speed("cpp"),
    }


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    def percent(rates: dict[str, Any] | None) -> str:
        return f"{100 * rates['cer']:6.2f} {100 * rates['wer']:6.2f}" if rates else f"{'-':>6} {'-':>6}"

    print(f"{'':24} {'':>9} {'Blood vs C++':>13} {'Blood vs GT':>13} {'C++ vs GT':>13}"
          f" {'Blood ms':>13} {'C++ ms':>13} {'peak RSS KB':>17}")
    print(f"{'group':24} {'identical':>9}" + f" {'CER%':>6} {'WER%':>6}" * 3
          + f" {'med':>6} {'mean':>6}" * 2 + f" {'Blood':>8} {'C++':>8}")
    for group, s in summary.items():
        same = f"{s['blood_vs_cpp']['exact']}/{s['samples']}"
        print(
            f"{group:24} {same:>9} {percent(s['blood_vs_cpp'])} {percent(s['blood_vs_truth'])}"
            f" {percent(s['cpp_vs_truth'])}"
            f" {s['blood']['latency_ms_median']:6.1f} {s['blood']['latency_ms_mean']:6.1f}"
            f" {s['cpp']['latency_ms_median']:6.1f} {s['cpp']['latency_ms_mean']:6.1f}"
            f" {s['blood']['peak_rss_kb']:8d} {s['cpp']['peak_rss_kb']:8d}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blood-bin", type=Path, required=True)
    parser.add_argument("--tesseract", default="tesseract", help="C++ program (default: from PATH).")
    parser.add_argument(
        "--tessdata-dir", type=Path, action="append", default=[],
        help="Where to look for models first (repeatable).",
    )
    parser.add_argument("--runs", type=int, default=2, help="Runs of each program per single-language case (default: 2).")
    parser.add_argument(
        "--max-cer-diff", type=float, default=0.01,
        help="Fail if the CER between the programs exceeds this in any group (default: 0.01).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    cpp_bin = shutil.which(args.tesseract)
    if cpp_bin is None or not args.blood_bin.is_file():
        print(f"Error: missing program: {args.tesseract if cpp_bin is None else args.blood_bin}", file=sys.stderr)
        return 2

    # A worktree has no downloads of its own, so the samples may sit next to the models.
    candidates = [ROOT / "testdata", *(d.resolve().parent for d in args.tessdata_dir)]
    testdata = next((d for d in candidates if all((d / m).is_file() for m in MANIFESTS.values())), None)
    if testdata is None:
        print("Error: no samples found. Run gen_lines.py and fetch_open_scans.py first.", file=sys.stderr)
        return 2
    samples = load_samples(testdata)

    with tempfile.TemporaryDirectory(prefix="tess-phase2-") as staging_name:
        # Several languages must come from one directory, so gather the models with links.
        staging = Path(staging_name)
        for lang in LANGUAGE_NAMES:
            model = resolve_traineddata(lang, {}, [d.resolve() for d in args.tessdata_dir] + DEFAULT_TESSDATA_DIRS)
            if model is None:
                print(f"Error: no model for {lang}", file=sys.stderr)
                return 2
            (staging / f"{lang}.traineddata").symlink_to(model)
        (staging / "raw-line").write_text("tessedit_pageseg_mode 13\n", encoding="utf-8")
        user_words = staging / "user-words.txt"
        user_words.write_text("Tesseract\nLeptonica\nqzxbv\n", encoding="utf-8")

        cases = build_cases(samples, user_words)
        commands = []
        for number, case in enumerate(cases):
            case["number"] = number
            case["image"] = str(case["image"])
            shared = [case["image"], "stdout", "-l", case["lang"], "--tessdata-dir", str(staging)]
            extra = ["--psm", "13", *case["extra"]]
            blood = [str(args.blood_bin.resolve()), *shared, *extra]
            cpp = [cpp_bin, *shared, "--oem", "1", *extra]
            commands.append((blood, cpp))
            # The other groups repeat the same images, so one run each gives enough timings.
            runs = args.runs if case["group"] in LANGUAGE_NAMES.values() else 1
            case["blood"] = measure(blood, runs)
            case["cpp"] = measure(cpp, runs)
            blood_text, cpp_text = case["blood"]["text"], case["cpp"]["text"]
            truth = case["truth"]
            case["blood_vs_cpp"] = text_metrics(cpp_text, blood_text)
            case["blood_vs_truth"] = case["cpp_vs_truth"] = None
            if truth is not None:
                case["blood_vs_truth"] = text_metrics(truth, blood_text.translate(DIRECTION_MARKS))
                case["cpp_vs_truth"] = text_metrics(truth, cpp_text.translate(DIRECTION_MARKS))

        with ThreadPoolExecutor(PARALLEL_RUNS) as pool:
            pending = []
            for case, (blood, cpp) in zip(cases, commands):
                if "+" in case["lang"]:
                    pending.append((case, pool.submit(check_whole_line, case, blood, cpp, staging)))
                # One image can only suit languages whose models read lines of the same height.
                if DEFAULT_REF_PROBE.is_file() and case["lang"] != "eng+ara":
                    pending.append((case, pool.submit(check_isolated, case, blood, cpp, staging)))
            for case in cases:
                case["checks"] = []
            for case, future in pending:
                result = future.result()
                result["blood_vs_cpp"] = text_metrics(result["cpp_text"], result["blood_text"])
                case["checks"].append(result)
    if not DEFAULT_REF_PROBE.is_file():
        print(f"Note: no isolated runs, because {DEFAULT_REF_PROBE} is missing (see README.md).")

    summary = {
        group: score_group([case for case in cases if case["group"] == group])
        for group in dict.fromkeys(case["group"] for case in cases)
    }
    problems = []
    for case in cases:
        label = f"{case['group']}: {case['id']}"
        for program in ("blood", "cpp"):
            if case[program]["error"] is not None:
                problems.append(f"{label}: {program} failed: {case[program]['error']}")
            elif not case[program]["is_deterministic"]:
                problems.append(f"{label}: {program} output varies between runs")
        if not case["blood_vs_cpp"]["exact_match"]:
            print(f"differs  {label}\n  C++:   {case['cpp']['text']}\n  Blood: {case['blood']['text']}")
        for check in case["checks"]:
            if not check["blood_vs_cpp"]["exact_match"]:
                print(f"differs  {label} [{check['check']}]\n  C++:   {check['cpp_text']}\n  Blood: {check['blood_text']}")

    checks: dict[str, dict[str, Any]] = {}
    for group in summary:
        for kind in ("whole line", "isolated"):
            scored = [
                check["blood_vs_cpp"]
                for case in cases if case["group"] == group
                for check in case["checks"] if check["check"] == kind
            ]
            if scored:
                checks[f"{group} [{kind}]"] = sum_rates(scored)
    # With several languages, only the whole-line runs give both programs the same input.
    compared = {g: s["blood_vs_cpp"] for g, s in summary.items() if "+" not in g} | checks
    for name, rates in compared.items():
        if rates["cer"] > args.max_cer_diff:
            problems.append(f"{name}: CER {rates['cer']:.2%} against C++ exceeds {args.max_cer_diff:.2%}")

    print_summary(summary)
    print(f"\n{'Blood vs C++ on equal input':40} {'identical':>9} {'CER%':>6} {'WER%':>6}")
    for name, rates in checks.items():
        same = f"{rates['exact']}/{rates['samples']}"
        print(f"{name:40} {same:>9} {100 * rates['cer']:6.2f} {100 * rates['wer']:6.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"runs": args.runs, "summary": summary, "checks": checks, "problems": problems, "cases": cases}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport: {args.out}")
    for problem in problems:
        print(f"PROBLEM  {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
