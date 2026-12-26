# Phase 1 Comparison Harness (`tools/compare`)

Standalone reference oracle and comparison suite for validating pure-Blood
Tesseract against system C++ Tesseract 5.5.5 (`libtesseract` + `libleptonica`).

> **Boundary:** `ref_probe` links system `libtesseract`/`libleptonica` strictly
> inside git-ignored `tools/compare/bin/` as an external test oracle. No Blood
> package or binary ever links C++ Tesseract or Leptonica.

---

## 1. Build `ref_probe`

```sh
mkdir -p tools/compare/bin
g++ -O2 -std=c++17 -DFAST_FLOAT -DGRAPHICS_DISABLED \
  -I/home/zakaria/dev/references/tesseract/include \
  -I/home/zakaria/dev/references/tesseract/src/lstm \
  -I/home/zakaria/dev/references/tesseract/src/ccutil \
  -I/home/zakaria/dev/references/tesseract/src/ccstruct \
  -I/home/zakaria/dev/references/tesseract/src/arch \
  -I/home/zakaria/dev/references/tesseract/src/dict \
  -I/home/zakaria/dev/references/tesseract/src/viewer \
  -I/usr/include/leptonica \
  tools/compare/ref_probe.cpp \
  -o tools/compare/bin/ref_probe \
  -ltesseract -lleptonica
```

### `ref_probe` Usage

```sh
# Standard image input (PNG, TIFF, PGM, JPEG, etc.)
tools/compare/bin/ref_probe <traineddata> <image_path> <out_prefix> [--no-invert] [--dump-layers]

# Raw 8-bit row-major grayscale input
tools/compare/bin/ref_probe <traineddata> --raw-gray <w> <h> <raw_u8_path> <out_prefix> [--no-invert] [--dump-layers]
```

### Emitted Probe Files

| File | Format |
|---|---|
| `<prefix>.prescaled.pgm` | Binary `P5` 8-bit grayscale image produced by `ImageData::PreScale` (exact input before `PreparePixInput` / auto-inversion) |
| `<prefix>.input.bin` | `NetworkIO` tensor header (`6 × little-endian int32`: `int_mode, batch, height, width, total_t, depth`) followed by `total_t × depth` `int8` (if `int_mode == 1`) or `float32` (if `int_mode == 0`) values |
| `<prefix>.layer_<idx>.bin` | Same `NetworkIO` format for each top-level child layer of the `Series` stack (when `--dump-layers` is passed) |
| `<prefix>.output.bin` | Same `NetworkIO` format for the final softmax output |
| `<prefix>.meta.txt` | Key-value metadata: `network_str`, `is_int_mode`, `int_input`, `num_inputs`, `num_outputs`, `null_char`, `scale_factor`, `prescaled_shape`, `inverted`, `input_shape`, `output_shape`, `num_layers`, `layer_<idx>=<spec>\|<name>\|<shape>`, `greedy_text`, `rec_text` |

---

## 2. Generate Synthetic Lines & Fetch Open-Licensed Scans

Both datasets live under git-ignored `testdata/` (`testdata/LICENSES.md` tracks
the exact provenance, source URLs, and licences of every downloaded scan).

```sh
# Generate 20 synthetic single-line PNGs (English, French, Arabic) via pango-view + magick
python3 tools/compare/gen_lines.py

# Fetch Apache-2.0 images from tesseract-ocr/test and extract 12 single-line crops
python3 tools/compare/fetch_open_scans.py
```

Manifests written:
- `testdata/generated/lines/manifest.json`
- `testdata/downloads/scans/manifest.json`

---

## 3. Run Phase 1 Comparison (`compare_phase1.py`)

### Validate C++ Baseline Only (`--cpp-only`)

```sh
python3 tools/compare/compare_phase1.py --cpp-only
```

To also verify exact C++ roundtrip parity starting from `.prescaled.pgm`:

```sh
python3 tools/compare/compare_phase1.py --cpp-only --mode both
```

### Compare Pure-Blood Binary Against C++ Tesseract 5.5.5

The Blood binary passed via `--blood-bin` must accept:

```sh
<blood-bin> --probe <traineddata> <image> <out_prefix> [--dump-layers] [--no-invert]
```

and emit `<out_prefix>.input.bin`, `<out_prefix>.layer_<idx>.bin` (when
`--dump-layers` is set), `<out_prefix>.output.bin`, `<out_prefix>.meta.txt`,
and optionally `<out_prefix>.prescaled.pgm` in the exact binary/text formats
above.

```sh
# Full pipeline comparison (PNG -> prescaled -> input -> layers -> softmax -> text)
python3 tools/compare/compare_phase1.py --blood-bin <path/to/blood-tesseract>

# Compare BOTH full pipeline AND isolated LSTM forward pass starting from C++'s .prescaled.pgm
python3 tools/compare/compare_phase1.py --blood-bin <path/to/blood-tesseract> --mode both --runs 3
```

### Useful Options

- `--mode full|isolated|both`: compare full PNG pipeline, isolated LSTM forward pass on C++'s `.prescaled.pgm`, or both.
- `--dataset generated|scans|all`: pick dataset(s) (default: `all`).
- `--manifest PATH`: run a custom manifest JSON file (repeatable).
- `--lang eng,fra,ara`: filter languages (missing `<lang>.traineddata` models are reported as skipped).
- `--tessdata-dir DIR`: add model search directory (searched before `testdata/tessdata/` and `/usr/share/tessdata/`).
- `--traineddata lang=PATH`: override a specific language model (e.g. `--traineddata eng=testdata/tessdata/eng_best.traineddata`).
- `--runs N`: repeat each sample `N` times for median/mean wall-clock timing (ms) and peak RSS (`ru_maxrss` KB via `os.wait4`).
- `--no-invert` / `--no-dump-layers`: forward flags to both probes.
- `--max-output-diff FLOAT`: fail with non-zero exit status if output softmax `max_abs_diff` exceeds threshold.
- `--out PATH`: JSON summary output path (default: `tools/compare/out/phase1_report.json`).

### Note on Arabic / RTL Samples in Phase 1

Raw Phase 1 `greedy_text` (argmax CTC decoded directly from LSTM softmax) is
emitted **prior to BiDi reordering** (visual order for RTL models such as
`ara.traineddata`), whereas `tesseract --oem 1 --psm 13` applies BiDi logical
reordering (Phase 2). Accordingly, `compare_phase1.py` compares Blood's raw
`greedy_text` **directly** against C++ `ref_probe`'s `greedy_text`, and reports
both logical and reversed ground-truth CER alongside an explicit RTL note.
