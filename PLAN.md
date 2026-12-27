# Tesseract in Blood — Architecture & Implementation Plan

A clean-room, idiomatic rewrite of the Tesseract OCR engine (reference: Tesseract 5.5.5, Leptonica 1.87.0) in the Blood programming language.
No Blood package or binary links C++ Tesseract or Leptonica; C++ Tesseract 5.5.5 is used solely as a reference oracle in the comparison harness.

## Toolchain & Dependencies

- **Pinned Blood toolchain:** `0.0.24` via `toolchain: "0.0.24"` in `workspace.blood` (global default `0.0.23` stays untouched).
- **Blood packages reused:**
  - `image` (`source: .Blood`, pure Blood) for PNG, JPEG, BMP, PPM, GIF, and WebP decode/encode.
  - `xml` / `html` (`source: .Blood`, pure Blood) where useful for ALTO/hOCR escaping and verification.
  - `verify` (`source: .Blood`, `test_deps`) for property-based tests.
  - `std.compress` (Flate/Deflate/Gzip) for PDF streams and compressed TIFF; `std.simd` (`i8x16.sdot`, `f32x8`) for LSTM matrix-vector kernels.
- **No external C libraries** linked into any Blood binary.

## Workspace & Package Layout

Every library package keeps `caps: []` (pure, deterministic, cacheable tests) unless it explicitly provides OS I/O:

| Path | Package / Namespace | Responsibility |
|---|---|---|
| `pkg/tess/data` | `tess.data` (`caps: []`) | Endian-aware binary reader (`Reader`), `.traineddata` container (`Tessdata`), `Unicharset`, `UnicharCompress` recoder, config parser |
| `pkg/tess/img` | `tess.img` (`caps: []`) | `GrayImage`, `BinaryImage`, `RgbImage`, `Rect`, image decoding (via `image` + pure-Blood TIFF), Leptonica-equivalent scaling, thresholding (Otsu/Sauvola), 1-bit morphology, connected components, deskew |
| `pkg/tess/lstm` | `tess.lstm` (`caps: []`) | `StaticShape`, `StrideMap`, `NetworkIo` (`f32` / `i8`), `WeightMatrix` (`f32` / quantized `i8` with `std.simd`), LUT `tanh`/`logistic`/`softmax`, flat arena `Network` graph (all layer types), `TRand` deterministic LCG, `LstmRecognizer` |
| `pkg/tess/dict` | `tess.dict` (`caps: []`) | `Dawg` (`SquishedDawg` + `Trie`), `Dict` word/number/punc permuters, `UnicharAmbigs`, RTL/Arabic BiDi & presentation handling, `RecodeBeamSearch` CTC lattice decoder |
| `pkg/tess/layout` | `tess.layout` (`caps: []`) | Contour/blob extraction, non-text/image & rule-line removal, tab/column/table finder, textline & baseline fitting, word/paragraph segmentation, OSD (`osd.traineddata` static integer matcher), PSM 0–13 |
| `pkg/tess/render` | `tess.render` (`caps: []`) | Output renderers: plain text, TSV, hOCR, ALTO XML, searchable PDF (invisible glyphless text layer + Flate), box formats |
| `pkg/tess` | `tess` (`caps: []`) | Public library API (`Engine`, `Config`, `PageResult`, `Block`, `Paragraph`, `Line`, `Word`, `Symbol`, `Psm`, `Oem`) |
| `apps/tesseract` | `tesseract-cli` (`caps: [.Fs, .Env, .Stdio, .Scheduler]`) | CLI matching `tesseract` flags plus diagnostic hooks for activation comparison |
| `tools/compare` | (harness scripts + standalone C++ probe) | Reference oracle and benchmark suite comparing C++ Tesseract 5.5.5 vs Blood Tesseract (never linked by Blood) |

### Key Design Decisions for Blood

- **Flat arena network graph:** `Network` stores layers in `nodes: Vec<Layer>` with `u32` child indices rather than recursive pointer graphs. This avoids heap pointer chasing, simplifies serialization/inspection, and fits Blood's zero-RC ownership model cleanly.
- **Precision (`f32` matching `FAST_FLOAT`):** Installed C++ Tesseract 5.5.5 uses `TFloat = float` (`FAST_FLOAT`), storing weights in `.traineddata` as `f64` (float models) or `i8` + `f64` scales (int8 models) and computing activations in `f32` with the exact 4096-entry `tanh`/`logistic` linear-interpolation LUTs. Matching `f32` + LUTs gives tight numerical parity and enables 8-wide `f32x8` / 16-wide `i8x16.sdot` SIMD.
- **Explicit scratch buffers:** Forward inference reuses preallocated `NetworkIo` and scratch buffers instead of per-timestep allocations.

## Phases

The order follows the requested phases, with one source-grounded clarification for Phase 4:

1. **Phase 1 — `.traineddata` & Single-Line LSTM Recognition**
   - `tess.data`: `.traineddata` reader (with endian detection), `Unicharset` parser, `UnicharCompress` recoder.
   - `tess.img` (minimal subset): PNG/JPEG/BMP/PPM loading via `image`, 8-bit grayscale conversion, Leptonica-compatible `scale_gray` (`pixScale` area-map/linear), invert.
   - `tess.lstm`: `StaticShape`, `StrideMap`, `NetworkIo`, `TRand`, `WeightMatrix` (`i8` + `f32` + SIMD), `tanh`/`logistic` 4096-LUTs + `softmax`, all inference layers (`Input`, `Convolve`, `Maxpool`, `Reconfig`, `Reversed` X/Y/XYTranspose, `Series`, `Parallel`/variants, `Lstm` 1D/2D/Summary/Softmax/SoftmaxEncoded, `FullyConnected` all activations, `Dropout`), `LstmRecognizer` (auto-inversion, CTC greedy decode, per-layer activation capture).
   - **Done criteria:** Loads `eng`, `fra`, `ara` `.traineddata` (both int8 and float models), matches C++ Tesseract 5.5.5 internal LSTM inputs, per-layer outputs, and final softmax matrix within floating-point tolerance (`<= 1e-4` float / `<= 1e-3` across quantized layers), and matches C++ single-line raw text (`--oem 1 --psm 13`) on English, French, and Arabic test lines.

2. **Phase 2 — Beam Search, Dictionaries, Character Sets & RTL**
   - `tess.dict`: `SquishedDawg` / `Trie` reader (`lstm-word-dawg`, `lstm-punc-dawg`, `lstm-number-dawg`), `Dict` permuter & stopper, `UnicharAmbigs`, `RecodeBeamSearch` (exact CTC transition-summing `NC_ANYTHING`/`NC_ONLY_DUP`/`NC_NO_DUP` lattice, dictionary scoring `kDictRatio`/`kCertOffset`/`worst_dict_cert`, word/character boxes and confidences, secondary beams), RTL/Arabic BiDi logical/visual ordering, tatweel/diacritics/ligatures, multi-language loading (`eng+fra`, `eng+ara`).
   - **Done criteria:** Single-line recognition with dictionaries matches C++ Tesseract (`--oem 1 --psm 13` / `--psm 7`) on English, French, and Arabic, including RTL word order and character boxes, with measured CER/WER, speed, and peak RSS.

3. **Phase 3 — Image Operations (Leptonica Subset)**
   - `tess.img`: Only operations actually called by Tesseract's OCR pipeline (audited from `src/`):
     - Formats: pure-Blood TIFF reader/writer (uncompressed, PackBits, Deflate, LZW, CCITT G3/G4) alongside `image`.
     - Color & thresholding: RGB→gray, Otsu (`otsuthr.cpp`), Sauvola tiled binarization (`pixSauvolaBinarizeTiled`), adaptive thresholding, colormap removal.
     - Scaling & geometry: exact area-map / bilinear / rank-binary cascade scaling (`pixScale`, `pixReduceRankBinaryCascade`, `pixExpandReplicate`), 90/180/270 orthogonal rotation (`pixRotateOrth`), arbitrary shear/bilinear deskew + skew angle detection (`pixFindSkew`).
     - 1-bit packed morphology & rasterops: `rasterop`, `and`/`or`/`xor`/`subtract`, brick `dilate`/`erode`/`open`/`close`, `morph_sequence`, `seedfill_binary`, `distance_function`, `gen_halftone_mask`, `blockconv`, `count_pixels`, `count_pixels_in_row`.
     - Connected components: `conn_comp`, `count_conn_comp`, `clip_box_to_foreground`.
   - **Done criteria:** Pixel-exact or tight-tolerance parity tests against Leptonica 1.87.0 outputs on synthetic and scanned images.

4. **Phase 4 — Page Layout, OSD & Page Segmentation Modes**
   - `tess.layout`: Connected-component contour/blob extraction (`CBlob`), image/photo mask & horizontal/vertical rule-line removal (`ImageFind`, `LineFind`), tab-stop & column partitioning (`TabFind`, `ColFind`, `ColPartition`, `TableFind`), textline & curved/linear baseline fitting (`MakeRow`, `BaselineDetect`), word spacing & paragraph detection (`ToSpace`, `Paragraphs`), reading order (LTR, RTL, vertical), all PSMs 0–13.
   - **Source-grounded note on OSD:** In Tesseract 5.5.5, `osd.traineddata` contains **no LSTM** — it stores legacy `inttemp`, `pffmtable`, and `normproto` templates queried by `osdetect.cpp` across 4 rotations (0°/90°/180°/270°). Phase 4 therefore includes a small, read-only static integer-template matcher (`inttemp`/`normproto` + outline-to-intfeature extraction) strictly for OSD, without pulling in Phase 6's adaptive classifier or word-chopping legacy engine.
   - **Done criteria:** Full-page OCR across single-column, multi-column, skewed, rotated (0/90/180/270), English, French, and Arabic pages (synthetic + open-licensed real scans) matches C++ Tesseract closely on CER/WER and layout boxes.

5. **Phase 5 — Outputs, CLI & Library API**
   - `tess.render`: Plain text, TSV (12 columns), hOCR (XHTML), ALTO (3.0 XML), searchable PDF (invisible glyphless font + Flate compression), box/wordstrbox/lstmbox.
   - `tess`: Clean, idiomatic Blood library API (`Engine`, `Config`, `PageResult`, iterators/views, typed errors, pure in-memory + `Fs` helpers).
   - `apps/tesseract`: Full CLI flag compatibility (`-l`, `--tessdata-dir`, `--psm`, `--oem`, `-c`, config files, stdin/stdout, multiple output formats).
   - **Done criteria:** Format validators and golden diffs against C++ Tesseract outputs across all formats and languages.

6. **Phase 6 — Legacy Engine & Training (Deferred for User Decision)**
   - Before starting Phase 6, report estimated scope/cost and benefits of (a) the full legacy OCR engine (`OEM_TESSERACT_ONLY` / `OEM_TESSERACT_LSTM_COMBINED`: adaptive templates, wordrec chopper/associator, bigram/freq DAWGs) and (b) LSTM training (`Backward`, Adam/SGD, `lstmf`, `combine_tessdata`), and wait for explicit user decision.

## Comparison Harness & Test Data

- **Models:** `/usr/share/tessdata/eng.traineddata` and `osd.traineddata` (system); `fra.traineddata`, `ara.traineddata`, and a `tessdata_best` float model downloaded from official `tesseract-ocr` GitHub repos into git-ignored `testdata/tessdata/`.
- **Test corpus (git-ignored `testdata/` + small checked-in fixtures):**
  - Generated lines and multi-column pages in English, French (accents/ligatures), and Arabic (RTL, contextual forms, diacritics, mixed numerals) rendered with `pango-view` / `magick`.
  - Real open-licensed scanned document pages (public domain / CC0 / CC-BY) with provenance and licences logged in `testdata/LICENSES.md`. Never personal or work files.
- **Reference comparison (`tools/compare/`):**
  - Phase 1: standalone C++ probe (`ref_probe.cpp`, linked against system `libtesseract` only inside `tools/compare/`, never in Blood) dumps preprocessed `NetworkIO` input, intermediate layer outputs, and final softmax logits/probabilities for direct numeric comparison against `tesseract-cli --dump-activations`.
  - All phases: Python runner compares Blood binary vs `tesseract` 5.5.5 on identical images and models, reporting CER, WER, median/mean wall-clock latency, and peak RSS (`ru_maxrss`).
