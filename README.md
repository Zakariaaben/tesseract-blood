# tesseract-blood

> **Yes, we literally rewrote Tesseract in Blood.**  
> *(The programming language, not an ancient dark ritual — though porting Leptonica's `pixScale` rounding quirks and CCITT Group 4 fax decoding at 2 AM definitely blurred the line.)*

> [!WARNING]
> **Not production-ready — built purely for fun.**  
> This is an experimental weekend/late-night rewrite in pre-alpha [Blood](https://github.com/anomalyco/blood) (`0.0.24`) to see how far a clean-room, zero-C-dependency rewrite of modern Tesseract OCR could go. Please don't bet your hospital's fax pipeline on it.

### What this actually is
A clean-room, **pure-Blood** rewrite of the modern **Tesseract 5** OCR engine *and* the Leptonica image-processing stack it relies on:
- **Zero C++ Tesseract, zero Leptonica, zero `libpng`/`libtiff`/`libjpeg`/`zlib`** — compiles down to a single **3.0 MB** binary whose `ldd` lists only `libc.so.6` (compared to **13.6 MB** across 16 core shared libs, or **63.3 MB** across 46 shared libs for system C++ Tesseract).
- Loads official `.traineddata` models (quantized `int8` and `tessdata_best` `f32`, plus `osd.traineddata`), handles English, French, Arabic (RTL BiDi), and multi-language (`eng+fra`, `eng+ara`), full-page layout (PSM `0–13`), orientation & script detection, multi-page TIFFs, and all 8 output formats (`txt`, `tsv`, `hocr`, `alto`, searchable `pdf`, `makebox`, `wordstrbox`, `lstmbox`).
- **Intentionally left out:** the pre-4.0 legacy OCR engine (`--oem 0`) and model training (`lstmtraining`).

---

### Performance Gains vs. C++ Tesseract 5.5.5

Measured on a standard portable `--release` build (no `-march=native`, portable `std.simd` only) against installed C++ Tesseract 5.5.5 + Leptonica 1.87.0 on identical images and official `.traineddata` models (Intel Core i7-13800H):

#### Default Run (Multi-Core Portable `--release`)

| Benchmark | Accuracy (Blood vs C++) | Blood Median | C++ 5.5.5 Median | Speedup | Blood Peak RSS | C++ Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| **Single-Line English (`n=17`, raw PNG)** | `17/17` (`0.00%` diff vs C++, `<=1.19e-7` softmax) | **`11.1 ms`** | `103.9 ms` | **9.4× faster** | **`20.3 MB`** | `83.5 MB` |
| **Single-Line French (`n=8`, raw PNG)** | `8/8` (`0.00%` diff vs C++) | **`7.2 ms`** | `84.4 ms` | **11.7× faster** | **`20.3 MB`** | `56.5 MB` |
| **Single-Line Arabic RTL (`n=7`, raw PNG)** | `7/7` (`0.00%` diff vs C++) | **`8.3 ms`** | `35.7 ms` | **4.3× faster** | **`20.3 MB`** | `25.5 MB` |
| **Multi-Lang (`eng+fra` / `eng+ara`)** | `25/25` & `9/9` whole-line match | **`14.4 / 16.5 ms`** | `165.6 / 136.6 ms` | **11.5× / 8.3×** | **`20.3 MB`** | `84.5 MB` |
| **Full-Page OCR — 23 Cases (Median / Mean)** | **Blood `0.83%` CER** vs C++ `2.22%` CER | **`48.3 / 48.6 ms`** | `512.6 / 599.4 ms` | **10.6× / 12.3×** | **`59.9 MB`** | `86.3 MB` |
| &nbsp;&nbsp;↳ French Full Page (`--psm 3`) | **Blood `0.00%`** vs C++ `0.12%` | **`29.2 ms`** | `549.5 ms` | **18.8× faster** | `37.2 MB` | `56.2 MB` |
| &nbsp;&nbsp;↳ Two-Column + Rule (`--psm 3`) | `0.00%` vs `0.00%` | **`42.1 ms`** | `641.7 ms` | **15.2× faster** | `36.4 MB` | `83.6 MB` |
| &nbsp;&nbsp;↳ Dense 121-Line Real Scan (`8.45 MP`) | **Blood `3.32%`** vs C++ `9.31%` | **`158.3 ms`** | `2,337.3 ms` | **14.8× faster** | `59.9 MB` | `83.3 MB` |
| &nbsp;&nbsp;↳ Rotated EN Pages (`--psm 1` OSD+OCR) | `0.00%` vs `0.00%` | **`58.9–60.7 ms`** | `782–806 ms` | **~13.3× faster** | `56.4 MB` | `86.3 MB` |
| **OSD Only (`--psm 0`, 8 rotated EN/AR)** | **8/8 exact** (bit-identical confidences) | **`18.2 ms`** | `348.2 ms` *(431 ms EN)* | **19.1× (23.7× EN)** | **`29.4 MB`** | `62.6 MB` |
| **All 8 Output Formats (6 pages, PDF/hOCR/ALTO/TSV)** | **All PASS** (`qpdf --check`, `pdftotext` clean) | **`37.5 ms`** | `577.1 ms` | **15.4× faster** | **`43.1 MB`** | `83.5 MB` |

#### Pinned to a Single CPU Core (`taskset -c 0 OMP_THREAD_LIMIT=1`)

Even with **zero multi-core advantage** (one core, one thread for both engines):

| Workload (1 Core, 1 Thread) | Blood (1 core) | C++ 5.5.5 (1 core) | 1-Core Speedup | Blood Peak RSS | C++ Peak RSS |
|---|---:|---:|---:|---:|---:|
| **Full-Page OCR — 23 Cases (Median / Mean)** | **`106.5 / 125.9 ms`** | `337.4 / 417.3 ms` | **3.2× / 3.3× faster** | **`39.8 MB`** *(21–23 MB typical)* | `86.6 MB` |
| **OSD Only (`--psm 0`, 8 rotated pages)** | **`26.3 ms`** | `316.6 ms` | **12.0× faster** *(12.7× EN)* | **`29.3 MB`** | `62.6 MB` |

#### Binary & Runtime Footprint

| Build | Size on Disk | Non-libc Shared Libraries |
|---|---:|---:|
| **Pure-Blood `tesseract-blood`** | **`3.0 MB`** | **0** (`libc.so.6` only) |
| **C++ `tesseract` core stack** (`libtesseract`, `libleptonica`, `libstdc++`, `libgomp`, image codecs) | `13.6 MB` | 16 libs |
| **C++ `tesseract` full `ldd` closure** (Arch package) | `63.3 MB` | 46 libs |

---

### Building & Running (for the curious)

Requires Blood `0.0.24` (pinned in `workspace.blood`) and standard `.traineddata` files (e.g. `/usr/share/tessdata/eng.traineddata`):

```sh
blood check
blood test
blood build tesseract_cli.main --release -o tesseract-blood

# Plain text to stdout
./tesseract-blood page.png stdout -l eng --psm 3

# Multiple formats in one pass (writes out.txt, out.tsv, out.hocr, out.xml, out.pdf)
./tesseract-blood scan.tif out -l eng --psm 3 txt tsv hocr alto pdf

# Orientation & script detection
./tesseract-blood rotated.png stdout --psm 0
```

### Architecture
- `pkg/tess/data` — `.traineddata` selective reader, `Unicharset`, `UnicharCompress` recoder
- `pkg/tess/img` — Leptonica subset: direct 1-byte/px grayscale PNG fast path, TIFF 6.0 (CCITT/LZW/Deflate/PackBits/multi-page), bit-exact `pixScale`, Otsu/Sauvola, morphology, connected components, skew/deskew
- `pkg/tess/dict` — `SquishedDawg`, `Trie`, `Dict` permuters, `UnicharAmbigs`, RTL/Arabic BiDi
- `pkg/tess/lstm` — flat-arena LSTM graph (all 28 layer types), SIMD `i8`/`f32` kernels with zero-skipping, `RecodeBeamSearch`, multi-language merging
- `pkg/tess/osd` — static integer-template matcher for `osd.traineddata` with SIMD pruner & deterministic parallel scoring
- `pkg/tess/layout` — rule-line/photo/circle removal, deskew, columns, baselines, paragraphs, PSM `0–13`
- `pkg/tess/render` — plain text, TSV, hOCR, ALTO 3.0, searchable PDF (glyphless font + Flate), `makebox`, `wordstrbox`, `lstmbox`
- `pkg/tess` & `apps/tesseract` — pure library API (`caps: []`) + `tesseract`-compatible CLI

### License & Attribution
Licensed under **Apache-2.0** (see [LICENSE](LICENSE)). Derived from algorithms and reference specifications of [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (Apache-2.0) and [Leptonica](https://github.com/DanBloomberg/leptonica) (BSD-2-Clause); full third-party notices and license texts are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
