# Test Dataset Provenance & Licences

Downloaded binary test images live in git-ignored `testdata/downloads/` and
synthetic line renders live in git-ignored `testdata/generated/`. This file
records the provenance, author/project, exact source URL, and licence of every
external test file fetched by `tools/compare/fetch_open_scans.py`.

No personal or private documents are used anywhere in this repository.

---

## Tesseract OCR Official Test Suite (`tesseract-ocr/test`)

- **Project / Maintainers:** Tesseract OCR project (`tesseract-ocr`, originally Hewlett-Packard / Google Inc. and Tesseract contributors)
- **Repository:** `https://github.com/tesseract-ocr/test`
- **Licence:** Apache License 2.0 (`https://github.com/tesseract-ocr/test/blob/main/LICENSE`, full text in repository root `LICENSE`)

| Local Path (git-ignored) | Source URL | Content & Derived Crops | Licence |
|---|---|---|---|
| `testdata/downloads/raw/phototest.tif` | `https://github.com/tesseract-ocr/test/raw/main/testing/phototest.tif` | Classic 640×480 12pt English test page; cropped into `scan_en_phototest_01`, `scan_en_phototest_02`, `scan_en_phototest_04` | Apache-2.0 |
| `testdata/downloads/raw/phototest.txt` | `https://github.com/tesseract-ocr/test/raw/main/testing/phototest.txt` | Ground-truth transcription for `phototest.tif` | Apache-2.0 |
| `testdata/downloads/raw/eurotext.tif` | `https://github.com/tesseract-ocr/test/raw/main/testing/eurotext.tif` | 1024×800 multilingual European test page (English, German, French, Italian, Spanish, Portuguese); cropped into `scan_en_eurotext_01`, `scan_en_eurotext_02`, `scan_fr_eurotext_06`, `scan_fr_eurotext_07` | Apache-2.0 |
| `testdata/downloads/raw/eurotext.txt` | `https://github.com/tesseract-ocr/test/raw/main/testing/eurotext.txt` | Ground-truth transcription for `eurotext.tif` | Apache-2.0 |
| `testdata/downloads/raw/HelloGoogle.tif` | `https://github.com/tesseract-ocr/test/raw/main/testing/HelloGoogle.tif` | 400×200 single-line English test image (`Hello Google`); trimmed into `scan_en_hellogoogle` | Apache-2.0 |
| `testdata/downloads/raw/arabic.tif` | `https://github.com/tesseract-ocr/test/raw/main/testing/arabic.tif` | 600×200 single-word Arabic test image (`العربي`); trimmed into `scan_ar_arabic` | Apache-2.0 |
| `testdata/downloads/raw/8071_093.3B.tif` | `https://github.com/tesseract-ocr/test/raw/main/testing/8071_093.3B.tif` | 3312×2550 300-DPI real scanned English book page (UNLV/ISRI OCR test sample distributed in `tesseract-ocr/test`); cropped into `scan_en_unlv_01`, `scan_en_unlv_02`, `scan_en_unlv_03` | Apache-2.0 |
| `testdata/downloads/raw/8071_093.3B.txt` | `https://github.com/tesseract-ocr/test/raw/main/testing/8071_093.3B.txt` | Ground-truth transcription for `8071_093.3B.tif` | Apache-2.0 |

---

## Synthetic Test Renders (`tools/compare/gen_lines.py`)

- **Generator:** `tools/compare/gen_lines.py` (original to `tesseract-blood`, Apache-2.0)
- **Output Path (git-ignored):** `testdata/generated/lines/`
- **Fonts Used (installed system fonts):**
  - Liberation Serif / Liberation Sans / Liberation Mono (SIL Open Font License 1.1)
  - Noto Sans / Noto Naskh Arabic / Noto Sans Arabic / Noto Kufi Arabic (SIL Open Font License 1.1)
