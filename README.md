# Lease table extraction: OCR vs. vision-language models

An experiment in pulling structured rows out of scanned oil and gas lease
exhibits: the "Exhibit A" tables attached to recorded lease assignments, with
columns for lease number, lessor, lessee, date, book, page and legal
description.

The documents are hard on purpose-built tools:

- a translucent "NOT AN OFFICIAL COPY" watermark printed diagonally over every page
- tables rotated 90° or 270° on landscape pages
- dense, small type and multi-line cells
- column layouts that vary between filings

Each script in `experiments/` tries a different strategy on the same problem.
They were written in one day, in the order below, each one a reaction to what
went wrong with the one before. Commit dates reflect when each variant was
originally written. Example data in prompts and comments has been replaced with
synthetic values; no real lease data is included.

## The strategies

| # | Script | Strategy | Model |
|---|---|---|---|
| 1 | `ogl_catalog.py` | Classic OCR: adaptive threshold to drop the watermark, img2table for cell boxes, Tesseract per cell | none |
| 2 | `ogl_fastvlm.py` | VLM reads the whole page image and returns JSON | apple/FastVLM-7B |
| 3 | `ogl_qwen.py` | Same, with a model trained for document understanding | Qwen2-VL-7B-Instruct |
| 4 | `ogl_qwen-backup.py` | Qwen2-VL-7B with a reworked prompt (field examples, stricter JSON instructions) | Qwen2-VL-7B-Instruct |
| 5 | `ogl_qwen-3b.py` | Same pipeline, smaller model | Qwen2.5-VL-3B-Instruct |
| 6 | `ogl_ocr.py` | Two-stage: PaddleOCR reads the characters, a small text-only LLM sorts them into columns | Qwen2.5-1.5B-Instruct |
| 7 | `ogl_fastvlm_1_5b.py` | Back to FastVLM, small enough for one GPU (~3 GB VRAM) | apple/FastVLM-1.5B |
| 8 | `ogl_fastvlm_7b.py` | FastVLM-7B via the LLaVA-Qwen2 loader | apple/FastVLM-7B |

`setup_fastvlm.sh` and `setup_qwen.sh` build the environments for the VLM
variants, including an offline install path.

All VLM variants share the same back half: render page → (optionally rotate) →
prompt → parse JSON with fallbacks → retry on malformed output → write an Excel
workbook.

## What happened

### Classic OCR (1)

Fast and fully deterministic, but the column assignment fell apart on real
pages. On a 37-page exhibit it produced ~600 rows where fields routinely landed
in the wrong columns: lease numbers in the lessor column, lessee names split
across the date and recording-date columns. Getting this right needed per-layout
tuning, which is what the VLM approach was meant to remove.

### Qwen2-VL-7B vs. Qwen2.5-VL-3B (4 vs. 5)

Both were run on the same five exhibit pages (93 rows each) with the same
settings, then checked against the scanned page.

| | 7B | 3B |
|---|---|---|
| Rows identical between the two | 18 of 93 | |
| Lease numbers correct | yes | **no**: renumbered rows |
| Descriptions complete | yes | dropped a quarter-quarter call on ~15 rows |
| Name misreads | a few | many |
| Book/page numbers | correct where checked | several off by one digit |
| Letter case | inconsistent on one page | consistent |

The most important finding was a **plausible-looking hallucination** in the 3B
model. The source table skips one lease number (e.g. `…​.21` then `…​.23`). The
7B model kept the gap. The 3B model "repaired" it by inventing the missing
number and shifting every later row down by one, so ten rows ended up with each
lease number attached to the previous lease's data. It also mislabeled one row
with the previous lease series, which produced a duplicate key. Every one of
those rows looks valid in isolation.

Other 3B errors, in synthetic form:

```
source:  T05N R10W SEC 14: NE/4; SW/4NW/4; N/2SW/4; SW/4SW/4; SE/4SW/4
3B:      T05N R10W SEC 14; NE/4; SW/4NW/4; N/2SW/4; SE/4SW/4        ← call dropped
3B:      T05N R10W SEC 14; NE/4; SW/4NW/4; N/2SW/4; SW/4SWI/4; ...  ← garbled
```

The dropped call is the costly one: the row still parses, but the description
now covers less land than the lease does.

### OCR + small LLM (6)

Written after the VLM runs took 1–3 minutes per page. Splitting character
recognition (PaddleOCR, CPU) from column sorting (a 1.5B text model) was
expected to run in a few seconds per page, with errors limited to OCR
misreads, which a table of rule-based fixes then cleans up. No saved output
from this variant survived, so it isn't compared here.

### FastVLM (2, 7, 8)

FastVLM is built for fast mobile inference, not dense document reading. It was
the first VLM tried, replaced by Qwen2-VL, and revisited later at 1.5B and 7B.
No saved output from these runs survived, so they aren't compared here.

## Lessons

1. **Validate structure, not just syntax.** Every 3B error above passed JSON
   parsing. A check that lease numbers increase on each page, and are unique,
   would have caught the renumbering immediately.
2. **Model size mattered more than prompt tweaks** for character-level accuracy
   on watermarked scans.
3. **Keep run logs.** Every script wrote to `<input>_catalog.xlsx`, so each run
   overwrote the last and most results were lost. A per-run log with model,
   arguments and raw per-page output would have made this comparison complete.

## Running

Each script takes one or more PDFs and a page range:

```
python3 experiments/ogl_qwen-backup.py exhibit.pdf --start 11 --end 15 --rotate 270
```

`--start` defaults to 11 because the exhibits these were written for begin on
page 11. `--end` defaults to the last page. Model weights are downloaded from
Hugging Face; see the setup scripts and the notes at the bottom of each file.
