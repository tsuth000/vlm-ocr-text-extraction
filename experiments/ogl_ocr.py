#!/usr/bin/env python3
"""
ogl_ocr.py  —  OGL Exhibit Table Extractor  (OCR + LLM edition)
=========================================================================
Replaces the VLM pipeline with a two-stage approach:

  Stage 1 — PaddleOCR  (CPU, ~1-2 s/page)
    Reads every character from the page image, including through watermarks.
    Returns positioned text blocks sorted into table rows by y-coordinate.

  Stage 2 — Qwen2.5-1.5B-Instruct  (GPU, ~2-5 s/page, text-only)
    Receives the structured OCR text dump and outputs the JSON rows.
    No image tokens — just text in, JSON out.

Total: ~3-8 seconds per page vs 1-3 minutes for the VLM approach.

The LLM's only job is column sorting, not character recognition, so
typos come only from OCR (which is much more accurate than a VLM on
dense scanned text).

Usage
-----
  python3 ogl_ocr.py
  python3 ogl_ocr.py --start 11 --end 11 --debug
  python3 ogl_ocr.py --model ~/qwen_llm_weights --start 11
  python3 ogl_ocr.py Book_0001*.pdf --start 11 --filter T05N
  python3 ogl_ocr.py --start 11 --end 11 --ocr-only   # show raw OCR, no LLM

Output: <basename>_catalog.xlsx

See SETUP at the bottom of this file.
"""

import argparse, json, os, re, subprocess, sys, textwrap, time
from pathlib import Path
from typing import Optional

# ── dependencies ───────────────────────────────────────────────────────────────

try:
    from pdf2image import convert_from_path
except ImportError:
    sys.exit("Missing: pip install pdf2image  (also needs poppler — see SETUP)")

try:
    from PIL import Image
except ImportError:
    sys.exit("Missing: pip install Pillow")

try:
    import pytesseract
    from pytesseract import Output as TessOutput
except ImportError:
    sys.exit("Missing: pip install pytesseract  (also needs: sudo apt install tesseract-ocr)")

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    sys.exit("Missing: pip install torch transformers accelerate")

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    EXCEL_OK = True
except ImportError:
    EXCEL_OK = False
    print("WARNING: openpyxl not installed — Excel output disabled.")


# ── constants ──────────────────────────────────────────────────────────────────

DEFAULT_LLM   = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DPI   = 200
MAX_RETRIES   = 2

# Words that belong to watermarks — filter these from OCR output
_WATERMARK_TOKENS = {
    "ADDITIONAL", "OFFICIAL",
    "VIEW", "RECORDS", "AT", "NOT", "AN", "COPY",
}


# ── prompts ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a data extraction assistant for oil and gas legal documents. "
    "You receive OCR text from a scanned document page and output structured JSON. "
    "You never invent data — only use what appears in the OCR text."
)

_EXTRACTION_PROMPT_TEMPLATE = textwrap.dedent("""\
    The following is OCR text extracted from Exhibit A-1 of a county
    clerk oil and gas lease assignment.
    
    The table has 7 columns in this exact order:
      1. Lease Number  (e.g. L20001.01, L20014.03)
      2. Lessor  — the LANDOWNER: individual person, family, or royalty company \
that owns the mineral rights (e.g. "JANE Q SAMPLE", "JOHN A EXAMPLE")
      3. Lessee  — the OIL/GAS COMPANY leasing the rights to drill \
(e.g. "EXAMPLE ENERGY PARTNERS III, LLC", "SAMPLE EXPLORATION, LP", \
"PLACEHOLDER LAND COMPANY")
      4. Date    (e.g. 01/15/2010)
      5. Bk      — book number (e.g. 512)
      6. Pg      — page number (e.g. 233)
      7. Description — land location (e.g. T05N R10W SEC 14; NE/4; SW/4NW/4)

    OCR TEXT:
    {ocr_text}

    Extract every lease row and return a JSON array using these exact keys:
    [{{"lease_no":"...","lessor":"...","lessee":"...","date":"...","book":"...","page":"...","description":"..."}}]

    - Return ONLY the JSON array.
""")

_RETRY_PROMPT_TEMPLATE = textwrap.dedent("""\
    The previous response was not valid JSON. Try again.

    OCR TEXT:
    {ocr_text}

    Return a JSON array of lease rows with keys:
    lease_no, lessor, lessee, date, book, page, description
    JSON only. Start with [ end with ].
""")


# ── OCR ────────────────────────────────────────────────────────────────────────

def _bbox_center(bbox) -> tuple[float, float]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return sum(xs) / 4, sum(ys) / 4


# Single characters that are table border artifacts, never real data
_BORDER_CHARS = set('|!ij{}\\`~')

# Explicit watermark fragment patterns (short mixed junk from the "NOT AN OFFICIAL COPY" stamp)
_WATERMARK_FRAGMENTS_RE = re.compile(
    r'^([o][2][a-z]|[A-Z]{2,3}\d+|aes|ala|FOO|OD|G3|\d+[°]|ge|On\b)$',
    re.IGNORECASE,
)


def _is_noise_word(text: str) -> bool:
    """Return True for words that are clearly OCR artifacts, not real content."""
    t = text.strip()
    if not t:
        return True
    # Single border/punctuation chars (but keep & + ' - which appear in names/descriptions)
    if len(t) == 1 and t in _BORDER_CHARS:
        return True
    # Explicit watermark fragments
    if _WATERMARK_FRAGMENTS_RE.match(t):
        return True
    return False


# Common OCR misreads in PLSS land survey descriptions and lease data
_OCR_FIXES = [
    # Fractions: EasyOCR reads / as I between digits or quarter-section letters
    # e.g. SI2NEI4 → S/2NE/4,  EI2SWI4 → E/2SW/4,  NWIANEI4 → NW/4NE/4
    (re.compile(r'([NSEW])I(\d)([NSEW]{2})I(\d)'), r'\1/\2\3/\4'),  # EI2SWI4 → E/2SW/4
    (re.compile(r'([NSEW]{2})I(\d)([NSEW]{2})I(\d)'), r'\1/\2\3/\4'),  # NWIANEI4 → NW/4NE/4
    (re.compile(r'([NSEW])I(\d)([NSEW]{2})I(\d)'), r'\1/\2\3/\4'),
    (re.compile(r'\bSI(\d)'), r'S/\1'),    # SI2 → S/2
    (re.compile(r'\bNI(\d)'), r'N/\1'),    # NI2 → N/2
    (re.compile(r'\bEI(\d)'), r'E/\1'),    # EI2 → E/2
    (re.compile(r'\bWI(\d)'), r'W/\1'),    # WI2 → W/2
    (re.compile(r'([NSEW]{2})IA'), r'\1/A'),  # NWIA → NW/A
    (re.compile(r'([NSEW])I(\d)'), r'\1/\2'),  # remaining NI4 → N/4 etc.
    (re.compile(r'(\d)I([NSEW])'), r'\1/\2'),  # 4INE → 4/NE etc.
    # Township/Range: lowercase w/e for W/E, zero vs O in range numbers
    (re.compile(r'\b(R\d+)w\b'), r'\1W'),   # R10w → R10W
    (re.compile(r'\b(R\d+)e\b'), r'\1E'),   # R24e → R24E
    (re.compile(r'\b(T\d+)n\b'), r'\1N'),   # T05n → T05N
    (re.compile(r'\b(T\d+)s\b'), r'\1S'),   # T17s → T17S
    # Date separators: 09123/2011 → 09/23/2011 (I read as missing /)
    (re.compile(r'\b(\d{2})I(\d{2}/\d{4})\b'), r'\1/\2'),
    (re.compile(r'\b(\d{2}/\d{2})I(\d{4})\b'), r'\1/\2'),
    # Lease numbers: L20002.03] or .20002.03 artifacts
    (re.compile(r'\[?(L\d{5}\.\d{2,3})\]?'), r'\1'),
    (re.compile(r'^\.(L?\d{5}\.\d{2,3})'), r'L\1'),
    # LLC / LP suffixes mangled
    (re.compile(r'\bLLC;'), 'LLC,'),
    (re.compile(r'PARTNERS T[;,]'), 'PARTNERS III,'),
    (re.compile(r'PARTNERS M[I1]'), 'PARTNERS III'),
    (re.compile(r'PARTNERS I[I1],'), 'PARTNERS III,'),
    (re.compile(r'PARTNERS Ill'), 'PARTNERS III'),
    (re.compile(r'EXPLORATION;'), 'EXPLORATION,'),
]


def _fix_ocr(text: str) -> str:
    """Apply rule-based corrections for common OCR errors in OGL documents."""
    for pattern, replacement in _OCR_FIXES:
        text = pattern.sub(replacement, text)
    return text


_BORDER_CHARS = set('|!ij{}\\`~')

# Column anchor patterns
_DATE_RE  = re.compile(r'^\[?\d{2}/\d{2}/\d{4}[\]|]?$')  # handles [01/15/2010 or 03/22/2009|
_LEASE_RE = re.compile(r'^[IL]?\d{5}\.\d{2,3}$')           # L20001.01, or misread as I/1


def _is_watermark(text: str) -> bool:
    upper = text.upper().strip()
    if upper in _WATERMARK_TOKENS:
        return True
    # County records sites stamp their domain across every page
    if "COUNTYRECORDS" in upper:
        return True
    if re.match(r"^(page\s+\d+|i-h-\d+|pg\s+\d+)$", upper, re.I):
        return True
    return False


def _detect_col_bounds(words, img_w):
    """
    Find date-column x-positions and derive all 7 column boundaries from them.
    Returns dict of col_name -> (x_min, x_max) or None if no dates found.
    """
    date_xs = [cx for _cy, cx, t in words if _DATE_RE.match(t)]
    if not date_xs:
        return None
    date_xs.sort()
    d = date_xs[len(date_xs) // 2]   # median

    # Proportions calibrated for standard county clerk exhibit tables
    # at 200 DPI after 270° rotation (portrait → landscape, 2230 × 1664 px).
    # Lease | Lessor | Lessee | Date | Book | Page | Description
    return {
        'lease_no':    (0,         d * 0.18),
        'lessor':      (d * 0.18,  d * 0.53),
        'lessee':      (d * 0.53,  d * 0.97),
        'date':        (d * 0.97,  d * 1.14),
        'book':        (d * 1.14,  d * 1.27),
        'page':        (d * 1.27,  d * 1.42),
        'description': (d * 1.42,  img_w),
    }


def _word_col(cx, bounds):
    for col, (lo, hi) in bounds.items():
        if lo <= cx < hi:
            return col
    return 'description'


def run_ocr(image: Image.Image, debug: bool = False) -> str:
    """
    Run Tesseract with PSM 11 (sparse text) which preserves original x,y
    positions without reflowing the layout.  Then use those x-coordinates to
    bin each word into its correct table column, producing clearly labeled rows:

        LEASE: L20001.01 | LESSOR: JANE Q SAMPLE | LESSEE: EXAMPLE ENERGY PARTNERS III, LLC | DATE: 01/15/2010 | BOOK: 512 | PAGE: 233 | DESC: T05N R10W SEC 12 ...
    """
    # PSM 11 = sparse text — detects text anywhere without assuming layout
    data = pytesseract.image_to_data(
        image,
        config="--psm 11 --oem 3",
        output_type=TessOutput.DICT,
    )

    img_w = image.width
    words = []
    n = len(data["text"])
    for i in range(n):
        text = str(data["text"][i]).strip()
        conf = int(data["conf"][i])
        if not text or conf < 20:   # lower threshold with PSM 11
            continue
        if _is_watermark(text):
            continue
        if _is_noise_word(text):
            continue
        cx = data["left"][i] + data["width"][i] / 2
        cy = data["top"][i]  + data["height"][i] / 2
        words.append((cy, cx, text))

    if not words:
        return ""

    bounds = _detect_col_bounds(words, img_w)

    if debug:
        date_xs = [cx for _cy, cx, t in words if _DATE_RE.match(t)]
        print(f"\n  [DEBUG col] date anchors found: {len(date_xs)}, "
              f"median x: {sorted(date_xs)[len(date_xs)//2] if date_xs else 'none'}")
        if bounds:
            for col, (lo, hi) in bounds.items():
                print(f"    {col:12s}: {lo:.0f}–{hi:.0f}")

    if bounds:
        # ── Column-aware mode ────────────────────────────────────────────────
        words.sort(key=lambda w: (w[0], w[1]))
        BAND = 20

        # Cluster into y-bands, assign each word to a column by x-coordinate
        band_cols: list[dict] = []
        cur_y = None
        cur   = {c: [] for c in bounds}

        for cy, cx, text in words:
            if cur_y is None or abs(cy - cur_y) > BAND:
                if any(cur.values()):
                    band_cols.append(cur)
                cur   = {c: [] for c in bounds}
                cur_y = cy
            cur[_word_col(cx, bounds)].append(text)

        if any(cur.values()):
            band_cols.append(cur)

        # Merge continuation bands into the same lease row
        merged: list[dict] = []
        for band in band_cols:
            is_new = any(_LEASE_RE.match(t) for t in band.get('lease_no', []))
            if is_new or not merged:
                merged.append({c: list(v) for c, v in band.items()})
            else:
                for col, ws in band.items():
                    merged[-1][col].extend(ws)

        # Format as labeled pipe-separated lines
        lines = []
        for row in merged:
            lease = " ".join(row.get('lease_no', [])).strip()
            if not lease:
                continue
            lease = re.sub(r'^[I1](\d{5})', r'L\1', lease)   # fix misread L
            # Strip leading punctuation from date
            date  = re.sub(r'^[\[|]|[\]|]$', '', " ".join(row.get('date', [])).strip())
            lines.append(
                f"LEASE: {lease} | "
                f"LESSOR: {' '.join(row.get('lessor',[])).strip()} | "
                f"LESSEE: {' '.join(row.get('lessee',[])).strip()} | "
                f"DATE: {date} | "
                f"BOOK: {' '.join(row.get('book',[])).strip()} | "
                f"PAGE: {' '.join(row.get('page',[])).strip()} | "
                f"DESC: {' '.join(row.get('description',[])).strip()}"
            )
        ocr_text = _fix_ocr("\n".join(lines))

    else:
        # ── Fallback: plain tab-separated text ──────────────────────────────
        words.sort(key=lambda w: (w[0], w[1]))
        rows, cur_y, cur_band = [], None, []
        for cy, cx, text in words:
            if cur_y is None or abs(cy - cur_y) > 18:
                if cur_band:
                    rows.append(sorted(cur_band, key=lambda x: x[0]))
                cur_band = [(cx, text)]
                cur_y = cy
            else:
                cur_band.append((cx, text))
        if cur_band:
            rows.append(sorted(cur_band, key=lambda x: x[0]))
        clean = [r for r in rows if any(len(t) > 2 for _, t in r)]
        ocr_text = _fix_ocr("\n".join("\t".join(t for _, t in r) for r in clean))

    if debug:
        print(f"\n--- OCR TEXT ---\n{ocr_text}\n---")

    return ocr_text


# ── LLM ────────────────────────────────────────────────────────────────────────

def load_llm(model_path: str, device: str, quiet: bool) -> tuple:
    if not quiet:
        print(f"\nLoading LLM: {model_path}")

    load_kwargs: dict = {
        "low_cpu_mem_usage": True,
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
    }
    if device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = device

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model     = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.eval()

    if not quiet:
        try:
            dev    = next(model.parameters()).device
            params = sum(p.numel() for p in model.parameters()) / 1e9
            print(f"  device     : {dev}")
            print(f"  parameters : {params:.2f} B")
        except Exception:
            pass
        if torch.cuda.is_available():
            print("  VRAM usage:")
            for i in range(torch.cuda.device_count()):
                alloc = torch.cuda.memory_allocated(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                name  = torch.cuda.get_device_properties(i).name
                print(f"    GPU {i} ({name}): {alloc:.1f} / {total:.1f} GB")

    return model, tokenizer


def run_llm(model, tokenizer, prompt: str,
            max_new_tokens: int = 2048) -> str:
    """Single LLM inference pass on plain text."""
    messages = [
        {"role": "system",  "content": _SYSTEM_PROMPT},
        {"role": "user",    "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(
        next(model.parameters()).device
    )
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ── JSON parsing (identical to ogl_qwen.py) ───────────────────────────────────

def _strip_fences(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$",          "", text.strip())
    return text.strip()


def _find_balanced_array(text: str) -> Optional[list]:
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    result = json.loads(text[start : i + 1])
                    return result if isinstance(result, list) else None
                except json.JSONDecodeError:
                    break
    return None


def _scrape_objects(text: str) -> Optional[list]:
    rows, seen = [], set()
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                chunk = text[start : i + 1]
                try:
                    obj = json.loads(chunk)
                    key = json.dumps(obj, sort_keys=True)
                    if key not in seen:
                        seen.add(key)
                        rows.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None
    return rows or None


def _parse_json(text: str) -> Optional[list]:
    text = _strip_fences(text)
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass
    result = _find_balanced_array(text)
    if result is not None:
        return result
    if text.strip().startswith("{"):
        try:
            return [json.loads(text.strip())]
        except json.JSONDecodeError:
            pass
    return _scrape_objects(text)


_REQUIRED = ("lease_no", "lessor", "lessee", "date", "book", "page", "description")


def _is_blank_row(row: dict) -> bool:
    return all(not str(row.get(k, "")).strip() for k in _REQUIRED)


def _normalise(raw: dict) -> dict:
    row = {k: str(raw.get(k, "")).strip() for k in _REQUIRED}
    extras = {k: v for k, v in raw.items() if k not in _REQUIRED}
    if extras:
        row["_extra"] = json.dumps(extras, ensure_ascii=False)
    return row


def parse_response(text: str) -> tuple[list[dict], bool]:
    raw = _parse_json(text)
    if raw is None or not isinstance(raw, list):
        return [], False
    rows = [_normalise(r) for r in raw if isinstance(r, dict)]
    rows = [r for r in rows if not _is_blank_row(r)]
    return rows, True


# ── page processing ───────────────────────────────────────────────────────────

def _page_count(pdf_path: str) -> int:
    try:
        out = subprocess.run(
            ["pdfinfo", pdf_path], capture_output=True, text=True, timeout=10
        ).stdout
        for line in out.splitlines():
            m = re.match(r"Pages:\s+(\d+)", line)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return 9999


def process_page(model, tokenizer, pdf_path: str, page_num: int,
                 dpi: int, quiet: bool, debug: bool = False,
                 ocr_only: bool = False, rotate: int = 0) -> list[dict]:

    if not quiet:
        print(f"  page {page_num:>4} … ", end="", flush=True)
    t0 = time.time()

    # Render
    pages = convert_from_path(pdf_path, dpi=dpi,
                               first_page=page_num, last_page=page_num)
    if not pages:
        if not quiet:
            print("(render failed)")
        return []
    image = pages[0].convert("RGB")

    # Rotate
    if rotate != 0:
        image = image.rotate(rotate, expand=True)
        if debug:
            print(f"\n  [DEBUG] --rotate {rotate}° → {image.size}")
    elif image.width > image.height:
        image = image.rotate(90, expand=True)
        if debug:
            print(f"\n  [DEBUG] auto-rotated landscape → {image.size}")

    # OCR
    t_ocr = time.time()
    ocr_text = run_ocr(image, debug=debug)
    ocr_elapsed = time.time() - t_ocr

    if not ocr_text.strip():
        if not quiet:
            print("(no OCR text)")
        return []

    if ocr_only:
        print(f"\n--- OCR (page {page_num}) ---\n{ocr_text}\n---")
        return []

    # LLM
    t_llm = time.time()
    prompt   = _EXTRACTION_PROMPT_TEMPLATE.format(ocr_text=ocr_text)
    response = run_llm(model, tokenizer, prompt)
    llm_elapsed = time.time() - t_llm

    if debug:
        print(f"\n  [DEBUG] OCR: {ocr_elapsed:.1f}s  LLM: {llm_elapsed:.1f}s")
        print(f"\n--- RAW RESPONSE (page {page_num}) ---\n{response}\n---")

    rows, ok = parse_response(response)

    # Retry on empty / bad JSON
    for attempt in range(1, MAX_RETRIES + 1):
        if ok and rows:
            break
        if not quiet:
            print(f"(retry {attempt}) ", end="", flush=True)
        retry_prompt = _RETRY_PROMPT_TEMPLATE.format(ocr_text=ocr_text)
        response = run_llm(model, tokenizer, retry_prompt)
        if debug:
            print(f"\n--- RETRY {attempt} (page {page_num}) ---\n{response}\n---")
        rows, ok = parse_response(response)

    elapsed = time.time() - t0
    if not quiet:
        label = f"{len(rows)} row{'s' if len(rows) != 1 else ''}" if ok else "parse FAILED"
        print(f"{label}  [{elapsed:.1f}s  OCR {ocr_elapsed:.1f}s + LLM {llm_elapsed:.1f}s]")

    if not ok:
        print(f"\n  !! Page {page_num} parse failed.\n", file=sys.stderr)

    for r in rows:
        r["_pdf_page"]    = page_num
        r["_source_file"] = os.path.basename(pdf_path)

    return rows


def process_pdf(model, tokenizer, pdf_path: str,
                start: int, end: Optional[int], dpi: int,
                filters: list[str], quiet: bool,
                debug: bool = False, ocr_only: bool = False,
                rotate: int = 0) -> list[dict]:
    if not quiet:
        print(f"\n{pdf_path}")
    total = _page_count(pdf_path)
    last  = end if end else total
    if not quiet:
        print(f"  {total} pages total — processing {start}–{last}")

    all_rows: list[dict] = []
    for pn in range(start, last + 1):
        rows = process_page(model, tokenizer, pdf_path, pn, dpi,
                            quiet, debug, ocr_only, rotate)
        if filters:
            rows = [r for r in rows
                    if all(f.upper() in
                           " ".join(str(v) for v in r.values()).upper()
                           for f in filters)]
        all_rows.extend(rows)

    if not quiet and not ocr_only:
        print(f"  ─── {len(all_rows)} rows extracted from "
              f"{os.path.basename(pdf_path)}")
    return all_rows


# ── Excel output (identical to ogl_qwen.py) ──────────────────────────────────

_PREFERRED = ["_pdf_page", "_source_file", "lease_no", "lessor", "lessee",
              "date", "book", "page", "description", "_extra"]

_LABELS = {
    "_pdf_page": "PDF Page", "_source_file": "Source File",
    "lease_no": "Lease No", "lessor": "Lessor", "lessee": "Lessee",
    "date": "Date", "book": "Book", "page": "Page",
    "description": "Description", "_extra": "Extra Fields",
}

_WIDTHS = {
    "PDF Page": 8, "Source File": 28, "Lease No": 14,
    "Lessor": 35, "Lessee": 35, "Date": 14,
    "Book": 8, "Page": 8, "Description": 70, "Extra Fields": 30,
}


def write_excel(rows: list[dict], path: str) -> None:
    if not EXCEL_OK:
        print("  (Excel skipped — install openpyxl)")
        return

    seen = {c: True for c in _PREFERRED}
    for r in rows:
        for k in r:
            seen.setdefault(k, True)
    keys   = list(seen.keys())
    labels = [_LABELS.get(k, k) for k in keys]
    data   = [[str(r.get(k, "")).strip() for k in keys] for r in rows]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "OGL Catalog"

    hdr_fill  = PatternFill("solid", start_color="1F4E79")
    hdr_font  = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    hdr_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.append(labels)
    for cell in ws[1]:
        cell.font = hdr_font; cell.fill = hdr_fill; cell.alignment = hdr_align
    ws.row_dimensions[1].height = 30

    alt_fill  = PatternFill("solid", start_color="EBF3FB")
    base_fill = PatternFill("solid", start_color="FFFFFF")
    data_font = Font(name="Arial", size=9)
    wrap_set  = {"Description", "Lessor", "Lessee"}

    for ri, row_data in enumerate(data, start=2):
        ws.append(row_data)
        fill = alt_fill if ri % 2 == 0 else base_fill
        for ci, cell in enumerate(ws[ri], start=1):
            cell.font  = data_font
            cell.fill  = fill
            cell.alignment = Alignment(
                wrap_text=(labels[ci - 1] in wrap_set), vertical="top"
            )

    for ci, label in enumerate(labels, start=1):
        hint   = _WIDTHS.get(label, 18)
        actual = max(
            (len(str(ws.cell(row=r, column=ci).value or ""))
             for r in range(1, len(data) + 2)),
            default=hint,
        )
        ws.column_dimensions[
            openpyxl.utils.get_column_letter(ci)
        ].width = min(max(hint, actual + 2), 80)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)
    print(f"  XLSX ─── {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract OGL lease tables using PaddleOCR + Qwen2.5-1.5B.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
              python3 ogl_ocr.py
              python3 ogl_ocr.py --start 11 --end 11 --debug
              python3 ogl_ocr.py --start 11 --end 11 --ocr-only
              python3 ogl_ocr.py --model ~/qwen_llm_weights --start 11
              python3 ogl_ocr.py Book_0001*.pdf --start 11 --filter T05N
        """),
    )
    ap.add_argument("pdfs",     nargs="*",
                    help="PDF files — omit to be prompted")
    ap.add_argument("--model",  default=DEFAULT_LLM,
                    help=f"LLM weights path or HF repo (default: {DEFAULT_LLM})")
    ap.add_argument("--start",  type=int, default=11)
    ap.add_argument("--end",    type=int, default=None)
    ap.add_argument("--dpi",    type=int, default=DEFAULT_DPI)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--filter", dest="filters", action="append", default=[],
                    metavar="TEXT")
    ap.add_argument("--rotate", type=int, default=0,
                    choices=[0, 90, 180, 270],
                    help="Rotate pages before OCR. 0 = auto-detect landscape.")
    ap.add_argument("-q", "--quiet",    action="store_true")
    ap.add_argument("--debug",          action="store_true",
                    help="Print OCR text and raw LLM response per page")
    ap.add_argument("--ocr-only",       action="store_true",
                    help="Print OCR text only — skip LLM (useful for debugging OCR)")
    args = ap.parse_args()

    if args.pdfs:
        pdfs = args.pdfs
    else:
        raw  = input("PDF file to extract (or comma-separated list): ").strip()
        pdfs = [p.strip() for p in raw.split(",") if p.strip()]
        if not pdfs:
            sys.exit("No file entered.")

    if args.ocr_only:
        model, tokenizer = None, None
    else:
        model, tokenizer = load_llm(args.model, args.device, args.quiet)

    all_rows: list[dict] = []
    for pdf in pdfs:
        if not os.path.isfile(pdf):
            print(f"WARNING: '{pdf}' not found — skipping.", file=sys.stderr)
            continue
        all_rows.extend(
            process_pdf(model, tokenizer, pdf,
                        args.start, args.end, args.dpi,
                        args.filters, args.quiet, args.debug,
                        args.ocr_only, args.rotate)
        )

    if args.ocr_only:
        return

    if not all_rows:
        print("No rows extracted.  Check --start / --end and --filter values.")
        sys.exit(0)

    base = Path(pdfs[0]).stem if len(pdfs) == 1 else "combined_catalog"
    write_excel(all_rows, f"{base}_catalog.xlsx")
    print(f"\nDone — {len(all_rows)} total rows.")


if __name__ == "__main__":
    main()


# =============================================================================
# SETUP
# =============================================================================
#
# 1. SYSTEM PACKAGES (Ubuntu)
#    sudo apt-get install -y python3 python3-pip python3-venv poppler-utils \
#                            libgl1 libglib2.0-0
#
# 2. VIRTUAL ENVIRONMENT
#    python3 -m venv ~/ogl_env && source ~/ogl_env/bin/activate
#
# 3. PYTHON PACKAGES
#
#    OCR engine (traditional, no neural nets, ~0.5s/page):
#      sudo apt-get install -y tesseract-ocr
#      pip install pytesseract
#
#    LLM + supporting libraries:
#      pip install torch torchvision transformers accelerate \
#                  pdf2image Pillow numpy openpyxl \
#                  --index-url https://download.pytorch.org/whl/cu121
#
# 4. DOWNLOAD LLM WEIGHTS  (~3 GB)
#    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
#        --local-dir ~/qwen_llm_weights
#
#    PaddleOCR downloads its own model weights automatically on first run.
#
# 5. RUN
#    # First run — check OCR is reading the page correctly:
#    python3 ogl_ocr.py --model ~/qwen_llm_weights --start 11 --end 11 --ocr-only
#
#    # Full extraction:
#    python3 ogl_ocr.py --model ~/qwen_llm_weights --start 11
#
#    # If pages are rotated 270°:
#    python3 ogl_ocr.py --model ~/qwen_llm_weights --start 11 --rotate 270
#
# EXPECTED PERFORMANCE (28 GB VRAM, RTX 4070 + 4060 Ti)
#   OCR per page  : 1–2 s  (CPU)
#   LLM per page  : 2–5 s  (GPU, Qwen2.5-1.5B)
#   Total         : ~3–8 s/page  vs 1–3 min/page for Qwen2-VL-7B
#
# =============================================================================
