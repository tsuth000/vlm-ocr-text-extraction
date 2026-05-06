#!/usr/bin/env python3
"""
ogl_catalog.py  —  OGL Exhibit Table Extractor
========================================================
Extracts lease tables from watermarked county clerk assignment
PDFs.  Works across different column layouts, orientations, and document
formats without manual calibration.

Pipeline per page:
  1. Auto-detect rotation (0° vs 270°) by comparing header keyword counts.
  2. Adaptive threshold to remove translucent watermarks.
  3. img2table detects table cell bounding boxes from visible grid lines.
  4. Per-cell OCR on clean image crops (PSM 6) — better than full-page OCR.
  5. Header row auto-identifies column names.
  6. Regex fallback extracts TWN/RNG/Section from Description text.

Usage:
  python3 ogl_catalog.py assignment.pdf
  python3 ogl_catalog.py assignment.pdf --start 11 --filter "016N" --filter "023W"
  python3 ogl_catalog.py *.pdf --start 11
  python3 ogl_catalog.py assignment.pdf --dpi 400

Output: <basename>_catalog.csv  and  <basename>_catalog.xlsx
Setup:  see bottom of this file.
"""

import argparse, csv, os, re, subprocess, sys
from pathlib import Path

# ── dependencies ───────────────────────────────────────────────────────────────
try:
    from pdf2image import convert_from_path
except ImportError:
    sys.exit("Run:  pip install pdf2image")
try:
    from PIL import Image
except ImportError:
    sys.exit("Run:  pip install Pillow")
try:
    import cv2, numpy as np
except ImportError:
    sys.exit("Run:  pip install opencv-python-headless numpy")
try:
    import pytesseract
    from pytesseract import Output
except ImportError:
    sys.exit("Run:  pip install pytesseract")
try:
    from img2table.document import Image as IT_Image
    from img2table.ocr import TesseractOCR
    IMG2TABLE_OK = True
except ImportError:
    IMG2TABLE_OK = False
    print("WARNING: img2table not installed — falling back to word-position extraction.")
    print("         Run:  pip install img2table")

try:
    import pandas as pd
    import openpyxl
    EXCEL_OK = True
except ImportError:
    EXCEL_OK = False

# ── column header vocabulary ───────────────────────────────────────────────────
HEADER_VOCAB = {
    'LEASE', 'LESSOR', 'LESSEE', 'DATE', 'RECORDING',
    'BOOK', 'PAGE', 'DESCRIPTION', 'COUNTY', 'STATE',
    'NO', 'NO.', 'DOC', 'GROSS', 'TWN', 'RNG', 'SEC',
}

# Canonical column name mapping from header cell text
COL_MAP_RULES = [
    ('DESCRIPTION', 'description'),
    ('LESSEE',      'lessee'),
    ('LESSOR',      'lessor'),
    ('COUNTY',      'county'),
    ('STATE',       'state'),
    ('GROSS',       'gross'),
    ('TWN',         'twn'),
    ('RNG',         'rng'),
    ('SEC',         'sec'),
    ('DOC',         'doc_no'),
]

NOISE_RE = [
    re.compile(r'[A-Z]*COUNTYRECORDS(\.COM)?', re.I),
    re.compile(r'VIEW ADDITIONAL', re.I),
    re.compile(r'OFFICIAL\s*COPY', re.I),
    re.compile(r'NOT\s+AN\s+OFFICIAL', re.I),
    re.compile(r'State of [A-Z][a-z]+', re.I),
    re.compile(r'\w+ County Clerk', re.I),
    re.compile(r'I-[O0]-\d+', re.I),
    re.compile(r'Exhibit\s+[A-Z][\s\-]', re.I),
    re.compile(r'Page\s+\d+\s+of\s+\d+', re.I),
    re.compile(r'^\s*[|\-=\s/\\]+\s*$'),
]


def is_noise(text):
    t = text.strip()
    return not t or len(t) < 2 or any(p.search(t) for p in NOISE_RE)


# ── image preprocessing ────────────────────────────────────────────────────────

def adaptive_threshold(pil_gray, block=25, offset=8):
    """Adaptive Gaussian threshold: kills watermarks, preserves dark ink."""
    arr = np.array(pil_gray)
    binary = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, block, offset)
    return Image.fromarray(binary)


def preprocess(pil_img, rotation):
    """Rotate and adaptive-threshold a page image.
    Returns (binary_proc, gray_rotated) — both at the same pixel dimensions.
    """
    rotated = pil_img.rotate(rotation, expand=True) if rotation else pil_img.copy()
    gray    = rotated.convert('L')
    binary  = adaptive_threshold(gray)
    return binary, gray


def detect_rotation(pil_img, dpi=150):
    """
    Compare header-keyword counts at 0° and 270°.
    Returns the rotation angle that yields the most recognisable column headers.
    """
    best_rot, best_count = 0, -1
    for rot in (0, 270):
        proc, _ = preprocess(pil_img, rot)
        data  = pytesseract.image_to_data(proc, output_type=Output.DICT,
                                           config='--psm 6 --oem 3')
        count = sum(1 for t in data['text']
                    if str(t).strip().upper().rstrip('.,|') in HEADER_VOCAB)
        if count > best_count:
            best_count, best_rot = count, rot
    return best_rot


# ── per-cell OCR ───────────────────────────────────────────────────────────────

def ocr_cell(proc_img, bbox, orig_gray=None, border_trim=2):
    """
    Per-cell OCR with strategy chosen by cell size:
      Small cells  (<60px tall, e.g. Book/Page numbers):
          Simple threshold (T=130) + 4× upscale avoids adaptive-threshold
          artefacts that corrupt short digits in tiny cells.
      Large cells  (names, descriptions):
          Use the adaptively-preprocessed image directly with PSM 6.
    proc_img  : adaptively-thresholded PIL image (for structure + large cells)
    orig_gray : PIL grayscale of the rotated page (for small cell re-threshold)
    """
    x1 = max(0, int(bbox.x1) + border_trim)
    y1 = max(0, int(bbox.y1) + border_trim)
    x2 = min(proc_img.width,  int(bbox.x2) - border_trim)
    y2 = min(proc_img.height, int(bbox.y2) - border_trim)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return ""

    cell_h = y2 - y1

    if cell_h < 60 and orig_gray is not None:
        # Small cell: simple threshold + 4× upscale
        arr = np.array(orig_gray)[y1:y2, x1:x2]
        arr = np.where(arr <= 130, 0, 255).astype(np.uint8)
        arr = cv2.resize(arr, (arr.shape[1]*4, arr.shape[0]*4),
                         interpolation=cv2.INTER_LANCZOS4)
        arr = cv2.copyMakeBorder(arr, 20, 20, 20, 20,
                                  cv2.BORDER_CONSTANT, value=255)
        crop = Image.fromarray(arr)
        psm  = 7     # single text line
    else:
        crop = proc_img.crop((x1, y1, x2, y2))
        psm  = 6     # uniform block of text

    text = pytesseract.image_to_string(crop, config=f'--psm {psm} --oem 3').strip()
    text = re.sub(r'[|\[\]\{\}\\~`]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^[\s\-=_,.:;]+|[\s\-=_,.:;]+$', '', text)
    return text if len(text.replace(' ', '')) >= 1 else ""


# ── header detection and column naming ────────────────────────────────────────

def map_cell_to_col(text):
    """Map header cell text to a canonical column name."""
    t = text.upper()
    for keyword, col_name in COL_MAP_RULES:
        if keyword in t:
            return col_name
    # Catch BOOK / PAGE / DATE / LEASE NO variants
    if 'BOOK' in t and 'PAGE' in t:
        return '_book_page'    # merged header — handled separately
    if 'COUNTY' in t and 'STATE' in t:
        return '_county_state'
    if 'BOOK' in t:
        return 'book'
    if 'PAGE' in t:
        return 'page'
    if 'DATE' in t and 'RECORD' not in t:
        return 'lease_date'
    if 'RECORD' in t:
        return 'recording_date'
    if ('LEASE' in t and 'NO' in t) or t.strip() in ('NO', 'NO.', 'LEASE NO'):
        return 'lease_no'
    if 'LEASE' in t:
        return 'lease_no'
    return None


def identify_header_and_columns(rows, proc_img, orig_gray=None):
    """
    Scan rows to find the header row. Returns (header_row_idx, col_names_dict).
    col_names_dict: {column_index -> canonical_name}
    """
    for row_idx, cells in rows.items():
        cell_texts = [ocr_cell(proc_img, c.bbox, orig_gray=orig_gray) for c in cells]
        combined   = ' '.join(cell_texts).upper()
        hits = sum(1 for kw in HEADER_VOCAB if kw in combined)
        if hits < 4:
            continue

        # Found header — assign names
        col_names = {}
        n_cols    = len(cells)
        for ci, text in enumerate(cell_texts):
            name = map_cell_to_col(text)
            if name == '_book_page':
                # Merged RECORDING* header spanning two sub-columns
                # Check right neighbour
                if ci + 1 < n_cols and ci not in col_names:
                    col_names[ci]     = 'book'
                    col_names[ci + 1] = 'page'
                elif ci not in col_names:
                    col_names[ci] = 'book'
            elif name == '_county_state':
                if ci + 1 < n_cols and ci not in col_names:
                    col_names[ci]     = 'county'
                    col_names[ci + 1] = 'state'
                elif ci not in col_names:
                    col_names[ci] = 'county'
            elif name and ci not in col_names:
                col_names[ci] = name

        # Fill in any still-unassigned columns with generic names
        for ci in range(n_cols):
            if ci not in col_names:
                col_names[ci] = f'col_{ci}'

        return row_idx, col_names

    return -1, {}


# ── img2table-based extraction ─────────────────────────────────────────────────

def extract_with_img2table(proc_img, orig_gray, quiet):
    """
    Use img2table to detect table cells, then per-cell OCR.
    proc_img  : adaptive-threshold image (for structure detection)
    orig_gray : grayscale of rotated page (for small-cell re-threshold OCR)
    Returns list of row dicts.
    """
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        tmp = f.name
    proc_img.save(tmp)

    try:
        ocr_engine = TesseractOCR(n_threads=2, lang="eng")
        doc        = IT_Image(tmp)
        tables     = doc.extract_tables(ocr=ocr_engine, implicit_rows=True,
                                         borderless_tables=False, min_confidence=40)
    finally:
        os.unlink(tmp)

    if not tables:
        return []

    tbl      = tables[0]
    rows_raw = tbl.content

    header_idx, col_names = identify_header_and_columns(rows_raw, proc_img, orig_gray)

    if not col_names:
        return []

    records = []
    for row_idx, cells in rows_raw.items():
        if row_idx <= header_idx:
            continue
        rec = {}
        for ci, cell in enumerate(cells):
            col  = col_names.get(ci, f'col_{ci}')
            text = ocr_cell(proc_img, cell.bbox, orig_gray=orig_gray)
            if text and not is_noise(text):
                rec[col] = text
        if rec and len(rec) >= 2:
            records.append(rec)

    return records


# ── fallback: word-position extraction ────────────────────────────────────────
# Used when img2table is not installed or finds 0 tables.

def _fallback_columns():
    return [
        ("lease_no",       0.000, 0.060),
        ("lessor",         0.060, 0.215),
        ("lessee",         0.215, 0.340),
        ("lease_date",     0.340, 0.395),
        ("recording_date", 0.395, 0.445),
        ("book",           0.445, 0.475),
        ("page",           0.475, 0.520),
        ("doc_no",         0.520, 0.570),
        ("county",         0.570, 0.620),
        ("state",          0.620, 0.660),
        ("gross",          0.660, 0.700),
        ("twn",            0.700, 0.730),
        ("rng",            0.730, 0.760),
        ("sec",            0.760, 0.820),
        ("description",    0.820, 1.000),
    ]


def extract_fallback(proc_img, quiet):
    """Word-position extraction (used when img2table unavailable or yields no tables)."""
    data = pytesseract.image_to_data(proc_img, output_type=Output.DICT,
                                      config='--psm 6 --oem 3')
    w    = proc_img.width
    words = []
    for i in range(len(data['text'])):
        t    = str(data['text'][i]).strip()
        conf = int(data['conf'][i])
        if not t or conf < 35 or is_noise(t):
            continue
        words.append({'text': t, 'x': data['left'][i] + data['width'][i]/2,
                      'y': data['top'][i]})

    # Detect columns dynamically
    cols = _detect_columns_from_words(words, w) or _fallback_columns()

    # Cluster into row bands
    words.sort(key=lambda w: (w['y'], w['x']))
    bands, cur = [], [words[0]] if words else []
    for wrd in words[1:]:
        if abs(wrd['y'] - cur[-1]['y']) <= 22:
            cur.append(wrd)
        else:
            bands.append(cur)
            cur = [wrd]
    if cur:
        bands.append(cur)

    col_ranges = [(n, lo * w, hi * w) for n, lo, hi in cols]

    records = []
    for band in bands:
        rec = {}
        for wrd in band:
            if is_noise(wrd['text']):
                continue
            for col_name, lo, hi in col_ranges:
                if lo <= wrd['x'] < hi:
                    rec[col_name] = (rec.get(col_name, '') + ' ' + wrd['text']).strip()
                    break
            else:
                rec['description'] = (rec.get('description', '') + ' ' + wrd['text']).strip()

        rec = {k: v.strip() for k, v in rec.items() if v.strip()}
        lessor = rec.get('lessor', '')
        has_loc = any(rec.get(f, '') for f in ('twn', 'rng', 'sec')) or \
                  bool(re.search(r'T\d{2,3}[NS]|SEC\s*\d', rec.get('description', ''), re.I))
        if lessor and (has_loc or rec.get('book', '')):
            records.append(rec)

    return records


def _detect_columns_from_words(words, img_width):
    detected = {}
    dates    = []
    for w in words:
        t  = w['text'].upper().rstrip('.,|[]')
        xf = w['x'] / img_width
        if w['y'] > 700 or t not in HEADER_VOCAB:
            continue
        if t == 'DATE':
            dates.append(xf)
        elif t in ('LEASE', 'NO', 'NO.') and 'lease_no' not in detected:
            detected['lease_no'] = xf
        elif t == 'LESSOR':   detected['lessor']       = xf
        elif t == 'LESSEE':   detected['lessee']       = xf
        elif t == 'BOOK':     detected['book']         = xf
        elif t == 'PAGE':     detected['page']         = xf
        elif t == 'COUNTY':   detected['county']       = xf
        elif t == 'STATE':    detected['state']        = xf
        elif t == 'DESCRIPTION': detected['description'] = xf
        elif t == 'GROSS':    detected['gross']        = xf
        elif t == 'TWN':      detected['twn']          = xf
        elif t == 'RNG':      detected['rng']          = xf
        elif t == 'SEC' and xf > 0.4: detected['sec'] = xf
        elif t == 'RECORDING': detected['recording_date'] = xf

    dates.sort()
    if dates:
        detected.setdefault('lease_date', dates[0])
    if len(dates) >= 2:
        detected.setdefault('recording_date', dates[1])

    if len(detected) < 5:
        return None

    sorted_cols = sorted(detected.items(), key=lambda kv: kv[1])
    boundaries  = []
    for i, (col, xf) in enumerate(sorted_cols):
        lo = 0.0 if i == 0 else (sorted_cols[i-1][1] + xf) / 2
        hi = 1.0 if i == len(sorted_cols)-1 else (xf + sorted_cols[i+1][1]) / 2
        boundaries.append((col, lo, hi))
    return boundaries


# ── location extraction from description ─────────────────────────────────────

def extract_location_from_description(rec):
    """Parse TWN / RNG / SEC from description if those fields are empty/garbled."""
    text = ' '.join([
        rec.get('sec', ''), rec.get('description', ''),
        rec.get('rng', ''), rec.get('twn', ''),
    ])
    # Normalise OCR errors: O→0 in numeric context
    text = re.sub(r'(?<=[A-Z])O(?=\d)', '0', text)
    text = re.sub(r'\bO(?=\d{2})', '0', text)

    current_twn = rec.get('twn', '').strip()
    if not re.fullmatch(r'\d{2,3}[NS]', current_twn, re.I):
        m = re.search(r'\bT\s*(\d{2,3})\s*([NS])\b', text, re.I)
        if m:
            rec['twn'] = f"{int(m.group(1)):03d}{m.group(2).upper()}"

    current_rng = rec.get('rng', '').strip()
    if not re.fullmatch(r'\d{2,3}[EW]', current_rng, re.I):
        m = re.search(r'\bR\s*(\d{2,3})\s*([EW])\b', text, re.I)
        if m:
            rec['rng'] = f"{int(m.group(1)):03d}{m.group(2).upper()}"

    current_sec = rec.get('sec', '').strip()
    if not re.fullmatch(r'\d{2,3}', current_sec):
        m = re.search(r'\bSec(?:tion)?\s*(\d{1,3})\b', text, re.I)
        if m:
            rec['sec'] = str(int(m.group(1))).zfill(3)
        elif not current_sec:
            m = re.search(r'\b(0\d{2})\b', text)
            if m:
                rec['sec'] = m.group(1)


# ── page-level processing ─────────────────────────────────────────────────────

def process_page(pdf_path, page_num, dpi, quiet):
    if not quiet:
        print(f"  page {page_num:>4} ... ", end="", flush=True)

    pages = convert_from_path(pdf_path, dpi=dpi,
                               first_page=page_num, last_page=page_num)
    if not pages:
        if not quiet:
            print("(no image)")
        return []

    rot            = detect_rotation(pages[0])
    proc, orig_gray = preprocess(pages[0], rot)

    records = []
    if IMG2TABLE_OK:
        records = extract_with_img2table(proc, orig_gray, quiet)
    if not records:
        records = extract_fallback(proc, quiet)

    for r in records:
        extract_location_from_description(r)

    method = "img2table" if (IMG2TABLE_OK and records) else "fallback"
    if not quiet:
        print(f"{len(records)} rows  [{rot}° {method}]")

    return records


def get_page_count(pdf_path):
    res = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        m = re.match(r"Pages:\s+(\d+)", line)
        if m:
            return int(m.group(1))
    return 9999


def process_pdf(pdf_path, start, end, dpi, filters, quiet):
    if not quiet:
        print(f"\n{pdf_path}")
    total = get_page_count(pdf_path)
    last  = end if end else total
    if not quiet:
        print(f"  {total} pages total — processing {start}–{last}")
    all_rows = []
    for pn in range(start, last + 1):
        rows = process_page(pdf_path, pn, dpi, quiet)
        for r in rows:
            r['_pdf_page']    = pn
            r['_source_file'] = os.path.basename(pdf_path)
            # Flag rows where book/page are empty
            if not r.get('book', '').strip() and not r.get('page', '').strip():
                r['_notes'] = 'Book/Page not captured'
            else:
                r['_notes'] = ''
        if filters:
            rows = [r for r in rows
                    if all(f.upper() in ' '.join(str(v) for v in r.values()).upper()
                           for f in filters)]
        all_rows.extend(rows)
    if not quiet:
        print(f"  --> {len(all_rows)} rows extracted")
    return all_rows


# ── output ────────────────────────────────────────────────────────────────────

# Preferred column order for output
PREFERRED_COLS = [
    '_pdf_page', '_source_file',
    'lease_no', 'lease_date', 'recording_date',
    'lessor', 'lessee',
    'book', 'page', 'doc_no',
    'county', 'state', 'gross',
    'twn', 'rng', 'sec',
    'description',
    '_notes',
]

COL_LABELS = {
    '_pdf_page':       'PDF Page',
    '_source_file':    'Source File',
    'lease_no':        'Lease No',
    'lease_date':      'Lease Date',
    'recording_date':  'Recording Date',
    'lessor':          'Lessor',
    'lessee':          'Lessee',
    'book':            'Book',
    'page':            'Page',
    'doc_no':          'Doc No',
    'county':          'County',
    'state':           'State',
    'gross':           'Gross Acres',
    'twn':             'Township',
    'rng':             'Range',
    'sec':             'Section',
    'description':     'Description',
    '_notes':          'Notes',
}


def clean_val(s):
    s = re.sub(r'\s+', ' ', str(s)).strip()
    return re.sub(r'^[|\-=_]+|[|\-=_]+$', '', s).strip()


def all_col_keys(rows):
    seen = {}
    for col in PREFERRED_COLS:
        seen[col] = True
    for r in rows:
        for k in r:
            seen[k] = True
    return list(seen.keys())


def write_csv(rows, path):
    fields = all_col_keys(rows)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: clean_val(r.get(k, '')) for k in fields})
    print(f"  CSV  --> {path}")


def write_excel(rows, path):
    if not EXCEL_OK:
        print("  (Excel skipped — install pandas + openpyxl)")
        return
    fields  = all_col_keys(rows)
    rename  = {k: COL_LABELS.get(k, k) for k in fields}
    cleaned = [{rename[k]: clean_val(r.get(k, '')) for k in fields} for r in rows]
    df = pd.DataFrame(cleaned)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='OGL Catalog')
        ws = writer.sheets['OGL Catalog']
        for col in ws.columns:
            max_len = max(len(str(c.value or '')) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 55)
    print(f"  XLSX --> {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Extract OGL tables from county clerk assignment PDFs.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 ogl_catalog.py assignment.pdf
  python3 ogl_catalog.py assignment.pdf --start 11 --filter "016N" --filter "023W"
  python3 ogl_catalog.py Book_0002*.pdf --start 11
  python3 ogl_catalog.py assignment.pdf --dpi 400 --csv-only
""")
    ap.add_argument('pdfs',    nargs='+')
    ap.add_argument('--start', type=int, default=11)
    ap.add_argument('--end',   type=int, default=None)
    ap.add_argument('--dpi',   type=int, default=300)
    ap.add_argument('--filter', dest='filters', action='append', default=[],
                    metavar='TEXT',
                    help='Keep rows containing TEXT (repeat for AND logic).')
    ap.add_argument('-q', '--quiet',  action='store_true')
    ap.add_argument('--csv-only',     action='store_true')
    args = ap.parse_args()

    all_rows = []
    for pdf in args.pdfs:
        if not os.path.isfile(pdf):
            print(f'WARNING: {pdf} not found', file=sys.stderr)
            continue
        all_rows.extend(process_pdf(pdf, args.start, args.end,
                                     args.dpi, args.filters, args.quiet))
    if not all_rows:
        print('No rows extracted.  Check --start and --filter.')
        sys.exit(0)

    base = Path(args.pdfs[0]).stem if len(args.pdfs) == 1 else 'combined_catalog'
    write_csv(all_rows, f'{base}_catalog.csv')
    if not args.csv_only:
        write_excel(all_rows, f'{base}_catalog.xlsx')
    print(f'\nDone — {len(all_rows)} rows total.')


if __name__ == '__main__':
    main()


# =============================================================================
# SETUP — UBUNTU
# =============================================================================
#
# 1. SYSTEM PACKAGES
#    sudo apt update
#    sudo apt install -y python3 python3-pip python3-venv \
#                        tesseract-ocr tesseract-ocr-eng \
#                        poppler-utils \
#                        libgl1-mesa-glx libglib2.0-0
#
#    Verify:  tesseract --version   (should show 5.x.x)
#
# 2. VIRTUAL ENVIRONMENT
#    python3 -m venv ogl_env
#    source ogl_env/bin/activate
#
# 3. PYTHON PACKAGES
#    pip install pdf2image Pillow pytesseract \
#                opencv-python-headless numpy \
#                img2table pandas openpyxl
#
# 4. RUN
#    # Full extract from page 11
#    python3 ogl_catalog.py "example_book.pdf" --start 11
#
#    # Filter to a specific section
#    python3 ogl_catalog.py "example_book.pdf" \
#            --start 11 --filter "016N" --filter "023W" --filter "008"
#
#    # Multiple PDFs in one pass
#    python3 ogl_catalog.py Book_0003*.pdf Book_0004*.pdf --start 11
#
#    Output: <pdf_basename>_catalog.csv  +  <pdf_basename>_catalog.xlsx
#
# 5. RE-ACTIVATE LATER
#    source ogl_env/bin/activate && python3 ogl_catalog.py ...
#
# HOW IT WORKS
#   • Adaptive thresholding (per 25×25 pixel window) removes translucent
#     watermarks while preserving dark ink — no fixed threshold needed.
#   • Rotation is auto-detected by comparing header-keyword counts at 0°
#     and 270° — works for both portrait and landscape exhibit tables.
#   • img2table detects the actual table grid lines to locate cells,
#     eliminating the need to guess column boundary fractions.
#   • Each detected cell is cropped and OCR'd individually (PSM 6)
#     for better per-cell accuracy than whole-page OCR.
#   • If img2table finds no tables, the script falls back to the
#     word-position approach with dynamic column detection.
#   • TWN / RNG / SEC are extracted from the Description field via regex
#     if those dedicated columns are absent (e.g. older exhibit layouts).
#
# =============================================================================
