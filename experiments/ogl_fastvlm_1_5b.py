#!/usr/bin/env python3
"""
ogl_fastvlm_1_5b.py  —  OGL Exhibit Table Extractor  (FastVLM-1.5B edition)
================================================================================
Uses Apple's FastVLM-1.5B, a compact vision-language model that fits entirely
on a single GPU.  Faster than the 7B, uses ~3 GB VRAM.

FastVLM uses the LLaVA-Qwen2 architecture with a custom generate override that
handles image-token injection internally via model.generate(images=px).

Pipeline per page
-----------------
  1. Render PDF page to PIL image          (pdf2image / poppler)
  2. Preprocess image via vision tower's own processor
  3. Tokenise prompt with IMAGE_TOKEN_INDEX (-200) splice
  4. Run FastVLM inference  →  raw text
  5. Parse JSON with multi-stage fallback
  6. Retry up to MAX_RETRIES on bad output
  7. Write formatted Excel workbook

Usage
-----
  python3 ogl_fastvlm_1_5b.py
  python3 ogl_fastvlm_1_5b.py --model ~/fastvlm_1_5b_weights --start 11
  python3 ogl_fastvlm_1_5b.py --start 11 --end 11 --debug
  python3 ogl_fastvlm_1_5b.py --start 11 --end 11 --describe

Output: <basename>_catalog.xlsx

Download weights:
  huggingface-cli download apple/FastVLM-1.5B --local-dir ~/fastvlm_1_5b_weights
"""

import argparse, json, os, re, subprocess, sys, textwrap, time
from pathlib import Path
from typing import Optional

# ── dependencies ───────────────────────────────────────────────────────────────

try:
    from pdf2image import convert_from_path
except ImportError:
    sys.exit("Missing: pip install pdf2image  (also needs poppler)")

try:
    from PIL import Image
except ImportError:
    sys.exit("Missing: pip install Pillow")

try:
    import torch
except ImportError:
    sys.exit("Missing: pip install torch")

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
except ImportError:
    sys.exit("Missing: pip install transformers accelerate")

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    EXCEL_OK = True
except ImportError:
    EXCEL_OK = False
    print("WARNING: openpyxl not installed — Excel output disabled.")

# FastVLM splices image features at this sentinel token id in the input sequence
IMAGE_TOKEN_INDEX = -200


# ── constants ──────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "apple/FastVLM-1.5B"
DEFAULT_DPI   = 200
MAX_RETRIES   = 2


# ── prompts ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = "You extract table data from document images and output JSON."

EXTRACTION_PROMPT = (
    'Extract every row from the lease table. Output a JSON array of objects.\n'
    'Keys: "lease_no", "lessor", "lessee", "date", "book", "page", "description"\n'
    'Example: [{"lease_no":"L20001.01","lessor":"JANE Q SAMPLE",'
    '"lessee":"EXAMPLE ENERGY PARTNERS III, LLC","date":"01/15/2010",'
    '"book":"512","page":"233","description":"T05N R10W SEC 12; LOT 5"}]\n'
    'Lessor = landowner (person/family). Lessee = oil company (LLC/LP/Inc).\n'
    'JSON only.'
)

RETRY_PROMPT = (
    'Output the lease table rows as a JSON array.\n'
    'Each object: {"lease_no":"...","lessor":"...","lessee":"...","date":"...",'
    '"book":"...","page":"...","description":"..."}\n'
    'Start with [ end with ]. JSON only.'
)

DESCRIBE_PROMPT = "Describe everything visible in this document image."


# ── model loading ──────────────────────────────────────────────────────────────

def load_model(model_path: str, device: str,
               quantize: Optional[str], quiet: bool) -> tuple:
    if not quiet:
        print(f"\nLoading model: {model_path}")

    load_kwargs: dict = {
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "device_map": "auto" if device == "auto" else device,
    }

    if quantize == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model     = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.eval()

    if not quiet:
        try:
            dev    = next(model.parameters()).device
            params = sum(p.numel() for p in model.parameters()) / 1e9
            print(f"  device     : {dev}")
            print(f"  parameters : {params:.2f} B")
            print(f"  precision  : {quantize or 'float16'}")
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


# ── inference ─────────────────────────────────────────────────────────────────

def _get_pixel_values(model, image: Image.Image):
    """Run the vision tower's own image processor on a PIL image."""
    proc = model.get_vision_tower().image_processor
    return proc(images=image, return_tensors="pt")["pixel_values"]


def _build_token_ids(tokenizer, user_text: str):
    """
    Render the chat template with a system prompt, split at <image>,
    and splice in IMAGE_TOKEN_INDEX (-200) as the visual placeholder.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": f"<image>\n{user_text}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    pre, post = rendered.split("<image>", 1)
    pre_ids  = tokenizer(pre,  return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
    img_tok  = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    return torch.cat([pre_ids, img_tok, post_ids], dim=1)


def _eos_ids(tokenizer) -> list[int]:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    for name in ("<|im_end|>", "<|im_sep|>", "<|endoftext|>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(name)
        if tid is not None and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return list(ids)


def run_vlm(model, tokenizer, image: Image.Image,
            prompt: str, max_new_tokens: int = 4096,
            debug: bool = False) -> str:
    """Single FastVLM inference pass via the built-in LLaVA generate override."""
    try:
        dev = model.model.embed_tokens.weight.device
    except AttributeError:
        dev = next(model.parameters()).device

    input_ids = _build_token_ids(tokenizer, prompt).to(dev)
    attn_mask = torch.ones_like(input_ids, device=dev)
    px        = _get_pixel_values(model, image).to(dev, dtype=model.dtype)

    if debug:
        has_img = (input_ids == IMAGE_TOKEN_INDEX).any().item()
        print(f"  [DEBUG] tokens: {input_ids.shape[1]}, "
              f"image token present: {has_img}, "
              f"px: {tuple(px.shape)}")

    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attn_mask,
            images=px,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.2,
            eos_token_id=_eos_ids(tokenizer),
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = out[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ── JSON parsing ───────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$",          "", text.strip())
    return text.strip()


def _find_balanced_array(text: str) -> Optional[list]:
    """Walk the string to find the outermost balanced [ … ] array."""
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
    """Scrape every { … } block, deduplicated by content."""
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
    """Five-stage lenient JSON parser, including flat-array coercion."""
    text = _strip_fences(text)

    # Stage 1: direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass

    # Stage 2: balanced bracket walk
    result = _find_balanced_array(text)
    if result is not None:
        return result

    # Stage 3: bare dict
    if text.strip().startswith("{"):
        try:
            return [json.loads(text.strip())]
        except json.JSONDecodeError:
            pass

    # Stage 4: scrape objects
    result = _scrape_objects(text)
    if result:
        return result

    # Stage 5: coerce flat arrays  [ lease_no, lessor, lessee, date, book, page, desc ]
    # FastVLM-1.5B sometimes outputs arrays-of-arrays instead of arrays-of-dicts
    try:
        # Prepend [ if the response starts mid-array
        attempt = text.strip()
        if not attempt.startswith("["):
            attempt = "[" + attempt
        if not attempt.endswith("]"):
            attempt = attempt + "]"
        raw = json.loads(attempt)
        if isinstance(raw, list):
            rows = []
            for item in raw:
                if isinstance(item, dict):
                    rows.append(item)
                elif isinstance(item, list) and len(item) >= 2:
                    keys = ("lease_no", "lessor", "lessee", "date",
                            "book", "page", "description")
                    rows.append({keys[i]: str(item[i]) for i in range(min(len(keys), len(item)))})
            if rows:
                return rows
    except (json.JSONDecodeError, Exception):
        pass

    return None


_REQUIRED = ("lease_no", "lessor", "lessee", "date", "book", "page", "description")


def _is_truncated(text: str) -> bool:
    """Return True if the JSON array appears to have been cut off before closing ]."""
    t = text.rstrip()
    # Ends mid-string, mid-key, or with an open brace rather than ]
    return not t.endswith("]") and ("[" in t or "{" in t)


def _is_blank_row(row: dict) -> bool:
    """Return True if every data field is empty."""
    return all(
        not str(row.get(k, "")).strip()
        for k in ("lease_no", "lessor", "lessee", "date", "book", "page", "description")
    )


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
    rows = [r for r in rows if not _is_blank_row(r)]  # drop all-empty rows
    return rows, True


# ── page processing ───────────────────────────────────────────────────────────

def process_page(model, tokenizer, pdf_path: str, page_num: int,
                 dpi: int, quiet: bool, debug: bool = False,
                 describe: bool = False, rotate: int = 0) -> list[dict]:
    if not quiet:
        print(f"  page {page_num:>4} … ", end="", flush=True)
    t0 = time.time()

    pages = convert_from_path(pdf_path, dpi=dpi,
                               first_page=page_num, last_page=page_num)
    if not pages:
        if not quiet:
            print("(render failed)")
        return []
    image = pages[0].convert("RGB")

    # Exhibit table pages are landscape, but pdf2image sometimes renders them
    # portrait with content at 90° CW.  Detect and correct automatically,
    # or use --rotate to force a specific angle (degrees counterclockwise).
    if rotate != 0:
        image = image.rotate(rotate, expand=True)
        if debug:
            print(f"\n  [DEBUG] applied --rotate {rotate}° CCW  → {image.size}")
    elif image.width > image.height:
        # Landscape image — rotate 90° CCW so the table reads top-to-bottom
        image = image.rotate(90, expand=True)
        if debug:
            print(f"\n  [DEBUG] auto-rotated landscape 90° CCW  → {image.size}")

    # --describe: just ask the model to describe the image and print, then exit
    if describe:
        print()
        print(f"--- DESCRIBE (page {page_num}) ---")
        desc = run_vlm(model, tokenizer, image, DESCRIBE_PROMPT,
                       max_new_tokens=512, debug=debug)
        print(desc)
        print("---")
        return []

    response = run_vlm(model, tokenizer, image, EXTRACTION_PROMPT, debug=debug)

    if debug:
        print(f"\n--- RAW RESPONSE (page {page_num}) ---\n{response}\n---")

    rows, ok = parse_response(response)

    # Retry if empty or all-blank rows
    for attempt in range(1, MAX_RETRIES + 1):
        if ok and len(rows) > 0:
            break
        if not quiet:
            print(f"(retry {attempt}) ", end="", flush=True)
        response = run_vlm(model, tokenizer, image, RETRY_PROMPT,
                           max_new_tokens=4096, debug=debug)
        if debug:
            print(f"\n--- RETRY {attempt} (page {page_num}) ---\n{response}\n---")
        rows, ok = parse_response(response)

    # If output was truncated mid-array, try one continuation pass
    if ok and rows and _is_truncated(response):
        if not quiet:
            print(f"(continuing) ", end="", flush=True)
        last = rows[-1]
        cont_prompt = (
            f"The previous response was cut off after lease {last.get('lease_no','?')}. "
            f"Continue the JSON array from the next row. "
            f"Return only the remaining rows as a JSON array."
        )
        cont_response = run_vlm(model, tokenizer, image, cont_prompt,
                                max_new_tokens=4096, debug=debug)
        if debug:
            print(f"\n--- CONTINUATION (page {page_num}) ---\n{cont_response}\n---")
        cont_rows, cont_ok = parse_response(cont_response)
        if cont_ok:
            rows.extend(cont_rows)

    elapsed = time.time() - t0
    if not quiet:
        label = f"{len(rows)} row{'s' if len(rows) != 1 else ''}" if ok else "parse FAILED"
        print(f"{label}  [{elapsed:.1f}s]")

    if not ok:
        print(f"\n  !! Page {page_num} parse failed. Response:\n{response}\n",
              file=sys.stderr)

    for r in rows:
        r["_pdf_page"]    = page_num
        r["_source_file"] = os.path.basename(pdf_path)

    return rows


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


def process_pdf(model, tokenizer, pdf_path: str,
                start: int, end: Optional[int], dpi: int,
                filters: list[str], quiet: bool,
                debug: bool = False, describe: bool = False,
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
                            quiet, debug, describe, rotate)
        if filters:
            rows = [r for r in rows
                    if all(f.upper() in
                           " ".join(str(v) for v in r.values()).upper()
                           for f in filters)]
        all_rows.extend(rows)

    if not quiet and not describe:
        print(f"  ─── {len(all_rows)} rows extracted from "
              f"{os.path.basename(pdf_path)}")
    return all_rows


# ── Excel output ──────────────────────────────────────────────────────────────

_PREFERRED = [
    "_pdf_page", "_source_file",
    "lease_no", "lessor", "lessee", "date",
    "book", "page", "description", "_extra",
]

_LABELS = {
    "_pdf_page":    "PDF Page",
    "_source_file": "Source File",
    "lease_no":     "Lease No",
    "lessor":       "Lessor",
    "lessee":       "Lessee",
    "date":         "Date",
    "book":         "Book",
    "page":         "Page",
    "description":  "Description",
    "_extra":       "Extra Fields",
}

_WIDTHS = {
    "PDF Page": 8, "Source File": 28, "Lease No": 14,
    "Lessor": 35, "Lessee": 35, "Date": 14,
    "Book": 8, "Page": 8, "Description": 70, "Extra Fields": 30,
}


def _col_keys(rows: list[dict]) -> list[str]:
    seen = {c: True for c in _PREFERRED}
    for r in rows:
        for k in r:
            seen.setdefault(k, True)
    return list(seen.keys())


def write_excel(rows: list[dict], path: str) -> None:
    if not EXCEL_OK:
        print("  (Excel skipped — install pandas + openpyxl)")
        return

    keys   = _col_keys(rows)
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
        cell.font      = hdr_font
        cell.fill      = hdr_fill
        cell.alignment = hdr_align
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
        description="Extract OGL lease tables from county clerk PDFs "
                    "using FastVLM-1.5B.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
              python3 ogl_fastvlm_1_5b.py
              python3 ogl_fastvlm_1_5b.py --start 11 --end 11 --debug
              python3 ogl_fastvlm_1_5b.py --model ~/fastvlm_1_5b_weights --device cuda
              python3 ogl_fastvlm_1_5b.py Book_0001*.pdf --start 11 --filter T05N
        """),
    )
    ap.add_argument("pdfs",      nargs="*",
                    help="PDF files to process — omit to be prompted")
    ap.add_argument("--model",   default=DEFAULT_MODEL,
                    help=f"Local weights path or HF repo (default: {DEFAULT_MODEL})")
    ap.add_argument("--start",   type=int, default=11)
    ap.add_argument("--end",     type=int, default=None)
    ap.add_argument("--dpi",     type=int, default=DEFAULT_DPI)
    ap.add_argument("--device",  default="auto",
                    choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--quantize", default=None,
                    choices=["4bit", "8bit"],
                    help="4bit ≈ 4 GB VRAM, 8bit ≈ 8 GB VRAM")
    ap.add_argument("--filter",  dest="filters", action="append", default=[],
                    metavar="TEXT")
    ap.add_argument("-q", "--quiet",  action="store_true")
    ap.add_argument("--debug",        action="store_true",
                    help="Print raw VLM response for every page")
    ap.add_argument("--rotate",  type=int, default=0,
                    choices=[0, 90, 180, 270],
                    help="Rotate each page before processing. 0 = auto-detect "
                         "(portrait images are rotated 90° CCW automatically). "
                         "Use 270 if auto-detect goes the wrong way.")
    ap.add_argument("--describe",     action="store_true",
                    help="Ask the model to describe each page image — "
                         "use to verify the model can see the document")
    args = ap.parse_args()

    if args.pdfs:
        pdfs = args.pdfs
    else:
        raw  = input("PDF file to extract (or comma-separated list): ").strip()
        pdfs = [p.strip() for p in raw.split(",") if p.strip()]
        if not pdfs:
            sys.exit("No file entered.")

    model, tokenizer = load_model(
        args.model, args.device, args.quantize, args.quiet
    )

    all_rows: list[dict] = []
    for pdf in pdfs:
        if not os.path.isfile(pdf):
            print(f"WARNING: '{pdf}' not found — skipping.", file=sys.stderr)
            continue
        all_rows.extend(
            process_pdf(model, tokenizer, pdf,
                        args.start, args.end, args.dpi,
                        args.filters, args.quiet, args.debug,
                        args.describe, args.rotate)
        )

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
#    sudo apt-get install -y python3 python3-pip python3-venv poppler-utils
#
# 2. VIRTUAL ENVIRONMENT
#    python3 -m venv ~/ogl_env && source ~/ogl_env/bin/activate
#
# 3. PYTHON PACKAGES
#    pip install pdf2image Pillow torch torchvision transformers accelerate \
#                openpyxl bitsandbytes \
#                --index-url https://download.pytorch.org/whl/cu121
#
# 4. DOWNLOAD MODEL WEIGHTS  (~3 GB)
#    huggingface-cli download apple/FastVLM-1.5B \
#        --local-dir ~/fastvlm_1_5b_weights
#
# 5. RUN
#    python3 ogl_fastvlm_1_5b.py --model ~/fastvlm_1_5b_weights --start 11
#
#    With 28 GB VRAM, no quantization needed.
#    On a single smaller GPU: add --quantize 4bit
# =============================================================================
