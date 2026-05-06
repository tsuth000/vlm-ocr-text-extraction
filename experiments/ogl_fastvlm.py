#!/usr/bin/env python3
"""
ogl_fastvlm.py  —  OGL Exhibit Table Extractor  (FastVLM edition)
===========================================================================
Replaces the OCR/img2table/heuristic pipeline entirely with Apple's FastVLM
vision-language model.  The VLM reads each rendered PDF page as an image and
returns structured JSON — no layout detection, no column fractions, no threshold
tuning, no watermark removal needed.

FastVLM understands the page holistically: it handles "NOT AN OFFICIAL COPY"
watermarks, rotated landscape tables, merged / multi-row headers, and variable
column layouts without any document-specific configuration.

Pipeline per page
-----------------
  1. Render PDF page to PIL image          (pdf2image / poppler)
  2. Resize to MAX_IMG_SIZE long-side      (saves VRAM; VLM doesn't need 300 DPI)
  3. Build structured extraction prompt
  4. Run FastVLM inference  →  raw text
  5. Parse JSON with three-stage fallback
  6. Retry up to MAX_RETRIES times on malformed output
  7. Accumulate validated rows across pages
  8. Write formatted Excel workbook        (openpyxl)

Usage
-----
  python3 ogl_fastvlm.py assignment.pdf
  python3 ogl_fastvlm.py assignment.pdf --start 11 --model ./weights/fastvlm-0.5b
  python3 ogl_fastvlm.py Book_0001*.pdf  --start 11 --device cuda --quantize 4bit
  python3 ogl_fastvlm.py assignment.pdf  --start 11 --end 47 --filter "T05N" --filter "R10W"

Output
------
  <basename>_catalog.xlsx

See the SETUP section at the very bottom of this file for offline installation.

Requirements
------------
  Python  >= 3.10
  System  poppler-utils  (pdfinfo + pdftoppm)
  PyPI    pdf2image  Pillow  torch  transformers  accelerate  pandas  openpyxl
  Weights apple/FastVLM-0.5B-Instruct  (or any compatible VLM — see SETUP)
"""

import argparse, json, os, re, subprocess, sys, textwrap, time
from pathlib import Path
from typing import Optional

# ── runtime dependencies ───────────────────────────────────────────────────────

try:
    from pdf2image import convert_from_path
except ImportError:
    sys.exit("Missing: pip install pdf2image   (also needs poppler — see SETUP)")

try:
    from PIL import Image
except ImportError:
    sys.exit("Missing: pip install Pillow")

try:
    import torch
except ImportError:
    sys.exit("Missing: pip install torch   — see SETUP for offline wheel download")

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )
except ImportError:
    sys.exit("Missing: pip install transformers accelerate   — see SETUP")

try:
    import pandas as pd
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    EXCEL_OK = True
except ImportError:
    EXCEL_OK = False
    print("WARNING: pandas / openpyxl not installed — Excel output disabled.")


# ── tuneable constants ─────────────────────────────────────────────────────────

# HuggingFace repo ID *or* absolute path to locally saved weights.
# Run once with internet access; subsequent runs are fully offline.
DEFAULT_MODEL = "apple/FastVLM-7B"

# FastVLM uses -200 as the sentinel token id that marks where the image
# features are spliced into the token sequence at inference time.
IMAGE_TOKEN_INDEX = -200

# Number of times to re-prompt when the model returns malformed JSON.
MAX_RETRIES = 2

# PDF render resolution.  150 DPI produces ~1200×1550 px images at letter size —
# plenty for a VLM; OCR needed 300 DPI.  Lower = faster rendering.
DEFAULT_DPI = 300

# We no longer pre-shrink the image — the vision tower's own image_processor
# handles resizing to its trained resolution.  Pre-shrinking was causing a
# double-resize quality loss on dense text documents.
MAX_IMG_SIZE = None



SYSTEM_PROMPT = (
    "You extract data from document images and return only valid JSON."
)

def build_extraction_prompt(page_num: int) -> str:
    return (
        "Extract every row from the lease table in this image.\n"
        "Return a JSON array. Each element:\n"
        '{"lease_no":"","lessor":"","lessee":"","date":"","book":"","page":"","description":""}\n'
        "If no lease table is visible, return []\n"
        "JSON only. No explanation."
    )

RETRY_PROMPT = (
    "Look at the image again carefully.\n"
    "Find the lease table and return every row as a JSON array.\n"
    "Each row must have keys: lease_no, lessor, lessee, date, book, page, description.\n"
    "No table visible? Return []\n"
    "Output JSON only."
)


# ── model loading ──────────────────────────────────────────────────────────────

def load_model(model_path: str, device: str, quantize: Optional[str],
               quiet: bool) -> tuple:
    """
    Load FastVLM from a local directory or the HuggingFace hub.
    FastVLM uses AutoTokenizer + AutoModelForCausalLM with trust_remote_code;
    it is NOT compatible with the generic AutoProcessor / AutoModelForVision2Seq
    interface because it manages image tokens internally.
    """
    if not quiet:
        print(f"\nLoading model: {model_path}")
        if quantize:
            print(f"  quantization : {quantize}")

    load_kwargs: dict = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    # Use device_map='auto' so HuggingFace distributes layers across all GPUs.
    # FastVLM's image-token injection requires tensors on the embedding layer's
    # device — we resolve that in run_vlm, not here.
    if device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = device

    if quantize == "4bit":
        try:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        except Exception as exc:
            print(f"WARNING: 4-bit quantization unavailable ({exc}); "
                  "falling back to float16.")
    elif quantize == "8bit":
        print(
            "WARNING: 8-bit quantization is incompatible with FastVLM's custom image\n"
            "  token injection — the model will produce empty output.  Use 4-bit instead:\n"
            "    python3 ogl_fastvlm.py --quantize 4bit\n"
        )
        # Fall through to float16 — do not set quantization_config

    if "quantization_config" not in load_kwargs:
        load_kwargs["dtype"] = (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )

    if "0.5B" in model_path or "0.5b" in model_path:
        print(
            "\nWARNING: FastVLM-0.5B is too small for reliable structured extraction.\n"
            "  It hallucinates data and loops.  Use FastVLM-7B for best results.\n"
            "  Run:  huggingface-cli download apple/FastVLM-7B "
            f"--local-dir {model_path.replace('0.5B','7B')}\n"
        )
    elif "1.5B" in model_path or "1.5b" in model_path:
        print(
            "\nNOTE: FastVLM-1.5B is decent but FastVLM-7B is significantly more\n"
            "  accurate for dense document tables.  With 28 GB VRAM you can run 7B\n"
            "  in full float16 with no quantization.\n"
        )

    if not quiet and ("7B" in model_path or "7b" in model_path):
        mode = f"{quantize} quantized" if quantize and quantize != "8bit" else "float16"
        placement = "single GPU" if device != "auto" else "multi-GPU via device_map='auto'"
        print(f"  {mode}, {placement}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

    if device not in ("auto",) and "device_map" not in load_kwargs:
        model = model.to(device)

    model.eval()

    if not quiet:
        try:
            actual_device = next(model.parameters()).device
            param_count   = sum(p.numel() for p in model.parameters()) / 1e9
            print(f"  device       : {actual_device}")
            print(f"  parameters   : {param_count:.2f} B")
        except Exception:
            pass

        # Show VRAM usage across every visible GPU
        if torch.cuda.is_available():
            print("  VRAM usage:")
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                reserved  = torch.cuda.memory_reserved(i)  / 1024**3
                total     = torch.cuda.get_device_properties(i).total_memory / 1024**3
                name      = torch.cuda.get_device_properties(i).name
                print(f"    GPU {i} ({name}): {allocated:.1f} GB allocated, "
                      f"{reserved:.1f} GB reserved / {total:.1f} GB total")

    return model, tokenizer


# ── image preparation ──────────────────────────────────────────────────────────

def prepare_image(pil_img: Image.Image) -> Image.Image:
    """Convert to RGB. The vision tower's image_processor handles all resizing."""
    return pil_img.convert("RGB")


# ── VLM inference ──────────────────────────────────────────────────────────────
# FastVLM does NOT use AutoProcessor.  Image features are injected by splicing
# IMAGE_TOKEN_INDEX (-200) into the token sequence, and pixel_values are passed
# separately as `images=` to model.generate().  The vision tower has its own
# image_processor that handles all resizing internally.

def _get_pixel_values(model, image: Image.Image):
    """Run the model's own vision-tower image processor on a PIL image."""
    proc = model.get_vision_tower().image_processor
    return proc(images=image, return_tensors="pt")["pixel_values"]


def _build_token_ids(tokenizer, user_text: str):
    """
    Render the chat template with a system prompt, then splice in
    IMAGE_TOKEN_INDEX at the <image> placeholder position.
    Returns input_ids tensor (1, seq_len) on CPU.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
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


def _eos_token_ids(tokenizer) -> list[int]:
    """
    Collect all end-of-turn / end-of-sequence token IDs so model.generate
    stops cleanly instead of continuing past the response boundary.
    Covers both standard EOS and Qwen2-style <|im_end|> / <|im_sep|>.
    """
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    for name in ("<|im_end|>", "<|im_sep|>", "<|endoftext|>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(name)
        if tid is not None and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return list(ids)


def _manual_image_inject(model, input_ids, px, attn_mask,
                          debug: bool = False) -> tuple:
    """
    Manually splice visual features into the token embedding sequence,
    replacing the IMAGE_TOKEN_INDEX (-200) placeholder.

    This bypasses model.generate(images=px), which requires a custom LLaVA
    generate override that may not be compatible with the installed version
    of transformers.  Using inputs_embeds directly is always reliable.

    Returns (inputs_embeds, expanded_attn_mask) or (None, None) on failure.
    """
    try:
        dev = input_ids.device

        # Replace -200 with 0 before the embedding lookup — -200 is out-of-bounds
        # for the vocabulary and triggers a CUDA assertion in indexSelectLargeIndex.
        safe_ids = input_ids.clone()
        safe_ids[safe_ids == IMAGE_TOKEN_INDEX] = 0
        text_embeds = model.model.embed_tokens(safe_ids)   # (1, L, D)

        # 2. Encode the image: vision tower → mm projector
        try:
            img_features = model.encode_images(px)           # (1, N, D)
        except Exception:
            vt  = model.get_vision_tower()
            raw = vt(px.to(next(vt.parameters()).device))
            proj = (getattr(model.model, "mm_projector", None) or
                    getattr(model, "mm_projector", None))
            img_features = proj(raw)

        img_features = img_features.to(dev, dtype=text_embeds.dtype)

        if debug:
            print(f"  [DEBUG] img_features: {tuple(img_features.shape)}, "
                  f"device: {img_features.device}")

        # 3. Find the image token position
        positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False)
        if positions.numel() == 0:
            return None, None
        pos   = positions[0].item()
        n_img = img_features.shape[1]

        # 4. Splice: [text_before | img_features | text_after]
        new_embeds = torch.cat([
            text_embeds[:, :pos, :],
            img_features,
            text_embeds[:, pos + 1:, :],
        ], dim=1)

        # 5. Expand attention mask for the extra visual tokens (n_img - 1 extra)
        extra = n_img - 1
        if extra > 0:
            new_attn = torch.cat([
                attn_mask[:, : pos + 1],
                torch.ones(1, extra, dtype=attn_mask.dtype, device=dev),
                attn_mask[:, pos + 1:],
            ], dim=1)
        else:
            new_attn = attn_mask

        return new_embeds, new_attn

    except Exception as exc:
        if debug:
            print(f"  [DEBUG] manual injection failed: {exc}")
        return None, None


def run_vlm(model, tokenizer, image: Image.Image,
            user_text: str, max_new_tokens: int = 2048,
            debug: bool = False) -> str:
    """Run one FastVLM inference pass and return only the generated text."""
    try:
        dev = model.model.embed_tokens.weight.device
    except AttributeError:
        dev = next(model.parameters()).device

    input_ids = _build_token_ids(tokenizer, user_text).to(dev)
    attn_mask = torch.ones_like(input_ids, device=dev)
    px        = _get_pixel_values(model, image).to(dev, dtype=model.dtype)

    if debug:
        has_img_tok = (input_ids == IMAGE_TOKEN_INDEX).any().item()
        print(f"  [DEBUG] input_ids shape : {tuple(input_ids.shape)}")
        print(f"  [DEBUG] image token (-200) present: {has_img_tok}")
        print(f"  [DEBUG] px shape : {tuple(px.shape)}, "
              f"device: {px.device}, dtype: {px.dtype}")

    # Inject image features into the embedding sequence manually.
    # model.generate(images=px) depends on a custom LLaVA override that is
    # not compatible with newer transformers — this path is always reliable.
    inputs_embeds, new_attn = _manual_image_inject(
        model, input_ids, px, attn_mask, debug
    )

    with torch.no_grad():
        try:
            # Primary: model.generate(images=px) — the custom llava_qwen.py generate
            # override handles image injection via prepare_inputs_labels_for_multimodal.
            # Confirmed working by traceback: reaches vision_tower correctly.
            if debug:
                print("  [DEBUG] trying model.generate(images=px)")
            out = model.generate(
                inputs=input_ids,
                attention_mask=attn_mask,
                images=px,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.2,
            )
            response_ids = out[0][input_ids.shape[1]:]
        except Exception as exc:
            # Fallback: manual feature injection via inputs_embeds
            if debug:
                print(f"  [DEBUG] images= failed ({exc}), trying manual injection")
            if inputs_embeds is not None:
                out = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=new_attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                response_ids = out[0]
            else:
                return ""  # both paths failed

    if torch.cuda.is_available():
        parts = [f"GPU{i}: {torch.cuda.memory_allocated(i)/1024**3:.1f}GB"
                 for i in range(torch.cuda.device_count())]
        print(f"  [VRAM: {', '.join(parts)}]", flush=True)

    return tokenizer.decode(response_ids, skip_special_tokens=True).strip()


# ── JSON parsing ───────────────────────────────────────────────────────────────

def _strip_markdown_fences(text: str) -> str:
    """Remove ```json … ``` or ``` … ``` wrappers the model may add."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$",          "", text.strip())
    return text.strip()


def _find_json_array(text: str) -> Optional[list]:
    """
    Walk the string character-by-character to find the outermost [ ... ]
    that contains balanced braces.  More robust than rfind(']') when the
    model appends extra commentary after the array.
    """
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
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    break   # malformed — fall through to object scrape
    return None


def _scrape_objects(text: str) -> Optional[list]:
    """
    Last-resort: find every {...} block, handling nested braces.
    Deduplicates by content so a looping response yields one row, not zero.
    """
    rows = []
    seen = set()
    depth = 0
    start = None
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
    return rows if rows else None


def _parse_json_array(text: str) -> Optional[list]:
    """
    Four-stage lenient parser — tries each strategy in order:
      1. Direct json.loads after stripping markdown fences.
      2. Balanced-bracket walk to find the outermost [ … ] array.
      3. Bare dict without array wrapper  { … }.
      4. Scrape every { … } object found anywhere in the text.
    Returns a list on success, None on complete failure.
    """
    text = _strip_markdown_fences(text)

    # Stage 1 — clean JSON
    try:
        result = json.loads(text)
        return [result] if isinstance(result, dict) else result
    except json.JSONDecodeError:
        pass

    # Stage 2 — balanced bracket search
    result = _find_json_array(text)
    if result is not None:
        return result

    # Stage 3 — single object without array wrapper
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            return [json.loads(stripped)]
        except json.JSONDecodeError:
            pass

    # Stage 4 — scrape every {...} block in the response
    return _scrape_objects(text)


_REQUIRED = ("lease_no", "lessor", "lessee", "date", "book", "page", "description")


def _normalise(raw: dict) -> dict:
    """Guarantee all required keys exist; coerce values to stripped strings."""
    row = {k: str(raw.get(k, "")).strip() for k in _REQUIRED}
    extras = {k: v for k, v in raw.items() if k not in _REQUIRED}
    if extras:
        row["_extra"] = json.dumps(extras, ensure_ascii=False)
    return row


def parse_response(text: str) -> tuple[list[dict], bool]:
    """
    Parse raw VLM output into normalised row dicts.
    Returns (rows, ok) — ok=False means JSON could not be recovered.
    """
    raw_list = _parse_json_array(text)
    if raw_list is None:
        return [], False
    if not isinstance(raw_list, list):
        return [], False   # guard against bare int/float/string JSON values
    rows = [_normalise(r) for r in raw_list if isinstance(r, dict)]
    return rows, True


# ── page processing ───────────────────────────────────────────────────────────

def process_page(model, tokenizer, pdf_path: str, page_num: int,
                 dpi: int, quiet: bool, debug: bool = False) -> list[dict]:
    if not quiet:
        print(f"  page {page_num:>4} … ", end="", flush=True)
    t0 = time.time()

    # Render
    pages = convert_from_path(pdf_path, dpi=dpi,
                               first_page=page_num, last_page=page_num)
    if not pages:
        if not quiet: print("(render failed)")
        return []
    image = prepare_image(pages[0])

    # First inference
    prompt   = build_extraction_prompt(page_num)
    response = run_vlm(model, tokenizer, image, prompt, debug=debug)

    if debug:
        print(f"\n--- RAW RESPONSE (page {page_num}) ---\n{response}\n---")

    rows, ok = parse_response(response)

    # Retry on malformed JSON
    for attempt in range(1, MAX_RETRIES + 1):
        if ok:
            break
        if not quiet:
            print(f"(retry {attempt}) ", end="", flush=True)
        response = run_vlm(model, tokenizer, image, RETRY_PROMPT,
                           max_new_tokens=1024, debug=debug)
        if debug:
            print(f"\n--- RETRY {attempt} RESPONSE (page {page_num}) ---\n{response}\n---")
        rows, ok = parse_response(response)

    elapsed = time.time() - t0
    if not quiet:
        label = f"{len(rows)} row{'s' if len(rows) != 1 else ''}" if ok else "parse FAILED"
        print(f"{label}  [{elapsed:.1f}s]")

    if not ok:
        print(f"\n  !! Page {page_num} parse failed. Raw response was:\n{response}\n",
              file=sys.stderr)

    for r in rows:
        r["_pdf_page"]    = page_num
        r["_source_file"] = os.path.basename(pdf_path)

    return rows


def _page_count(pdf_path: str) -> int:
    try:
        out = subprocess.run(["pdfinfo", pdf_path],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            m = re.match(r"Pages:\s+(\d+)", line)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return 9999


def process_pdf(model, tokenizer, pdf_path: str,
                start: int, end: Optional[int], dpi: int,
                filters: list[str], quiet: bool, debug: bool = False) -> list[dict]:
    if not quiet:
        print(f"\n{pdf_path}")
    total = _page_count(pdf_path)
    last  = end if end else total
    if not quiet:
        print(f"  {total} pages total — processing {start}–{last}")

    all_rows: list[dict] = []
    for pn in range(start, last + 1):
        rows = process_page(model, tokenizer, pdf_path, pn, dpi, quiet, debug)
        if filters:
            rows = [r for r in rows
                    if all(f.upper() in
                           " ".join(str(v) for v in r.values()).upper()
                           for f in filters)]
        all_rows.extend(rows)

    if not quiet:
        print(f"  ─── {len(all_rows)} rows extracted from {os.path.basename(pdf_path)}")
    return all_rows


# ── Excel output ──────────────────────────────────────────────────────────────

_PREFERRED_ORDER = [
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

_COL_WIDTHS = {   # hint widths; capped at 80
    "PDF Page": 8, "Source File": 28, "Lease No": 14,
    "Lessor": 35, "Lessee": 35, "Date": 14,
    "Book": 8, "Page": 8, "Description": 70, "Extra Fields": 30,
}


def _ordered_keys(rows: list[dict]) -> list[str]:
    seen: dict[str, bool] = {c: True for c in _PREFERRED_ORDER}
    for r in rows:
        for k in r:
            seen.setdefault(k, True)
    return list(seen.keys())


def write_excel(rows: list[dict], path: str) -> None:
    if not EXCEL_OK:
        print("  (Excel skipped — install pandas + openpyxl)")
        return

    keys    = _ordered_keys(rows)
    labels  = [_LABELS.get(k, k) for k in keys]
    data    = [[str(r.get(k, "")).strip() for k in keys] for r in rows]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "OGL Catalog"

    # ── header row ──
    header_fill   = PatternFill("solid", start_color="1F4E79")
    header_font   = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    header_align  = Alignment(horizontal="center", vertical="center",
                               wrap_text=True)
    thin_border   = Border(
        bottom=Side(style="thin", color="FFFFFF"),
        right=Side(style="thin", color="FFFFFF"),
    )

    ws.append(labels)
    for cell in ws[1]:
        cell.font      = header_font
        cell.fill      = header_fill
        cell.alignment = header_align
        cell.border    = thin_border
    ws.row_dimensions[1].height = 30

    # ── data rows ──
    alt_fill  = PatternFill("solid", start_color="EBF3FB")
    base_fill = PatternFill("solid", start_color="FFFFFF")
    data_font = Font(name="Arial", size=9)
    wrap_cols = {_LABELS.get("description", "Description"),
                 _LABELS.get("lessor",      "Lessor"),
                 _LABELS.get("lessee",      "Lessee")}

    for row_idx, row_data in enumerate(data, start=2):
        ws.append(row_data)
        fill = alt_fill if row_idx % 2 == 0 else base_fill
        for ci, cell in enumerate(ws[row_idx], start=1):
            cell.font  = data_font
            cell.fill  = fill
            label = labels[ci - 1]
            if label in wrap_cols:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            else:
                cell.alignment = Alignment(vertical="top")

    # ── column widths ──
    for ci, label in enumerate(labels, start=1):
        hint  = _COL_WIDTHS.get(label, 18)
        # measure actual content too
        actual = max(
            (len(str(ws.cell(row=r, column=ci).value or ""))
             for r in range(1, len(data) + 2)),
            default=hint,
        )
        ws.column_dimensions[
            openpyxl.utils.get_column_letter(ci)
        ].width = min(max(hint, actual + 2), 80)

    # ── freeze header, auto-filter ──
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    wb.save(path)
    print(f"  XLSX ─── {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract OGL lease tables from county clerk PDFs using FastVLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
              # No arguments — uses the PDF_FILES list in the RUN CONFIG block
              python3 ogl_fastvlm.py

              # Override the PDF on the command line
              python3 ogl_fastvlm.py assignment.pdf

              # GPU inference with 4-bit quantization (~4 GB VRAM for 0.5B model)
              python3 ogl_fastvlm.py --device cuda --quantize 4bit

              # Multiple PDFs, filter rows by township/range
              python3 ogl_fastvlm.py Book_0001*.pdf --start 11 --filter "T05N" --filter "R10W"

              # Specific page range
              python3 ogl_fastvlm.py --start 11 --end 47
        """),
    )
    ap.add_argument("pdfs",    nargs="*",
                    help="PDF file(s) to process — omit to use PDF_FILES in the script")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    metavar="PATH_OR_REPO",
                    help=f"Local weights directory or HF repo ID (default: {DEFAULT_MODEL})")
    ap.add_argument("--start", type=int, default=11,
                    help="First PDF page number to process (default: 11)")
    ap.add_argument("--end",   type=int, default=None,
                    help="Last PDF page number to process (default: last page)")
    ap.add_argument("--dpi",   type=int, default=DEFAULT_DPI,
                    help=f"PDF render resolution in DPI (default: {DEFAULT_DPI})")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "mps"],
                    help="Inference device (default: auto)")
    ap.add_argument("--quantize", default=None,
                    choices=["4bit", "8bit", None],
                    help="Quantize weights to reduce VRAM: 4bit ≈4 GB, 8bit ≈8 GB")
    ap.add_argument("--filter", dest="filters", action="append", default=[],
                    metavar="TEXT",
                    help="Keep only rows whose combined text contains TEXT "
                         "(repeat for AND logic, e.g. --filter T05N --filter R10W)")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="Suppress per-page progress output")
    ap.add_argument("--debug", action="store_true",
                    help="Print the raw VLM response for every page — useful when parse is failing")
    args = ap.parse_args()

    # Use config-block PDF_FILES when no paths given on the command line
    if args.pdfs:
        pdfs = [str(p) for p in args.pdfs]
    else:
        raw = input("PDF file to extract (or comma-separated list): ").strip()
        pdfs = [p.strip() for p in raw.split(",") if p.strip()]
        if not pdfs:
            sys.exit("No file entered — exiting.")

    # Load the model once; share it across all PDFs and pages.
    model, tokenizer = load_model(args.model, args.device, args.quantize, args.quiet)

    all_rows: list[dict] = []
    for pdf in pdfs:
        if not os.path.isfile(pdf):
            print(f"WARNING: '{pdf}' not found — skipping.", file=sys.stderr)
            continue
        all_rows.extend(
            process_pdf(model, tokenizer, pdf,
                        args.start, args.end, args.dpi,
                        args.filters, args.quiet, args.debug)
        )

    if not all_rows:
        print("No rows extracted.  Check --start / --end and --filter values.")
        sys.exit(0)

    base = Path(pdfs[0]).stem if len(pdfs) == 1 else "combined_catalog"
    out  = f"{base}_catalog.xlsx"
    write_excel(all_rows, out)
    print(f"\nDone — {len(all_rows)} total rows → {out}")


if __name__ == "__main__":
    main()


# =============================================================================
# SETUP — OFFLINE INSTALLATION GUIDE
# =============================================================================
#
# There are two phases:
#   PHASE 1 (internet machine)  — download everything once
#   PHASE 2 (offline machine)   — install from the downloaded files
#
# If your target machine already has internet, just run Phase 2 directly
# using pip's normal behaviour (no --no-index / --find-links needed).
#
# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — DOWNLOAD  (run on any machine with internet access)
# ─────────────────────────────────────────────────────────────────────────────
#
# 1a. SYSTEM PACKAGES
#     (Ubuntu / Debian — do once on target if apt is available offline)
#
#     sudo apt-get update
#     sudo apt-get install -y python3 python3-pip python3-venv \
#                             poppler-utils          # pdfinfo + pdftoppm
#
#     For CUDA GPU support also install the matching CUDA toolkit:
#     sudo apt-get install -y nvidia-cuda-toolkit
#
# 1b. CREATE A STAGING DIRECTORY
#
#     mkdir -p ~/fastvlm_offline/{wheels,model}
#     cd ~/fastvlm_offline
#
# 1c. DOWNLOAD PYTHON WHEELS  (all dependencies, pinned)
#
#     pip download \
#         pdf2image \
#         Pillow \
#         torch torchvision --index-url https://download.pytorch.org/whl/cpu \
#         transformers \
#         accelerate \
#         sentencepiece \
#         protobuf \
#         pandas \
#         openpyxl \
#         bitsandbytes \
#         -d ~/fastvlm_offline/wheels
#
#     Notes:
#     • For CUDA replace the torch index URL with the correct CUDA version, e.g.:
#         --index-url https://download.pytorch.org/whl/cu121
#     • 4-bit / 8-bit quantization requires bitsandbytes (Linux / Windows only).
#       On macOS use MPS device instead; bitsandbytes is not needed.
#     • If the target machine has a different OS / CPU arch, run pip download
#       on an identical machine (same OS, same Python version).
#
# 1d. DOWNLOAD FASTVLM MODEL WEIGHTS
#
#     Method A — huggingface_hub CLI (recommended):
#
#       pip install huggingface_hub
#       huggingface-cli download apple/FastVLM-0.5B-Instruct \
#           --local-dir ~/fastvlm_offline/model/fastvlm-0.5b \
#           --local-dir-use-symlinks False
#
#     Method B — Python:
#
#       python3 - <<'EOF'
#       from huggingface_hub import snapshot_download
#       snapshot_download(
#           repo_id="apple/FastVLM-0.5B-Instruct",
#           local_dir="fastvlm_offline/model/fastvlm-0.5b",
#           local_dir_use_symlinks=False,
#       )
#       EOF
#
#     Available FastVLM sizes (check https://huggingface.co/apple for current names):
#       apple/FastVLM-0.5B-Instruct   ~1.0 GB   best for CPU / low VRAM
#       apple/FastVLM-1.5B-Instruct   ~3.0 GB   good quality / speed balance
#       apple/FastVLM-7B-Instruct     ~14 GB    highest accuracy, needs GPU
#
#     Any other compatible VLM (LLaVA-1.5, Qwen-VL, InternVL) will also work —
#     just point --model at the local weights directory.
#
# 1e. TRANSFER TO OFFLINE MACHINE
#
#     Copy the entire ~/fastvlm_offline/ directory to the offline machine via
#     USB drive, SCP, or any other method.
#
# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — INSTALL  (run on the offline / air-gapped machine)
# ─────────────────────────────────────────────────────────────────────────────
#
# 2a. CREATE AND ACTIVATE A VIRTUAL ENVIRONMENT
#
#     python3 -m venv ~/ogl_env
#     source ~/ogl_env/bin/activate      # Windows: ogl_env\Scripts\activate
#
# 2b. INSTALL PYTHON PACKAGES FROM LOCAL WHEELS
#
#     pip install \
#         --no-index \
#         --find-links ~/fastvlm_offline/wheels \
#         pdf2image Pillow torch torchvision transformers accelerate \
#         sentencepiece protobuf pandas openpyxl bitsandbytes
#
# 2c. VERIFY INSTALL
#
#     python3 -c "import torch, transformers, pdf2image, PIL, pandas; print('OK')"
#     python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
#
# ─────────────────────────────────────────────────────────────────────────────
# RUNNING OFFLINE
# ─────────────────────────────────────────────────────────────────────────────
#
# Always pass --model pointing to the locally saved weights directory so the
# script never attempts a network request:
#
#   python3 ogl_fastvlm.py assignment.pdf \
#       --model ~/fastvlm_offline/model/fastvlm-0.5b \
#       --start 11
#
# CPU-only (no GPU, ~2–5 min/page for 0.5B model):
#   python3 ogl_fastvlm.py assignment.pdf \
#       --model ~/fastvlm_offline/model/fastvlm-0.5b \
#       --device cpu --start 11
#
# GPU with 4-bit quantization (~15–30 s/page on a mid-range GPU):
#   python3 ogl_fastvlm.py assignment.pdf \
#       --model ~/fastvlm_offline/model/fastvlm-0.5b \
#       --device cuda --quantize 4bit --start 11
#
# Apple Silicon Mac (MPS — no quantization needed, ~30–60 s/page):
#   python3 ogl_fastvlm.py assignment.pdf \
#       --model ~/fastvlm_offline/model/fastvlm-0.5b \
#       --device mps --start 11
#
# ─────────────────────────────────────────────────────────────────────────────
# HARDWARE REQUIREMENTS  (approximate, for FastVLM-0.5B)
# ─────────────────────────────────────────────────────────────────────────────
#
#   Mode                  RAM / VRAM    Speed (per page)
#   ─────────────────     ──────────    ────────────────
#   CPU (float32)          ~4 GB RAM    2–8 min
#   CPU (float16)          ~2 GB RAM    2–8 min
#   CUDA (float16)         ~2 GB VRAM   15–45 s
#   CUDA 4-bit             ~1 GB VRAM   15–45 s
#   CUDA 8-bit             ~2 GB VRAM   15–45 s
#   MPS (Apple Silicon)    ~2 GB RAM    30–90 s
#
#   For large PDFs (100+ exhibit pages), a mid-range GPU (8 GB VRAM) will
#   typically process the full document in under 30 minutes.
#
# =============================================================================
