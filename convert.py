#!/usr/bin/env python3
"""Convert PDF service manuals into structured markdown files for Claude.

Produces:
  - Markdown per section with hierarchy, OCR/native parts tables, adjustment steps
  - High-resolution PNG schematics named by assembly (e.g., awh-046-schematic-p057.png)
  - Positioned word sidecars (.text.json) combining PDF text & local OCR
  - Cross-referenced _index.md (with semiconductor index) and _manifest.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Optional

import pymupdf
from PIL import Image

import ocr_engine
from schematic_imaging import encode_image_for_vision, preprocess_image

DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "SERVICE_MANUAL_DIR",
        "/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics",
    )
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text.strip("-")[:80]


def _normalize_model_tokens(manual_name: str) -> set[str]:
    """Extract likely equipment model codes from a filename so they aren't mistaken for board IDs."""
    tokens = set()
    for m in re.finditer(r"\b([A-Z]{1,4}[-\s]?\d{1,4}[A-Z0-9]{0,4})\b", manual_name.upper()):
        norm = re.sub(r"\s+", "-", m.group(1))
        tokens.add(norm)
        tokens.add(norm.replace("-", ""))
    return tokens


def extract_assembly_code(title: str, model_tokens: Optional[set[str]] = None) -> Optional[str]:
    """Extract assembly/board code from a section title.

    Handles multiple manufacturer conventions:
      (AWH-046), (AWM-094)     — Pioneer
      (PCB 19-1360), PCB-19-1361 — Proton / generic PCB
      P800, PE01, PH01, PC01   — Marantz
      F-2624, F-1499           — Sansui
      X07-1234, X07-1234-10    — Kenwood
      PWB-1234, PWA-1234       — generic PWB/PWA
      1-600-123                — Sony
    """
    excluded = model_tokens or set()

    def _is_model(code: str) -> bool:
        norm = re.sub(r"\s+", "-", code.upper().strip())
        return norm in excluded or norm.replace("-", "") in excluded

    # 1. Parenthesized board codes: (AWH-046), (PCB 19-1360), (F-2624), (P800)
    for pattern in (
        r"\(([A-Z]{2,4}[\s-]\d{2,5}(?:-\d{1,5})?)\)",
        r"\((F-\d{3,5}[A-Z]?)\)",
        r"\((X\d{2}-\d{4}(?:-\d{2})?)\)",
        r"\((P[A-Z0-9]\d{2,3})\)",
        r"\((1-\d{3}-\d{3}(?:-\d{2})?)\)",
    ):
        m = re.search(pattern, title)
        if m:
            cand = m.group(1).strip().upper()
            if not _is_model(cand):
                return cand

    # 2. Unparenthesized explicit board prefixes anywhere in the title
    for pattern in (
        r"\b((?:PCB|PWB|PWA)[\s-]\d{2,5}(?:-\d{1,5})?)\b",
        r"\b(AW[A-Z]-\d{3}[A-Z]?)\b",
        r"\b(F-\d{4}[A-Z]?)\b",
        r"\b(X\d{2}-\d{4}(?:-\d{2})?)\b",
        r"\b(P[EHC0-9]\d{2})\b",
    ):
        m = re.search(pattern, title, re.IGNORECASE)
        if m:
            cand = m.group(1).strip().upper()
            if not _is_model(cand):
                return cand

    return None


def find_watermarks(doc: pymupdf.Document) -> set:
    line_counts = Counter()
    for page_num in range(doc.page_count):
        text = doc[page_num].get_text("text")
        seen = set()
        for line in text.split("\n"):
            stripped = line.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                line_counts[stripped] += 1
    threshold = max(doc.page_count * 0.3, 3)
    return {line for line, count in line_counts.items() if count >= threshold}


def strip_watermarks(text: str, watermarks: set) -> str:
    lines = text.split("\n")
    return "\n".join(l for l in lines if l.strip() not in watermarks)


def get_page_text(doc: pymupdf.Document, page_num: int, watermarks: set) -> str:
    return strip_watermarks(doc[page_num].get_text("text"), watermarks)


def _visible_span_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    return [pymupdf.Rect(span["bbox"]) for span in page.get_texttrace() if span["type"] != 3]


def _page_has_visible_text(page: pymupdf.Page, watermarks: set, min_chars: int = 50) -> bool:
    """True only when the page contains visible (non-hidden-OCR) text beyond watermarks.

    Scanned PDFs with an invisible Acrobat OCR layer (render_mode=3) have 0
    visible spans and must be treated as image/scanned pages so font-size
    heuristics never run on erratic OCR bounding boxes.
    """
    visible_rects = _visible_span_rects(page)
    if not visible_rects:
        return False
    # Sum visible characters (excluding watermark lines)
    text = strip_watermarks(page.get_text("text"), watermarks).strip()
    if len(text) < min_chars:
        return False
    # Ensure visible spans account for meaningful content (not just a watermark or page number)
    visible_chars = 0
    for word in page.get_text("words"):
        wtext = word[4].strip()
        if not wtext or wtext in watermarks:
            continue
        rect = pymupdf.Rect(word[:4])
        center = (rect.tl + rect.br) / 2
        if any(center in span for span in visible_rects):
            visible_chars += len(wtext)
            if visible_chars >= min_chars:
                return True
    return False


def classify_pages(doc: pymupdf.Document, watermarks: set) -> list:
    classes = []
    for page_num in range(doc.page_count):
        page = doc[page_num]
        is_text = _page_has_visible_text(page, watermarks, min_chars=50)
        classes.append("text" if is_text else "image")
    return classes


def clean_text(text: str) -> str:
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return "\n".join(line.rstrip() for line in text.split("\n"))


# ---------------------------------------------------------------------------
# Section detection (tried in order)
# ---------------------------------------------------------------------------

def sections_from_toc_links(doc: pymupdf.Document, watermarks: set) -> list:
    """Build sections from internal links on TOC pages."""
    toc_links = []
    for page_num in range(min(doc.page_count, 10)):
        page = doc[page_num]
        links = page.get_links()
        internal = [l for l in links if l.get("kind") == 1]
        if len(internal) >= 5:
            for link in internal:
                rect = pymupdf.Rect(link["from"])
                text = page.get_text("text", clip=rect).strip()
                dest = link.get("page", -1)
                if text and dest >= 0:
                    text = text.split("\n")[0].strip()
                    toc_links.append((text, dest))

    if not toc_links:
        return []

    seen_pages = set()
    unique = []
    for text, dest in toc_links:
        if dest not in seen_pages:
            seen_pages.add(dest)
            unique.append((text, dest))
    unique.sort(key=lambda x: x[1])

    sections = []
    for i, (title, start_page) in enumerate(unique):
        end_page = unique[i + 1][1] - 1 if i + 1 < len(unique) else doc.page_count - 1
        end_page = max(start_page, end_page)
        pages = set(range(start_page, end_page + 1))
        text_parts = [(p, get_page_text(doc, p, watermarks)) for p in range(start_page, end_page + 1)]
        sections.append({
            "title": title,
            "start_page": start_page,
            "pages": pages,
            "text_parts": text_parts,
        })
    return sections


def sections_from_outline(doc: pymupdf.Document, watermarks: set) -> list:
    toc = doc.get_toc()
    if not toc or len(toc) <= 1:
        return []
    entries = [(t.strip(), max(p - 1, 0)) for lv, t, p in toc if lv <= 2]
    if len(entries) <= 1:
        return []
    sections = []
    for i, (title, sp) in enumerate(entries):
        ep = entries[i + 1][1] - 1 if i + 1 < len(entries) else doc.page_count - 1
        ep = max(sp, ep)
        pages = set(range(sp, ep + 1))
        text_parts = [(p, get_page_text(doc, p, watermarks)) for p in range(sp, ep + 1)]
        sections.append({"title": title, "start_page": sp, "pages": pages, "text_parts": text_parts})
    return sections


def sections_from_fonts(doc: pymupdf.Document, watermarks: set, page_classes: Optional[list] = None) -> list:
    """Detect sections from visible vector font sizes (ignores invisible OCR layers)."""
    font_sizes = defaultdict(int)
    visible_pages = set()
    for pn in range(doc.page_count):
        if page_classes is not None and page_classes[pn] != "text":
            continue
        if not _visible_span_rects(doc[pn]):
            continue
        visible_pages.add(pn)
        for block in doc[pn].get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    t = span["text"].strip()
                    if t and t not in watermarks:
                        font_sizes[round(span["size"], 1)] += len(t)
    if not font_sizes or len(visible_pages) < max(2, int(doc.page_count * 0.2)):
        return []
    body_size = max(font_sizes, key=font_sizes.get)
    header_threshold = body_size * 1.4
    sections = []
    current = None
    for pn in range(doc.page_count):
        pt = get_page_text(doc, pn, watermarks)
        page_heading = None
        if pn in visible_pages:
            # Pick at most the primary (largest) valid heading per page to prevent 0-page sections
            best_size = 0.0
            for block in doc[pn].get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    lt = ""
                    ms = 0.0
                    for span in line["spans"]:
                        lt += span["text"]
                        ms = max(ms, span["size"])
                    lt = lt.strip()
                    if not lt or lt in watermarks:
                        continue
                    # Reject numbered disassembly steps and tiny OCR/symbol fragments
                    if re.match(r"^\d+\s*[.)]\s+", lt):
                        continue
                    if ms >= header_threshold and 3 < len(lt) < 100 and ms > best_size:
                        best_size = ms
                        page_heading = lt
        if page_heading:
            if current and current["pages"]:
                sections.append(current)
            current = {"title": page_heading, "start_page": pn, "pages": {pn}, "text_parts": [(pn, pt)]}
        elif current is not None:
            current["pages"].add(pn)
            current["text_parts"].append((pn, pt))
        elif pt.strip():
            current = {"title": "Introduction", "start_page": pn, "pages": {pn}, "text_parts": [(pn, pt)]}
    if current and current["pages"]:
        sections.append(current)
    if len(sections) > 1:
        merged = [sections[0]]
        for s in sections[1:]:
            if s["title"] == merged[-1]["title"]:
                merged[-1]["pages"].update(s["pages"])
                merged[-1]["text_parts"].extend(s["text_parts"])
            else:
                merged.append(s)
        sections = merged
    return sections if len(sections) > 1 else []


# Heading keywords typical of electronics service manual pages (used by offline OCR section detector)
_OCR_SECTION_PATTERNS = [
    ("parts-list", re.compile(
        r"\b(?:replacement\s+)?parts?\s+list\b|\bmiscellaneous\s+parts\b|\belectrical\s+parts\b|\bmechanical\s+parts\b|"
        r"^(?:resistors|capacitors|diodes|transistors|semiconductors)$",
        re.IGNORECASE,
    )),
    ("exploded-view", re.compile(
        r"\bexploded\s+views?\b|\bdisassembly\b|\bassembling\s+procedure\b|\bpacking\b|\bcabinet\s+parts\b",
        re.IGNORECASE,
    )),
    ("adjustment", re.compile(
        r"\badjustments?\b|\balignment\b|\bcalibration\b|\bbias\s+adjust|\bidle\s+current|\bmeasurement\s+and\s+adjust",
        re.IGNORECASE,
    )),
    ("specs", re.compile(
        r"\bspecifications?\b|\bfeatures\b|\btechnical\s+specifications?\b",
        re.IGNORECASE,
    )),
    ("schematic", re.compile(
        r"\bschematic\s+diagrams?\b|\bcircuit\s+diagrams?\b|\bblock\s+diagrams?\b|\bcircuit\s+boards?\b|\bwiring\s+(?:connection\s+)?diagram\b|"
        r"\bconnection\s+diagram\b|\bcircuit\s+descriptions?\b|\binternal\s+circuitry\b|"
        r"\bpower\s+amplifier\b|\bpower\s+supply\b|\btone\s+control\b|\bpre[\s-]?amp|\bphono\b|\btuner\b|"
        r"\bpcb\s+\d+|\bpwb\b|\bprinted\s+circuit\b|\bparts?\s+location\b",
        re.IGNORECASE,
    )),
]

_TABLE_COLUMN_HEADER_RE = re.compile(
    r"^(?:part\s*no\.?|symbol|ref\.?\s*no\.?|description|value|q'?ty|quantity|remarks?|item|no\.?|notes?|location)(\s+(?:part\s*no\.?|symbol|ref\.?\s*no\.?|description|value|q'?ty|remarks?))*$",
    re.IGNORECASE,
)


def _clean_ocr_heading(text: str) -> str:
    """Clean OCR bullet/punctuation noise and long parenthetical disclaimers from headings."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    # Strip leading bullet / OCR marker symbols ("• ", "* ", "■ ", "I TROUBLE SHOOTING")
    cleaned = re.sub(r"^[•·▪■□●○►▸‣*_\-–—|]+[\s.]*", "", cleaned).strip()
    cleaned = re.sub(r"^[Il]\s+(?=[A-Z]{3,})", "", cleaned).strip()
    # Drop long parenthetical disclaimers (>28 chars inside parens) while keeping short board codes
    cleaned = re.sub(r"\s*\([^)]{28,}\)?\s*$", "", cleaned).strip()
    # Drop unbalanced trailing "(" or ":"
    if cleaned.count("(") > cleaned.count(")"):
        cleaned = cleaned.rsplit("(", 1)[0].strip()
    return cleaned.strip(" ._|-—:")


def _render_header_strip(doc: pymupdf.Document, page_num: int) -> Image.Image:
    """Render top header band of a page at crisp resolution for fast offline section detection."""
    page = doc[page_num]
    rect = page.rect
    clip = pymupdf.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + rect.height * 0.22)
    longest = max(clip.width, clip.height)
    zoom = min(160.0 / 72.0, 1800.0 / max(longest, 1.0))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def _extract_heading_from_lines(lines: list[dict], model_tokens: set[str]) -> tuple[str, Optional[str], Optional[str]]:
    """Inspect top-of-page OCR lines and return (heading_title, section_type, assembly_code)."""
    if not lines:
        return "", None, None
    candidates = []
    for ln in sorted(lines, key=lambda x: (x["bbox"][1], x["bbox"][0])):
        if ln.get("confidence", 1.0) < 0.4:
            continue
        text = _clean_ocr_heading(ln["text"])
        if len(text) < 4 or len(text) > 95:
            continue
        if _TABLE_COLUMN_HEADER_RE.match(text):
            continue
        if re.search(r"manualslib|hifiengine|elektrotanya|http|www\.|^\d+$", text, re.IGNORECASE):
            continue
        if re.match(r"^\d+\s*[.)]\s+[a-z]", text):
            continue
        candidates.append((text, ln["bbox"]))

    # First look for a line matching known service-manual section heading keywords
    for text, _ in candidates:
        for stype, pat in _OCR_SECTION_PATTERNS:
            if pat.search(text):
                asm = extract_assembly_code(text, model_tokens)
                return text, stype, asm

    # Next look for an explicit board/assembly code line
    for text, _ in candidates:
        asm = extract_assembly_code(text, model_tokens)
        if asm:
            return text, classify_section(text), asm

    # Look for prominent uppercase/title-case heading near top of page
    for text, bbox in candidates[:4]:
        letters = [ch for ch in text if ch.isalpha()]
        if len(letters) >= 6 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.75:
            # Skip short model-only banners on continuation pages
            if text.upper().replace(" ", "-") in model_tokens or text.upper().replace(" ", "") in model_tokens:
                continue
            if re.search(r"\b(contents|service\s+manual|safety|caution|warning|notes?)\b", text, re.IGNORECASE):
                return text, "general", None
            if len(text.split()) <= 8 and not re.search(r"\d{3,}.*\d{3,}", text):
                return text, classify_section(text), extract_assembly_code(text, model_tokens)

    return "", None, None


def sections_from_ocr(
    doc: pymupdf.Document,
    watermarks: set,
    model_tokens: Optional[set[str]] = None,
    backend: Optional[str] = None,
    workers: int = 4,
) -> list:
    """Detect sections on scanned PDFs offline using fast top-header OCR."""
    chosen = ocr_engine.active_ocr_backend(backend)
    if not chosen or doc.page_count < 2:
        return []

    m_tokens = model_tokens or set()

    # Render header strips on the main thread (PyMuPDF doc is not thread-safe), then OCR in parallel
    strips = [_render_header_strip(doc, p) for p in range(doc.page_count)]

    def _ocr_strip(img: Image.Image) -> list[dict]:
        return ocr_engine.recognize_text(img, technical=False, word_level=False, backend=chosen)

    if workers > 1 and len(strips) > 2:
        with ThreadPoolExecutor(max_workers=min(workers, len(strips))) as pool:
            strip_lines = list(pool.map(_ocr_strip, strips))
    else:
        strip_lines = [_ocr_strip(s) for s in strips]

    headings = [_extract_heading_from_lines(lines, m_tokens) for lines in strip_lines]
    found_count = sum(1 for title, _, _ in headings if title)
    if found_count < 2:
        return []

    sections = []
    current = None
    for pn, (title, stype, asm) in enumerate(headings):
        pt = get_page_text(doc, pn, watermarks)
        norm_title = re.sub(r"\s+", " ", title).strip()
        starts_new = False
        if norm_title:
            if current is None:
                starts_new = True
            elif norm_title.lower() != current["title"].lower():
                # Same board + same section type + similar title continues current section
                if asm and current.get("_asm_code") == asm and stype == current.get("vision_type"):
                    starts_new = False
                else:
                    starts_new = True

        if starts_new:
            if current is not None:
                sections.append(current)
            full_title = norm_title
            if asm and asm not in full_title.upper():
                full_title = "{} ({})".format(full_title, asm)
            current = {
                "title": full_title,
                "start_page": pn,
                "pages": {pn},
                "text_parts": [(pn, pt)],
                "_asm_code": asm or "",
                "vision_type": stype or classify_section(full_title),
            }
        else:
            if current is None:
                current = {
                    "title": "Cover & Overview",
                    "start_page": pn,
                    "pages": {pn},
                    "text_parts": [(pn, pt)],
                    "_asm_code": "",
                    "vision_type": "general",
                }
            else:
                current["pages"].add(pn)
                current["text_parts"].append((pn, pt))

    if current is not None:
        sections.append(current)

    return sections if len(sections) > 1 else []


def sections_fallback(doc: pymupdf.Document, watermarks: set, chunk: int = 30) -> list:
    sections = []
    for start in range(0, doc.page_count, chunk):
        end = min(start + chunk, doc.page_count) - 1
        pages = set(range(start, end + 1))
        text_parts = [(p, get_page_text(doc, p, watermarks)) for p in range(start, end + 1)]
        sections.append({
            "title": "Pages {}-{}".format(start + 1, end + 1),
            "start_page": start,
            "pages": pages,
            "text_parts": text_parts,
        })
    return sections


# ---------------------------------------------------------------------------
# Vision-based section detection (for scanned / image-only PDFs)
# ---------------------------------------------------------------------------

VISION_MODEL = os.environ.get("SCHEMATIC_VISION_MODEL", "claude-haiku-5-5")
VISION_BATCH = 4          # pages per API call
VISION_DPI   = 120        # lower DPI for efficient API transfer
SPARSE_THRESHOLD = 0.80   # trigger scanned pipeline when >= this fraction are image pages


def _is_sparse_text(page_classes: list) -> bool:
    """True when 80%+ of pages have no visible extractable text layer."""
    if not page_classes:
        return True
    return page_classes.count("image") / len(page_classes) >= SPARSE_THRESHOLD


VISION_MAX_PX = 2400      # cap longest side to stay well under API limits


def _render_page_jpeg(doc: pymupdf.Document, page_num: int) -> bytes:
    """Render a page to compressed grayscale JPEG for API transfer.

    Automatically scales oversized pages so the longest side never
    exceeds VISION_MAX_PX, keeping the image under API size limits.
    """
    page = doc[page_num]
    zoom = VISION_DPI / 72
    width_px = page.rect.width * zoom
    height_px = page.rect.height * zoom
    longest = max(width_px, height_px)
    if longest > VISION_MAX_PX:
        zoom = zoom * (VISION_MAX_PX / longest)
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY)
    image = preprocess_image(Image.frombytes("L", (pix.width, pix.height), pix.samples))
    image.thumbnail((VISION_MAX_PX, VISION_MAX_PX), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


_VISION_PROMPT = (
    "These are pages from an electronics service manual. "
    "For each page, return a JSON array with one object per page in order. "
    "Each object MUST have exactly these keys:\n"
    '  "title": the assembly or section name printed on the page '
    '(e.g. "Power Amplifier Assembly", "Parts List of Tone Control"); empty string if unclear\n'
    '  "assembly_code": board code visible in a title block or schematic border, '
    'format like "AWH-046", "AWR-099", "P800", "PCB 19-1360" — do NOT put the unit model number here; empty string if none visible\n'
    '  "section_type": one of "schematic", "parts-list", "adjustment", '
    '"specs", "exploded-view", "general"\n'
    '  "starts_new_section": true if this page starts a new assembly/section, '
    'false if it continues the previous page\n'
    "Respond with ONLY the JSON array — no markdown, no extra text."
)


def _call_vision_api(client, page_jpegs: list, page_offset: int) -> list:
    """Send a batch of JPEG bytes to Claude and return per-page metadata dicts."""
    content = []
    for i, jpeg_bytes in enumerate(page_jpegs):
        content.append({"type": "text", "text": "Page {}:".format(page_offset + i + 1)})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(jpeg_bytes).decode("ascii"),
            },
        })
    content.append({"type": "text", "text": _VISION_PROMPT})

    response = client.messages.create(
        model=VISION_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": content}],
    )

    raw = "\n".join(b.text for b in response.content if b.type == "text").strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return _blank_vision_results(len(page_jpegs))
    try:
        results = json.loads(m.group())
        while len(results) < len(page_jpegs):
            results.append(_blank_vision_entry(False))
        return results[: len(page_jpegs)]
    except (json.JSONDecodeError, ValueError):
        return _blank_vision_results(len(page_jpegs))


def _blank_vision_entry(starts_new: bool) -> dict:
    return {"title": "", "assembly_code": "", "section_type": "general", "starts_new_section": starts_new}


def _blank_vision_results(n: int) -> list:
    return [_blank_vision_entry(i == 0) for i in range(n)]


def _build_sections_from_vision_metadata(
    metadata: list, doc: pymupdf.Document, watermarks: set,
) -> list:
    """Convert per-page vision metadata into section dicts matching the standard format."""
    sections = []
    current = None

    for page_num, meta in enumerate(metadata):
        page_text = get_page_text(doc, page_num, watermarks)
        vis_title = meta.get("title", "").strip()
        asm_code = meta.get("assembly_code", "").strip().upper()

        if vis_title and asm_code and asm_code not in vis_title.upper():
            full_title = "{} ({})".format(vis_title, asm_code)
        elif vis_title:
            full_title = vis_title
        elif asm_code:
            full_title = "Assembly {}".format(asm_code)
        else:
            full_title = "Page {}".format(page_num + 1)

        starts_new = meta.get("starts_new_section", False) or current is None

        if current is not None and not starts_new:
            prev_asm = current.get("_asm_code", "")
            if prev_asm and asm_code and prev_asm != asm_code:
                starts_new = True

        if starts_new:
            if current:
                sections.append(current)
            current = {
                "title": full_title,
                "start_page": page_num,
                "pages": {page_num},
                "text_parts": [(page_num, page_text)],
                "_asm_code": asm_code,
                "vision_type": meta.get("section_type") or "general",
            }
        else:
            if current:
                current["pages"].add(page_num)
                current["text_parts"].append((page_num, page_text))

    if current:
        sections.append(current)

    return sections


def sections_from_vision(doc: pymupdf.Document, watermarks: set) -> list:
    """Use Claude vision API to identify sections in image-only PDFs.

    Requires ANTHROPIC_API_KEY environment variable.
    Returns sections in the same format as other detection methods.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("  ANTHROPIC_API_KEY not set — skipping vision analysis.")
        return []

    try:
        import anthropic
    except ImportError:
        print("  'anthropic' package not installed — skipping vision analysis.")
        print("  Install with: pip install anthropic")
        return []

    client = anthropic.Anthropic(api_key=api_key)
    total = doc.page_count
    print("  Analyzing {} pages in batches of {} (model: {})...".format(
        total, VISION_BATCH, VISION_MODEL,
    ))

    all_metadata: list = []
    for batch_start in range(0, total, VISION_BATCH):
        batch_end = min(batch_start + VISION_BATCH, total)
        page_jpegs = [_render_page_jpeg(doc, p) for p in range(batch_start, batch_end)]
        try:
            batch_meta = _call_vision_api(client, page_jpegs, batch_start)
        except Exception as exc:
            print("    Warning: API error pages {}-{}: {}".format(batch_start + 1, batch_end, exc))
            batch_meta = _blank_vision_results(batch_end - batch_start)
        all_metadata.extend(batch_meta)
        print("  Pages {}/{} analysed".format(min(batch_end, total), total), end="\r", flush=True)

    print()

    sections = _build_sections_from_vision_metadata(all_metadata, doc, watermarks)

    assemblies = {s["_asm_code"] for s in sections if s.get("_asm_code")}
    if assemblies:
        print("  Assemblies identified: {}".format(", ".join(sorted(assemblies))))

    return sections


# ---------------------------------------------------------------------------
# Section classification (schematic, parts-list, adjustment, etc.)
# ---------------------------------------------------------------------------

SECTION_TYPES = [
    ("parts-list", re.compile(
        r"parts?\s+list|parts?\s+location|miscellaneous\s+parts|electrical\s+parts|mechanical\s+parts|"
        r"^(?:resistors|capacitors|diodes|transistors|semiconductors)$",
        re.IGNORECASE,
    )),
    ("adjustment", re.compile(
        r"adjust|tracking|idle\s+current|bias|alignment|calibrat|justierung|r[eé]glage|ajuste",
        re.IGNORECASE,
    )),
    ("specs", re.compile(
        r"specification|spec\b",
        re.IGNORECASE,
    )),
    ("exploded-view", re.compile(
        r"exploded\s+view|disassembly|packing|assembling\s+procedure",
        re.IGNORECASE,
    )),
    ("schematic", re.compile(
        r"schematic|circuit\s+diagram|circuit\s+description|circuit\s+board|wiring\s+.*diagram|block\s+diagram|"
        r"connection\s+diagram|internal\s+circuitry|front\s+end|multiplex|fm\s+tun|am\s+tun|"
        r"tone\s+control|power\s+amplifier\s+assembly|power\s+supply.*assembly|"
        r"filter.*assembly|headphone.*assembly|tuner.*assembly|amplifier\s+assembly|"
        r"de-emphasis.*assembly|printed\s+circuit",
        re.IGNORECASE,
    )),
]


def classify_section(title: str) -> str:
    """Return a section type label based on title keywords."""
    for stype, pattern in SECTION_TYPES:
        if pattern.search(title):
            return stype
    return "general"


# ---------------------------------------------------------------------------
# Adaptive Image Extraction & OCR Sidecars
# ---------------------------------------------------------------------------

DPI_SCHEMATIC = 300      # High resolution for tiny schematic designators
DPI_GENERAL = 200
MAX_SCHEMATIC_PX = 4096  # Prevent pixel explosion on malformed oversized PDF pages
MAX_GENERAL_PX = 3200


def _choose_render_matrix(page: pymupdf.Page, target_dpi: int, max_px: int) -> pymupdf.Matrix:
    """Compute an adaptive render matrix that preserves native scan detail and caps huge pages.

    - Standard 612x792pt pages with 300 DPI scans render at full native ~300 DPI.
    - Pure raster scan pages are never pointlessly upscaled beyond native image pixels.
    - Malformed giant-point pages (e.g. 5100x6324 pt scans) are clamped to max_px.
    """
    rect = page.rect
    w_pt = max(float(rect.width), 1.0)
    h_pt = max(float(rect.height), 1.0)
    zoom = target_dpi / 72.0

    # If the page is a single full-page raster scan with no vector line art, cap at native pixel scale.
    imgs = page.get_image_info(xrefs=True)
    drawings = page.get_drawings()
    if len(imgs) == 1 and len(drawings) <= 5:
        im = imgs[0]
        bbox = im.get("bbox")
        if bbox:
            cov_w = abs(bbox[2] - bbox[0]) / w_pt
            cov_h = abs(bbox[3] - bbox[1]) / h_pt
            if cov_w >= 0.70 and cov_h >= 0.70 and im.get("width", 0) > 0 and im.get("height", 0) > 0:
                native_zoom = max(im["width"] / max(abs(bbox[2] - bbox[0]), 1.0),
                                  im["height"] / max(abs(bbox[3] - bbox[1]), 1.0))
                # Don't upscale past 1.05x native pixels of a single raster scan
                zoom = min(zoom, native_zoom * 1.05)

    # Always clamp longest rendered side to max_px to avoid OOM on oversized pages
    longest_px = max(w_pt, h_pt) * zoom
    if longest_px > max_px:
        zoom = max_px / max(w_pt, h_pt)

    return pymupdf.Matrix(zoom, zoom)


def _extract_pdf_words(page: pymupdf.Page) -> tuple[list[dict], bool]:
    """Extract PDF-native positioned words, distinguishing visible text from hidden OCR."""
    visible_spans = _visible_span_rects(page)
    has_visible = False
    words = []
    w_pt = max(float(page.rect.width), 1.0)
    h_pt = max(float(page.rect.height), 1.0)
    for word in page.get_text("words", sort=True):
        original_box = pymupdf.Rect(word[:4])
        center = (original_box.tl + original_box.br) / 2
        box = original_box * page.rotation_matrix
        is_vis = any(center in span for span in visible_spans)
        if is_vis:
            has_visible = True
        words.append({
            "text": word[4],
            "bbox": [
                round(max(0.0, min(1.0, box.x0 / w_pt)), 5),
                round(max(0.0, min(1.0, box.y0 / h_pt)), 5),
                round(max(0.0, min(1.0, box.x1 / w_pt)), 5),
                round(max(0.0, min(1.0, box.y1 / h_pt)), 5),
            ],
            "visible": is_vis,
            "source": "pdf-text" if is_vis else "pdf-ocr",
        })
    return words, has_visible


def extract_page_artifacts(
    doc: pymupdf.Document,
    page_num: int,
    out_dir: Path,
    image_name: str,
    dpi: int = DPI_GENERAL,
    section_type: str = "general",
    run_ocr: bool = True,
    ocr_backend: Optional[str] = None,
) -> dict:
    """Render a PDF page to grayscale PNG, run local OCR on scanned pages, write .text.json.

    Returns dict: {"filename", "ocr_markdown", "orientation", "ocr_backend", "word_count", "text_for_index"}.
    """
    page = doc[page_num]
    max_px = MAX_SCHEMATIC_PX if section_type == "schematic" else MAX_GENERAL_PX
    mat = _choose_render_matrix(page, dpi, max_px)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY)
    filename = "{}.png".format(image_name)
    image_path = out_dir / filename
    pix.save(str(image_path))

    words, has_visible = _extract_pdf_words(page)
    ocr_markdown = ""
    orientation = 0
    used_backend = None

    if run_ocr and not has_visible and ocr_engine.active_ocr_backend(ocr_backend):
        pil_img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        if section_type in {"schematic", "exploded-view"}:
            ocr_res = ocr_engine.ocr_schematic_words(
                pil_img, tiled=True, multi_angle=True, backend=ocr_backend,
            )
            ocr_words = ocr_res["words"]
            orientation = ocr_res["orientation"]
            used_backend = ocr_res["backend"]
        else:
            ocr_res = ocr_engine.ocr_document_page(
                pil_img,
                is_parts_list=(section_type == "parts-list"),
                backend=ocr_backend,
            )
            ocr_words = ocr_res["words"]
            ocr_markdown = ocr_res["markdown"]
            orientation = ocr_res["orientation"]
            used_backend = ocr_res["backend"]

        # Replace noisy hidden PDF OCR with clean local OCR when local OCR found words
        if ocr_words:
            words = ocr_words

    metadata = {
        "version": 1,
        "page": page_num + 1,
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "width": pix.width,
        "height": pix.height,
        "orientation": orientation,
        "ocr_backend": used_backend,
        "words": words,
    }
    image_path.with_suffix(".text.json").write_text(json.dumps(metadata), encoding="utf-8")

    text_for_index = ocr_markdown or " ".join(w["text"] for w in words)
    return {
        "filename": filename,
        "ocr_markdown": ocr_markdown,
        "orientation": orientation,
        "ocr_backend": used_backend,
        "word_count": len(words),
        "text_for_index": text_for_index,
    }


def extract_page_image(
    doc: pymupdf.Document, page_num: int, out_dir: Path,
    image_name: str, dpi: int = DPI_GENERAL,
) -> str:
    """Render a PDF page to a grayscale PNG and write .text.json sidecar. Returns filename."""
    result = extract_page_artifacts(doc, page_num, out_dir, image_name, dpi=dpi)
    return result["filename"]


def make_image_name(section_slug: str, page_num: int, section_type: str, page_index: int) -> str:
    """Build a descriptive image filename."""
    suffix = ""
    if section_type == "schematic":
        suffix = "-schematic"
    elif section_type == "parts-list":
        suffix = "-parts"
    elif section_type == "exploded-view":
        suffix = "-exploded"
    elif section_type == "adjustment":
        suffix = "-adjustment"
    return "{}{}-p{:03d}".format(section_slug, suffix, page_num + 1)


# ---------------------------------------------------------------------------
# Parts-list & Native PDF table detection
# ---------------------------------------------------------------------------

def extract_native_tables_markdown(page: pymupdf.Page) -> list[str]:
    """Use PyMuPDF 2.2 find_tables() to extract ruled tables from native-text pages."""
    tables_md = []
    try:
        finder = page.find_tables()
    except Exception:
        return []
    for table in getattr(finder, "tables", []):
        rows = table.extract()
        if not rows or len(rows) < 2:
            continue
        cleaned_rows = [
            [(cell or "").replace("\n", " ").replace("|", "\\|").strip() for cell in row]
            for row in rows
        ]
        # Skip empty tables
        if not any(any(c for c in r) for r in cleaned_rows):
            continue
        col_count = max(len(r) for r in cleaned_rows)
        norm_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = norm_rows[0]
        if not any(header):
            header = ["Col {}".format(i + 1) for i in range(col_count)]
            body = norm_rows
        else:
            body = norm_rows[1:]
        md = "| " + " | ".join(header) + " |"
        md += "\n| " + " | ".join(["---"] * col_count) + " |"
        for r in body:
            if any(r):
                md += "\n| " + " | ".join(r) + " |"
        tables_md.append(md)
    return tables_md


def try_format_as_table(text: str) -> str:
    """If text looks like a parts list, convert to a markdown table."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 3:
        return text

    table_lines = []
    non_table = []
    part_pattern = re.compile(r"^([A-Z]{1,3}\d{1,4})\s{2,}(.+?)$")

    for line in lines:
        if part_pattern.match(line.strip()):
            table_lines.append(line.strip())
        else:
            if table_lines:
                non_table.append(_build_table(table_lines))
                table_lines = []
            non_table.append(line)

    if table_lines:
        non_table.append(_build_table(table_lines))

    return "\n".join(non_table)


def _build_table(lines: list) -> str:
    """Convert lines that look like parts entries into a markdown table."""
    rows = []
    for line in lines:
        cols = re.split(r"\s{2,}", line.strip())
        rows.append(cols)

    if not rows:
        return "\n".join(lines)

    col_counts = Counter(len(r) for r in rows)
    target_cols = col_counts.most_common(1)[0][0]

    normalized = []
    for r in rows:
        if len(r) < target_cols:
            r = r + [""] * (target_cols - len(r))
        elif len(r) > target_cols:
            r = r[:target_cols - 1] + [" ".join(r[target_cols - 1:])]
        normalized.append(r)

    headers = ["Designator", "Value", "Part Number", "Description"]
    if target_cols <= len(headers):
        header = headers[:target_cols]
    else:
        header = ["Col {}".format(i + 1) for i in range(target_cols)]

    table = "| {} |".format(" | ".join(header))
    table += "\n| {} |".format(" | ".join(["---"] * target_cols))
    for row in normalized:
        table += "\n| {} |".format(" | ".join(row))

    return table


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_section(
    section: dict,
    index: int,
    out_dir: Path,
    page_classes: list,
    doc: pymupdf.Document,
    section_type: str,
    *,
    model_tokens: Optional[set[str]] = None,
    run_ocr: bool = True,
    ocr_backend: Optional[str] = None,
    image_metadata_out: Optional[dict] = None,
    semiconductors_out: Optional[dict] = None,
) -> tuple:
    title = section["title"]
    slug = slugify(title) or "section-{}".format(index)
    filename = "{:02d}-{}.md".format(index, slug)
    assembly = extract_assembly_code(title, model_tokens) or section.get("_asm_code") or None

    pages = sorted(section["pages"])
    if not pages:
        return filename, title, "0", section_type, assembly, []

    page_range = (
        "{}-{}".format(pages[0] + 1, pages[-1] + 1)
        if len(pages) > 1
        else str(pages[0] + 1)
    )

    image_files = []
    parts = []

    parts.append("# {}".format(title))
    tag_parts = []
    if section_type != "general":
        tag_parts.append("`{}`".format(section_type))
    if assembly:
        tag_parts.append("**Board:** `{}`".format(assembly))
    if tag_parts:
        parts.append(" | ".join(tag_parts))
    parts.append("<!-- pages {} -->".format(page_range))
    parts.append("")

    dpi = DPI_SCHEMATIC if section_type == "schematic" else DPI_GENERAL

    for page_idx, (page_num, text) in enumerate(section["text_parts"]):
        is_image = page_num < len(page_classes) and page_classes[page_num] == "image"
        cleaned = clean_text(text) if not is_image else ""

        if is_image or section_type in {"schematic", "parts-list", "adjustment", "exploded-view"}:
            img_name = make_image_name(slug, page_num, section_type, page_idx)
            art = extract_page_artifacts(
                doc, page_num, out_dir, img_name, dpi=dpi,
                section_type=section_type, run_ocr=run_ocr, ocr_backend=ocr_backend,
            )
            img_file = art["filename"]
            image_files.append(img_file)
            if image_metadata_out is not None:
                image_metadata_out[img_file] = {
                    "page": page_num + 1,
                    "section_file": filename,
                    "section_type": section_type,
                    "board": assembly,
                    "orientation": art["orientation"],
                    "ocr_backend": art["ocr_backend"],
                    "word_count": art["word_count"],
                }

            parts.append("---")
            parts.append("*Page {}*\n".format(page_num + 1))
            parts.append("![{} — page {}]({})".format(title, page_num + 1, img_file))

            # Prefer native visible text (with native tables), otherwise include clean local OCR markdown
            body_text = ""
            if cleaned.strip():
                native_tables = extract_native_tables_markdown(doc[page_num]) if section_type in {"parts-list", "specs", "adjustment"} else []
                if native_tables:
                    body_text = "\n\n".join(native_tables)
                else:
                    body_text = try_format_as_table(cleaned) if section_type == "parts-list" else cleaned
            elif art["ocr_markdown"].strip():
                body_text = art["ocr_markdown"]
            elif not is_image and text.strip():
                body_text = clean_text(text)

            if body_text.strip():
                parts.append("")
                parts.append(body_text)
            parts.append("")

            index_text = body_text or art["text_for_index"]
        elif cleaned.strip():
            parts.append("---")
            parts.append("*Page {}*\n".format(page_num + 1))
            native_tables = extract_native_tables_markdown(doc[page_num]) if section_type in {"parts-list", "specs", "adjustment"} else []
            if native_tables:
                body_text = cleaned + "\n\n" + "\n\n".join(native_tables)
            elif section_type == "parts-list":
                body_text = try_format_as_table(cleaned)
            else:
                body_text = cleaned
            parts.append(body_text)
            parts.append("")
            index_text = body_text
        else:
            index_text = ""

        if semiconductors_out is not None and index_text:
            for semi in ocr_engine.extract_semiconductors(index_text):
                semiconductors_out.setdefault(semi, set()).add((filename, title, page_num + 1))

    (out_dir / filename).write_text("\n".join(parts), encoding="utf-8")
    return filename, title, page_range, section_type, assembly, image_files


def write_index(
    manual_name: str,
    section_info: list,
    out_dir: Path,
    stats: dict,
    semiconductors: Optional[dict] = None,
    image_metadata: Optional[dict] = None,
):
    """Write _index.md and _manifest.json with metadata, semiconductors, cross-references, and TOC."""
    lines = []

    lines.append("# {}".format(manual_name))
    lines.append("")
    lines.append("## Metadata")
    lines.append("")
    lines.append("- **Total pages:** {} ({} native text, {} scanned/diagrams)".format(
        stats["total"], stats["text"], stats["image"],
    ))
    if stats.get("ocr_backend"):
        lines.append("- **Local OCR engine:** `{}`".format(stats["ocr_backend"]))

    assemblies = []
    for _, title, _, stype, asm, _ in section_info:
        if asm and asm not in [a[0] for a in assemblies]:
            assemblies.append((asm, title))
    if assemblies:
        lines.append("- **Board assemblies:**")
        for code, title in assemblies:
            lines.append("  - `{}` — {}".format(code, title))

    lines.append("")

    if stats["image"] > stats["text"]:
        lines.append(
            "> This manual is primarily scanned diagrams/schematics. Each section's "
            "markdown file embeds its PNG images inline alongside extracted OCR text/tables. "
            "Schematic images are rendered up to {} DPI (native scan resolution preserved).".format(DPI_SCHEMATIC)
        )
        lines.append("")

    lines.append("## Table of Contents")
    lines.append("")

    valid_sections = [s for s in section_info if s[2] != "0"]
    for fname, title, pr, stype, asm, images in valid_sections:
        badge = " `{}`".format(asm) if asm else ""
        type_tag = " _({})_".format(stype) if stype != "general" else ""
        lines.append("- [{}]({}) (pages {}){}{}".format(title, fname, pr, type_tag, badge))
    lines.append("")

    # Cross-reference: assembly → schematic + parts list
    asm_sections = defaultdict(list)
    for fname, title, pr, stype, asm, images in valid_sections:
        if asm:
            asm_sections[asm].append((fname, title, stype, images))

    if asm_sections:
        lines.append("## Assembly Cross-Reference")
        lines.append("")
        for code, entries in asm_sections.items():
            lines.append("### `{}`".format(code))
            for fname, title, stype, images in entries:
                lines.append("- [{}]({}) ({})".format(title, fname, stype))
                for img in images:
                    lines.append("  - Image: `{}`".format(img))
            lines.append("")

    # Semiconductor cross-reference (transistors, diodes, ICs)
    if semiconductors:
        lines.append("## Semiconductor Cross-Reference")
        lines.append("")
        lines.append("| Part No. | Sections / Pages |")
        lines.append("| --- | --- |")
        for semi in sorted(semiconductors):
            refs = sorted(semiconductors[semi], key=lambda r: (r[2], r[0]))
            formatted = ", ".join("[{}]({}) (p.{})".format(t[:32], fn, pg) for fn, t, pg in refs[:6])
            if len(refs) > 6:
                formatted += " (+{} more)".format(len(refs) - 6)
            lines.append("| `{}` | {} |".format(semi, formatted))
        lines.append("")

    (out_dir / "_index.md").write_text("\n".join(lines), encoding="utf-8")

    # Machine-readable manifest for fast MCP tool lookups
    manifest = {
        "version": 1,
        "manual": manual_name,
        "stats": stats,
        "sections": [
            {
                "file": fname,
                "title": title,
                "pages": pr,
                "type": stype,
                "board": asm,
                "images": images,
            }
            for fname, title, pr, stype, asm, images in valid_sections
        ],
        "assemblies": {
            code: [
                {"file": fname, "title": title, "type": stype, "images": images}
                for fname, title, stype, images in entries
            ]
            for code, entries in asm_sections.items()
        },
        "semiconductors": {
            semi: [{"file": fn, "title": t, "page": pg} for fn, t, pg in sorted(refs, key=lambda r: (r[2], r[0]))]
            for semi, refs in sorted((semiconductors or {}).items())
        },
        "images": image_metadata or {},
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Re-extraction hygiene
# ---------------------------------------------------------------------------

SUPERSEDED_DIR = "_superseded"
_GENERATED_MD_RE = re.compile(r"^\d{2,3}-.+\.md$")
_GENERATED_SUFFIXES = (".png", ".jpg", ".jpeg", ".text.json")


def _is_generated_output(name: str) -> bool:
    """True for files this converter writes at the top level of a manual folder."""
    low = name.lower()
    if name in ("_index.md", "_manifest.json"):
        return True
    if _GENERATED_MD_RE.match(name):
        return True
    return low.endswith(_GENERATED_SUFFIXES)


def prune_stale_outputs(out_dir: Path, produced: set[str]) -> list[str]:
    """Move generated files from an earlier extraction that this run did not produce.

    Stale section files and images otherwise linger beside the new ones, which makes
    search return duplicate hits and lets section-number lookups collide (an old
    ``06-foo.md`` next to a new ``06-bar.md``). Files are moved, not deleted, into
    ``_superseded/`` (replaced on each run, so the previous extraction stays one step
    recoverable). Subfolders such as ``_circuits/`` and non-generated files are untouched.
    """
    stale = sorted(
        f for f in out_dir.iterdir()
        if f.is_file() and f.name not in produced and _is_generated_output(f.name)
    )
    if not stale:
        return []
    dest = out_dir / SUPERSEDED_DIR
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    for f in stale:
        shutil.move(str(f), str(dest / f.name))
    return [f.name for f in stale]


def convert_pdf(
    pdf_path: str,
    output_dir: Optional[str] = None,
    *,
    run_ocr: bool = True,
    ocr_backend: Optional[str] = None,
    vision_sections: bool = False,
    workers: int = 4,
):
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        print("Error: File not found: {}".format(pdf_path), file=sys.stderr)
        sys.exit(1)

    manual_name = pdf_path.stem
    safe_name = slugify(manual_name) or "manual"
    model_tokens = _normalize_model_tokens(manual_name)

    if output_dir:
        out = Path(output_dir).expanduser().resolve() / safe_name
    else:
        out = DEFAULT_OUTPUT_DIR / safe_name
    out.mkdir(parents=True, exist_ok=True)

    active_ocr = ocr_engine.active_ocr_backend(ocr_backend) if run_ocr else None
    print("Opening: {}".format(pdf_path))
    doc = pymupdf.open(str(pdf_path))
    print("Pages: {} | OCR backend: {}".format(doc.page_count, active_ocr or "disabled"))

    watermarks = find_watermarks(doc)
    if watermarks:
        print("Watermarks detected ({} patterns), filtering...".format(len(watermarks)))

    page_classes = classify_pages(doc, watermarks)
    text_count = page_classes.count("text")
    image_count = page_classes.count("image")
    print("Page types: {} native text, {} scanned/image".format(text_count, image_count))

    # Detect sections (deterministic metadata -> font analysis -> offline OCR -> Claude Vision -> fallback)
    sections = sections_from_toc_links(doc, watermarks)
    if sections:
        print("Sections from TOC links: {}".format(len(sections)))
    else:
        sections = sections_from_outline(doc, watermarks)
        if sections:
            print("Sections from PDF outline: {}".format(len(sections)))
        else:
            sections = sections_from_fonts(doc, watermarks, page_classes)
            if sections:
                print("Sections from font analysis: {}".format(len(sections)))
            elif _is_sparse_text(page_classes):
                if vision_sections:
                    print("Scanned PDF — running Claude vision section analysis...")
                    sections = sections_from_vision(doc, watermarks)
                else:
                    if active_ocr:
                        print("Scanned PDF detected — running offline OCR section detection ({})...".format(active_ocr))
                        sections = sections_from_ocr(doc, watermarks, model_tokens, backend=active_ocr, workers=workers)
                    if sections:
                        print("Sections from offline OCR: {}".format(len(sections)))
                    else:
                        print("Attempting Claude vision section analysis...")
                        sections = sections_from_vision(doc, watermarks)
                        if sections:
                            print("Sections from vision analysis: {}".format(len(sections)))
                if not sections:
                    print("Using page-based split...")
                    sections = sections_fallback(doc, watermarks)
            else:
                print("No sections detected, using page-based split...")
                sections = sections_fallback(doc, watermarks)

    # Filter out any empty sections defensively
    sections = [s for s in sections if s.get("pages")]

    section_info = []
    image_metadata: dict = {}
    semiconductors: dict = {}
    for i, section in enumerate(sections, start=1):
        stype = section.get("vision_type") or classify_section(section["title"])
        info = write_section(
            section, i, out, page_classes, doc, stype,
            model_tokens=model_tokens,
            run_ocr=run_ocr,
            ocr_backend=active_ocr,
            image_metadata_out=image_metadata,
            semiconductors_out=semiconductors,
        )
        section_info.append(info)
        fname, title, pr, stype, asm, imgs = info
        asm_tag = " [{}]".format(asm) if asm else ""
        print("  [{:02d}] {} (pages {}) <{}>{}".format(i, title, pr, stype, asm_tag))

    stats = {
        "total": doc.page_count,
        "text": text_count,
        "image": image_count,
        "ocr_backend": active_ocr,
    }
    write_index(
        manual_name, section_info, out, stats,
        semiconductors=semiconductors,
        image_metadata=image_metadata,
    )

    produced = {"_index.md", "_manifest.json"}
    for fname, _title, _pr, _stype, _asm, imgs in section_info:
        produced.add(fname)
        for img in imgs or []:
            produced.add(img)
            produced.add(str(Path(img).with_suffix(".text.json")))
    moved = prune_stale_outputs(out, produced)
    if moved:
        print("Moved {} file(s) from a previous extraction to {}/".format(len(moved), SUPERSEDED_DIR))

    print("\nOutput:   {}".format(out))
    print("Index:    {}".format(out / "_index.md"))
    print("Manifest: {}".format(out / "_manifest.json"))
    doc.close()


def main():
    parser = argparse.ArgumentParser(
        description="Convert PDF service manuals to structured markdown, high-res schematics, and OCR indices."
    )
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument(
        "--output-dir", "-o",
        help="Output directory (default: {})".format(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="Disable local OCR on scanned pages",
    )
    parser.add_argument(
        "--ocr-backend", choices=["auto", "vision", "tesseract"], default=None,
        help="Select OCR backend (default: auto)",
    )
    parser.add_argument(
        "--vision-sections", action="store_true",
        help="Use Claude vision API for section detection on scanned PDFs instead of offline OCR",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Worker threads for OCR section scanning (default: 4)",
    )
    args = parser.parse_args()
    convert_pdf(
        args.pdf,
        args.output_dir,
        run_ocr=not args.no_ocr,
        ocr_backend=args.ocr_backend,
        vision_sections=args.vision_sections,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
