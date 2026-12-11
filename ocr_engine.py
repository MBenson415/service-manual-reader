"""Local offline OCR and layout reconstruction for scanned service manuals.

Backends (auto-selected via SCHEMATIC_OCR env var):
  - 'vision':    macOS Apple Vision (VNRecognizeTextRequest on Neural Engine)
  - 'tesseract': Tesseract 5 CLI TSV fallback (cross-platform)
  - '0' / 'off': Disable local OCR
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import defaultdict
from io import BytesIO
from typing import Optional

from PIL import Image

from schematic_imaging import (
    estimate_skew,
    map_bbox_from_rotated,
    normalize_illumination,
    rotate_image_cw,
)

# ---------------------------------------------------------------------------
# Backend availability
# ---------------------------------------------------------------------------

try:
    import Vision as _AppleVision  # type: ignore
    from Foundation import NSData as _NSData, NSRange as _NSRange  # type: ignore
    import objc as _objc  # type: ignore

    _HAS_APPLE_VISION = True
except Exception:
    _AppleVision = None
    _NSData = None
    _NSRange = None
    _objc = None
    _HAS_APPLE_VISION = False


def ocr_enabled() -> bool:
    val = os.environ.get("SCHEMATIC_OCR", "auto").strip().lower()
    return val not in {"0", "false", "no", "off", "none"}


def active_ocr_backend(preferred: Optional[str] = None) -> Optional[str]:
    """Return the active OCR backend name ('vision', 'tesseract', or None)."""
    setting = (preferred or os.environ.get("SCHEMATIC_OCR", "auto")).strip().lower()
    if setting in {"0", "false", "no", "off", "none"}:
        return None
    if setting == "vision":
        return "vision" if _HAS_APPLE_VISION else None
    if setting == "tesseract":
        return "tesseract" if shutil.which("tesseract") else None
    # Auto preference: Apple Vision on macOS -> Tesseract CLI
    if _HAS_APPLE_VISION:
        return "vision"
    if shutil.which("tesseract"):
        return "tesseract"
    return None


# ---------------------------------------------------------------------------
# Designator & Semiconductor patterns
# ---------------------------------------------------------------------------

# Standard reference designators in vintage & modern audio schematics
DESIGNATOR_PREFIXES = (
    "IC", "VR", "ZD", "TR", "SW", "RY", "TH", "CN", "TP", "HB", "PL", "RL",
    "R", "C", "L", "D", "Q", "T", "F", "J", "P", "S", "X", "U", "K", "M",
)

_DESIGNATOR_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(DESIGNATOR_PREFIXES)
    + r")(\d{1,4})([A-Fa-f]|-[a-fA-F])?(?![A-Za-z0-9])"
)

_DESIGNATOR_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(DESIGNATOR_PREFIXES)
    + r")(\d{1,4})\s*[~–-]\s*(?:\1)?(\d{1,4})(?![A-Za-z0-9])"
)

# Common audio transistor, diode, and IC part numbers (for cross-reference index)
_SEMICONDUCTOR_RE = re.compile(
    r"\b("
    r"2S[ABCDJK]\d{2,4}(?:-[A-Z0-9]{1,3})?|"
    r"1[SN]\d{3,4}[A-Z]?|"
    r"STV\d+[A-Z0-9]*|"
    r"(?:AN|HA|LA|TA|BA|MN|STK|SVI|UPC|uPC|CXA|TC|LC|LB|KA|PA|PD|PE)\d{4,5}[A-Z0-9]*|"
    r"M5\d{3,4}[A-Z0-9]*|"
    r"(?:LM|LF|NE|TL|MC|CA|OP|RC|NJ[MR]|OPA)\d{3,4}[A-Z0-9]*|"
    r"(?:MJE?|TIP|BD|BC|BF|BU|IRF|KSA|KSC|KSD|KSB)\d{2,5}[A-Z]?"
    r")\b"
)

# Avoid false-positive designators that are actually units/dimensions/page numbers
_FALSE_DESIGNATOR_WORDS = frozenset({
    "F1", "F2", "P1", "P2", "M1", "M2", "M3", "M4", "M5", "M6",
})


def is_valid_designator(token: str) -> bool:
    """True when token matches a plausible electronics component designator."""
    cleaned = token.strip(".,:;()[]{}").upper()
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 10:
        return False
    m = re.fullmatch(
        r"(?:" + "|".join(DESIGNATOR_PREFIXES) + r")(\d{1,4})(?:[A-F]|-[A-F])?",
        cleaned,
    )
    if not m:
        return False
    num_str = m.group(1)
    # Reject 4-digit calendar years (e.g. P1976, M1980, S1979)
    if len(num_str) == 4 and cleaned[0] in {"M", "P", "S"} and 1950 <= int(num_str) <= 2035:
        return False
    return True


def extract_designators_from_text(text: str, expand_ranges: bool = True) -> list[str]:
    """Extract sorted unique component designators from a block of text."""
    found: set[str] = set()
    if expand_ranges:
        for m in _DESIGNATOR_RANGE_RE.finditer(text):
            prefix, start_s, end_s = m.group(1).upper(), m.group(2), m.group(3)
            start, end = int(start_s), int(end_s)
            if 0 < end - start <= 20:
                for n in range(start, end + 1):
                    cand = "{}{}".format(prefix, n)
                    if is_valid_designator(cand):
                        found.add(cand)
    for m in _DESIGNATOR_RE.finditer(text):
        prefix = m.group(1).upper()
        num = m.group(2)
        suffix = (m.group(3) or "").upper()
        # Skip common mechanical/metric screws like M3, M4 in general text if suffix empty
        cand = "{}{}{}".format(prefix, num, suffix)
        if is_valid_designator(cand):
            found.add(cand)
    return sorted(found)


def extract_semiconductors(text: str) -> list[str]:
    """Extract sorted unique semiconductor part numbers (transistors, ICs, diodes)."""
    found: set[str] = set()
    for m in _SEMICONDUCTOR_RE.finditer(text):
        part = m.group(1)
        # Normalize uPC -> uPC, others uppercase
        if part.lower().startswith("upc"):
            part = "uPC" + part[3:].upper()
        else:
            part = part.upper()
        # Reject short numeric noise
        if len(part) >= 4:
            found.add(part)
    return sorted(found)


# ---------------------------------------------------------------------------
# Core OCR backends
# ---------------------------------------------------------------------------

def _clamp_bbox(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [
        round(max(0.0, min(1.0, x0)), 5),
        round(max(0.0, min(1.0, y0)), 5),
        round(max(0.0, min(1.0, x1)), 5),
        round(max(0.0, min(1.0, y1)), 5),
    ]


def _vision_recognize(
    image: Image.Image, *, technical: bool = False, word_level: bool = False,
) -> list[dict]:
    """Run Apple Vision VNRecognizeTextRequest on a PIL image in memory."""
    if not _HAS_APPLE_VISION:
        return []

    def _run() -> list[dict]:
        buf = BytesIO()
        img = image if image.mode in ("L", "RGB") else image.convert("L")
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        ns_data = _NSData.dataWithBytes_length_(raw, len(raw))

        req = _AppleVision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(_AppleVision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(not technical)
        req.setRecognitionLanguages_(["en-US"])
        try:
            req.setMinimumTextHeight_(0.004 if technical else 0.006)
        except Exception:
            pass

        handler = _AppleVision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
        ok, _err = handler.performRequests_error_([req], None)
        if not ok:
            return []

        results: list[dict] = []
        observations = req.results() or []
        for obs in observations:
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            cand = candidates[0]
            text = str(cand.string()).strip()
            if not text:
                continue
            conf = float(cand.confidence())
            bb = obs.boundingBox()
            # Vision origin is bottom-left; convert to top-left normalized [x0, y0, x1, y1]
            line_bbox = _clamp_bbox(
                bb.origin.x,
                1.0 - bb.origin.y - bb.size.height,
                bb.origin.x + bb.size.width,
                1.0 - bb.origin.y,
            )

            if not word_level:
                results.append({"text": text, "bbox": line_bbox, "confidence": round(conf, 3)})
                continue

            # Extract per-word bounding boxes via candidate.boundingBoxForRange_error_
            for match in re.finditer(r"\S+", text):
                word = match.group(0)
                w_bbox = line_bbox
                try:
                    ns_range = _NSRange(match.start(), match.end() - match.start())
                    rect_obs, w_err = cand.boundingBoxForRange_error_(ns_range, None)
                    if rect_obs is not None and w_err is None:
                        wbb = rect_obs.boundingBox()
                        w_bbox = _clamp_bbox(
                            wbb.origin.x,
                            1.0 - wbb.origin.y - wbb.size.height,
                            wbb.origin.x + wbb.size.width,
                            1.0 - wbb.origin.y,
                        )
                except Exception:
                    # Linear proportional fallback within the line box
                    total_len = max(len(text), 1)
                    lx0, ly0, lx1, ly1 = line_bbox
                    span = lx1 - lx0
                    w_bbox = _clamp_bbox(
                        lx0 + span * (match.start() / total_len),
                        ly0,
                        lx0 + span * (match.end() / total_len),
                        ly1,
                    )
                results.append({"text": word, "bbox": w_bbox, "confidence": round(conf, 3)})

        return results

    if _objc is not None and hasattr(_objc, "autorelease_pool"):
        with _objc.autorelease_pool():
            return _run()
    return _run()


def _tesseract_recognize(
    image: Image.Image, *, technical: bool = False, word_level: bool = False,
) -> list[dict]:
    """Run Tesseract 5 CLI TSV OCR as a cross-platform fallback."""
    exe = shutil.which("tesseract")
    if not exe:
        return []
    img = image if image.mode in ("L", "RGB") else image.convert("L")
    w, h = img.size
    if w < 8 or h < 8:
        return []
    buf = BytesIO()
    img.save(buf, format="PNG")
    psm = "11" if technical else "6"
    try:
        proc = subprocess.run(
            [exe, "stdin", "stdout", "--psm", psm, "-l", "eng", "tsv"],
            input=buf.getvalue(),
            capture_output=True,
            timeout=30,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []

    rows = proc.stdout.decode("utf-8", errors="replace").splitlines()
    if len(rows) < 2:
        return []

    words: list[dict] = []
    lines_map: dict[tuple[int, int, int], list[dict]] = defaultdict(list)

    for line in rows[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            conf = float(cols[10])
            if conf < 0:
                continue
            left = float(cols[6])
            top = float(cols[7])
            bw = float(cols[8])
            bh = float(cols[9])
            key = (int(cols[2]), int(cols[3]), int(cols[4]))
        except ValueError:
            continue
        item = {
            "text": text,
            "bbox": _clamp_bbox(left / w, top / h, (left + bw) / w, (top + bh) / h),
            "confidence": round(min(1.0, conf / 100.0), 3),
        }
        words.append(item)
        lines_map[key].append(item)

    if word_level:
        return words

    lines: list[dict] = []
    for group in lines_map.values():
        group.sort(key=lambda item: item["bbox"][0])
        joined = " ".join(item["text"] for item in group)
        x0 = min(item["bbox"][0] for item in group)
        y0 = min(item["bbox"][1] for item in group)
        x1 = max(item["bbox"][2] for item in group)
        y1 = max(item["bbox"][3] for item in group)
        avg_conf = sum(item["confidence"] for item in group) / len(group)
        lines.append({"text": joined, "bbox": _clamp_bbox(x0, y0, x1, y1), "confidence": round(avg_conf, 3)})
    return lines


def recognize_text(
    image: Image.Image,
    *,
    technical: bool = False,
    word_level: bool = False,
    backend: Optional[str] = None,
) -> list[dict]:
    """Run local OCR on a PIL image and return positioned text dicts."""
    chosen = active_ocr_backend(backend)
    if chosen == "vision":
        return _vision_recognize(image, technical=technical, word_level=word_level)
    if chosen == "tesseract":
        return _tesseract_recognize(image, technical=technical, word_level=word_level)
    return []


# ---------------------------------------------------------------------------
# Orientation detection & multi-angle schematic OCR
# ---------------------------------------------------------------------------

def detect_text_orientation(image: Image.Image, backend: Optional[str] = None) -> int:
    """Detect clockwise rotation (0, 90, 180, or 270) needed to make dominant text upright.

    Uses bounding-box aspect ratio on a fast preview pass, and only tests 90/270
    when the majority of multi-character text detections are vertically oriented
    (like sideways landscape schematics drawn on portrait pages).
    """
    chosen = active_ocr_backend(backend)
    if not chosen:
        return 0

    preview = image.convert("L")
    preview.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    obs0 = recognize_text(preview, technical=True, word_level=False, backend=chosen)
    if not obs0:
        return 0

    # Measure horizontal vs vertical multi-character text boxes in pixels
    pw, ph = preview.size
    horiz = 0
    vert = 0
    for item in obs0:
        alnum = re.sub(r"[^A-Za-z0-9]", "", item["text"])
        if len(alnum) < 3:
            continue
        x0, y0, x1, y1 = item["bbox"]
        bw = (x1 - x0) * pw
        bh = (y1 - y0) * ph
        if bw > bh * 1.25:
            horiz += 1
        elif bh > bw * 1.25:
            vert += 1

    # If text is predominantly horizontal (normal upright page), keep 0°
    if horiz >= vert or vert < 3:
        return 0

    # Dominant text is sideways! Compare 90° CW vs 270° CW to pick upright direction.
    best_deg = 0
    best_score = -1.0
    for deg in (90, 270):
        rotated = rotate_image_cw(preview, deg)
        obs = recognize_text(rotated, technical=True, word_level=False, backend=chosen)
        rw, rh = rotated.size
        score = 0.0
        for item in obs:
            txt = item["text"]
            alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
            if len(alnum) < 2:
                continue
            x0, y0, x1, y1 = item["bbox"]
            bw = (x1 - x0) * rw
            bh = (y1 - y0) * rh
            if bw >= bh:
                score += item["confidence"] * (2.0 if _DESIGNATOR_RE.search(txt) else 1.0)
        if score > best_score:
            best_score = score
            best_deg = deg

    return best_deg


def _dedupe_words(words: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Deduplicate overlapping OCR word detections from tiled/multi-angle passes."""
    if len(words) <= 1:
        return words
    # Prefer higher confidence, then longer text
    ordered = sorted(words, key=lambda w: (-w.get("confidence", 0.0), -len(w.get("text", ""))))
    kept: list[dict] = []
    for cand in ordered:
        c_text = cand["text"].upper()
        cx0, cy0, cx1, cy1 = cand["bbox"]
        c_area = max((cx1 - cx0) * (cy1 - cy0), 1e-9)
        duplicate = False
        for prev in kept:
            if prev["text"].upper() != c_text:
                continue
            px0, py0, px1, py1 = prev["bbox"]
            ix0, iy0 = max(cx0, px0), max(cy0, py0)
            ix1, iy1 = min(cx1, px1), min(cy1, py1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                p_area = max((px1 - px0) * (py1 - py0), 1e-9)
                union = c_area + p_area - inter
                if union > 0 and inter / union >= iou_threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda w: (round(w["bbox"][1], 3), round(w["bbox"][0], 3)))
    return kept


def _prepare_for_ocr(image: Image.Image) -> Image.Image:
    """Light, non-ringing preparation tailored for neural OCR (Apple Vision / Tesseract).

    Unlike human/VLM enhancement, neural OCR performs best on natural anti-aliased
    grayscale strokes without CLAHE/UnsharpMask ringing halos. We only deskew when
    skewed, and normalize illumination only on very low-contrast / dim scans.
    """
    import numpy as np

    gray = image.convert("L")
    pixels = np.asarray(gray, dtype=np.uint8)
    if pixels.size == 0 or float(np.std(pixels)) < 1.5:
        return gray
    angle = estimate_skew(gray)
    if angle:
        fill = int(np.percentile(pixels, 95))
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
        pixels = np.asarray(gray, dtype=np.uint8)
    if float(np.std(pixels)) < 18.0:
        gray = Image.fromarray(normalize_illumination(pixels, suppress_bleedthrough=False))
    return gray


def ocr_schematic_words(
    image: Image.Image,
    *,
    tiled: bool = True,
    multi_angle: bool = True,
    backend: Optional[str] = None,
) -> dict:
    """Run high-recall local OCR on a schematic/PCB image.

    Automatically detects sideways orientation, optionally scans overlapping 2x2
    tiles and orthogonal 90° labels, and maps all bounding boxes accurately back
    to normalized original-image coordinates.
    """
    chosen = active_ocr_backend(backend)
    if not chosen:
        return {"words": [], "orientation": 0, "backend": None}

    cleaned = _prepare_for_ocr(image)
    w, h = cleaned.size
    orientation = detect_text_orientation(cleaned, backend=chosen)

    all_words: list[dict] = []

    def _collect_from_region(
        region: Image.Image, rx0: float, ry0: float, rx1: float, ry1: float, rot_cw: int,
    ):
        target = rotate_image_cw(region, rot_cw) if rot_cw else region
        words = recognize_text(target, technical=True, word_level=True, backend=chosen)
        rw = rx1 - rx0
        rh = ry1 - ry0
        for item in words:
            if item["confidence"] < 0.25:
                continue
            unrot = map_bbox_from_rotated(item["bbox"], rot_cw) if rot_cw else item["bbox"]
            mapped = _clamp_bbox(
                rx0 + unrot[0] * rw,
                ry0 + unrot[1] * rh,
                rx0 + unrot[2] * rw,
                ry0 + unrot[3] * rh,
            )
            all_words.append({
                "text": item["text"],
                "bbox": mapped,
                "visible": False,
                "source": "local-ocr",
                "confidence": item["confidence"],
                "rotation": rot_cw,
            })

    # Always run a full-page pass at the detected primary orientation
    _collect_from_region(cleaned, 0.0, 0.0, 1.0, 1.0, orientation)
    if orientation != 0:
        # Also catch upright headers/title blocks on sideways schematic pages
        _collect_from_region(cleaned, 0.0, 0.0, 1.0, 1.0, 0)

    # For large dense schematics, run overlapping 2x2 tiles so tiny 6pt designators are readable
    if tiled and max(w, h) >= 1200:
        overlap = 0.08
        pad_x = int(round(w / 2 * overlap / 2))
        pad_y = int(round(h / 2 * overlap / 2))
        angles = [orientation]
        if multi_angle:
            ortho = (orientation + 90) % 360
            if ortho not in angles:
                angles.append(ortho)
        for row in range(2):
            for col in range(2):
                left = max(0, col * w // 2 - pad_x)
                top = max(0, row * h // 2 - pad_y)
                right = min(w, (col + 1) * w // 2 + pad_x)
                bottom = min(h, (row + 1) * h // 2 + pad_y)
                tile = cleaned.crop((left, top, right, bottom))
                for ang in angles:
                    _collect_from_region(tile, left / w, top / h, right / w, bottom / h, ang)

    return {
        "words": _dedupe_words(all_words),
        "orientation": orientation,
        "backend": chosen,
    }


def ocr_document_page(
    image: Image.Image,
    *,
    is_parts_list: bool = False,
    backend: Optional[str] = None,
) -> dict:
    """Run local OCR on a text/parts-list/specs/adjustment page and reconstruct markdown."""
    chosen = active_ocr_backend(backend)
    if not chosen:
        return {"words": [], "lines": [], "markdown": "", "orientation": 0, "backend": None}

    cleaned = _prepare_for_ocr(image)
    # Parts lists use technical=True to prevent spellcheck from corrupting part numbers/designators
    lines = recognize_text(cleaned, technical=is_parts_list, word_level=False, backend=chosen)
    words_raw = recognize_text(cleaned, technical=is_parts_list, word_level=True, backend=chosen)

    words = [
        {
            "text": item["text"],
            "bbox": item["bbox"],
            "visible": False,
            "source": "local-ocr",
            "confidence": item["confidence"],
        }
        for item in words_raw
        if item["confidence"] >= 0.2
    ]
    markdown = ocr_lines_to_markdown(lines, is_parts_list=is_parts_list)
    return {
        "words": words,
        "lines": lines,
        "markdown": markdown,
        "orientation": 0,
        "backend": chosen,
    }


# ---------------------------------------------------------------------------
# Multi-column & table layout reconstruction from OCR lines
# ---------------------------------------------------------------------------

def _detect_column_split(lines: list[dict]) -> Optional[float]:
    """Detect a 2-column gutter x-coordinate in [0.40, 0.60] if the page is 2-column."""
    if len(lines) < 10:
        return None

    # Ignore wide title/footer lines spanning >55% of page width
    body = [ln for ln in lines if (ln["bbox"][2] - ln["bbox"][0]) < 0.50]
    if len(body) < 8:
        return None

    best_x = None
    best_score = -1.0
    for step in range(42, 60):
        split_x = step / 100.0
        left_count = sum(1 for ln in body if ln["bbox"][2] <= split_x + 0.01)
        right_count = sum(1 for ln in body if ln["bbox"][0] >= split_x - 0.01)
        crossing = len(body) - left_count - right_count
        if left_count >= 4 and right_count >= 4 and crossing <= max(2, int(len(body) * 0.08)):
            balance = min(left_count, right_count) / max(left_count, right_count)
            score = (left_count + right_count) - crossing * 3 + balance * 5
            if score > best_score:
                best_score = score
                best_x = split_x
    return best_x


def _group_lines_into_rows(lines: list[dict], y_tol: float = 0.008) -> list[list[dict]]:
    """Group OCR line boxes with similar vertical midpoints into horizontal rows."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: ((ln["bbox"][1] + ln["bbox"][3]) / 2.0, ln["bbox"][0]))
    rows: list[list[dict]] = []
    for item in ordered:
        ymid = (item["bbox"][1] + item["bbox"][3]) / 2.0
        item_h = max(item["bbox"][3] - item["bbox"][1], 0.005)
        tol = max(y_tol, item_h * 0.55)
        if rows:
            prev_mid = sum((it["bbox"][1] + it["bbox"][3]) / 2.0 for it in rows[-1]) / len(rows[-1])
            if abs(ymid - prev_mid) <= tol:
                rows[-1].append(item)
                continue
        rows.append([item])
    for row in rows:
        row.sort(key=lambda it: it["bbox"][0])
    return rows


def _format_column_block(lines: list[dict], is_parts_list: bool = False) -> str:
    """Format a single column of OCR lines into clean markdown (with tables for parts lists)."""
    rows = _group_lines_into_rows(lines)
    if not rows:
        return ""

    if not is_parts_list:
        out_lines = []
        for row in rows:
            joined = "  ".join(it["text"] for it in row)
            out_lines.append(joined)
        return "\n".join(out_lines)

    # For parts lists, reconstruct tabular rows cleanly
    output: list[str] = []
    table_rows: list[list[str]] = []

    def _flush_table():
        if not table_rows:
            return
        max_cols = max(len(r) for r in table_rows)
        # Keep tables cleanly aligned to 3-4 columns
        target_cols = min(max(max_cols, 2), 4)
        headers = ["Designator", "Description / Value", "Part No.", "Notes"][:target_cols]
        output.append("")
        output.append("| " + " | ".join(headers) + " |")
        output.append("| " + " | ".join(["---"] * target_cols) + " |")
        for r in table_rows:
            if len(r) < target_cols:
                r = r + [""] * (target_cols - len(r))
            elif len(r) > target_cols:
                r = r[: target_cols - 1] + [" ".join(r[target_cols - 1:])]
            safe = [cell.replace("|", "\\|").strip() for cell in r]
            output.append("| " + " | ".join(safe) + " |")
        output.append("")
        table_rows.clear()

    for row in rows:
        texts = [it["text"].strip() for it in row if it["text"].strip()]
        if not texts:
            continue
        first = texts[0]
        # Skip repeated table header bars like "Symbol | Description | Part No."
        row_lower = " ".join(texts).lower()
        if re.search(r"\b(symbol|ref\.?\s*no|designator)\b", row_lower) and re.search(
            r"\b(description|part\s*no|value|remarks)\b", row_lower
        ):
            _flush_table()
            continue

        # Detect a parts-list row: starts with a component designator (or multi-column row inside an active table)
        first_token = first.split()[0] if first.split() else ""
        if is_valid_designator(first_token):
            # If the first cell merged "R1 Metal oxide", split designator cleanly
            if len(first.split()) > 1 and len(texts) < 3:
                parts_split = first.split(None, 1)
                cells = [parts_split[0], parts_split[1]] + texts[1:]
            else:
                cells = texts
            table_rows.append(cells)
        elif table_rows and len(texts) >= 2 and not first.isupper():
            # Continuation / un-numbered item inside an open parts table (e.g. "Heat sink | ANH-117")
            table_rows.append([""] + texts)
        else:
            _flush_table()
            heading = " ".join(texts)
            if heading.isupper() and 3 <= len(heading) <= 50 and len(texts) <= 3:
                output.append("\n### {}\n".format(heading.title()))
            else:
                output.append(heading)

    _flush_table()
    return "\n".join(output).strip()


def ocr_lines_to_markdown(lines: list[dict], is_parts_list: bool = False) -> str:
    """Convert positioned OCR lines into reading-order Markdown, preserving 2-column layouts."""
    filtered = [ln for ln in lines if ln.get("confidence", 1.0) >= 0.25 and ln.get("text", "").strip()]
    if not filtered:
        return ""

    split_x = _detect_column_split(filtered)
    if split_x is None:
        return _format_column_block(filtered, is_parts_list=is_parts_list)

    # Partition into full-width headers/footers vs left column vs right column
    top_band: list[dict] = []
    left_col: list[dict] = []
    right_col: list[dict] = []
    bottom_band: list[dict] = []

    col_y_candidates = [
        ln["bbox"][1]
        for ln in filtered
        if ln["bbox"][2] <= split_x + 0.01 or ln["bbox"][0] >= split_x - 0.01
    ]
    min_col_y = min(col_y_candidates) if col_y_candidates else 0.0
    max_col_y = max(
        ln["bbox"][3]
        for ln in filtered
        if ln["bbox"][2] <= split_x + 0.01 or ln["bbox"][0] >= split_x - 0.01
    ) if col_y_candidates else 1.0

    for ln in filtered:
        x0, y0, x1, y1 = ln["bbox"]
        spans_center = x0 < split_x - 0.01 and x1 > split_x + 0.01
        if spans_center:
            if y0 <= min_col_y + 0.06:
                top_band.append(ln)
            elif y1 >= max_col_y - 0.06:
                bottom_band.append(ln)
            else:
                left_col.append(ln)
        elif x1 <= split_x + 0.01:
            left_col.append(ln)
        else:
            right_col.append(ln)

    parts = []
    if top_band:
        parts.append(_format_column_block(top_band, is_parts_list=False))
    if left_col:
        parts.append(_format_column_block(left_col, is_parts_list=is_parts_list))
    if right_col:
        parts.append(_format_column_block(right_col, is_parts_list=is_parts_list))
    if bottom_band:
        parts.append(_format_column_block(bottom_band, is_parts_list=False))
    return "\n\n".join(p for p in parts if p).strip()
