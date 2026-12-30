"""MCP server for service manual extraction, search, and schematic reading.

Tools:
  - extract_manual: Convert a local PDF to structured markdown + high-res images + local OCR
  - list_manuals: List extracted manuals (with board/page/OCR summary)
  - list_downloads: List downloaded PDFs in the Schematics directory
  - search_service_manual: Search web + Internet Archive for a service manual PDF
  - download_service_manual: Download a manual PDF from a direct URL
  - read_index: Read a manual's _index.md (TOC, metadata, cross-reference, semiconductors)
  - read_section: Read a section's markdown + inline schematic images
  - search_manual: Full-text + designator + semiconductor search across markdown and OCR
  - get_parts_list: Retrieve extracted parts list tables for a board assembly
  - get_schematic: Get schematic images + parts list (with optional zoom/enhance/auto-rotate)
  - locate_component: Pinpoint a designator on schematics and return zoomed upright crops (zero API cost)
  - ic_pinout: IC pin connections + reference voltage/waveform table crops by designator or part number
  - analyze_schematic: Use Claude vision to interpret a schematic page or foldout spread
  - cross_check_schematic: Compare schematic vs parts list with local OCR + targeted vision crops
  - generate_netlist: Trace connections on a schematic and produce a validated SPICE netlist
  - construct_schematic_from_photos: Reconstruct a schematic, BOM, and SPICE netlist from both-sides multi-angle PCB photos alone
  - mouser_search: Search Mouser Electronics API for live part numbers, pricing, stock, MOQ, and datasheets
  - mouser_order: Verify a parts list against Mouser API, build an import-ready BOM CSV, and optionally populate a Mouser Cart
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse

import anthropic
try:
    import httpx2 as httpx
except ImportError:
    import httpx  # type: ignore

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore

from mcp.types import ImageContent, TextContent
from PIL import Image as PILImage

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCHEMATICS_DIR = Path(
    os.environ.get(
        "SERVICE_MANUAL_DIR",
        "/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics",
    )
)
MANUALS_DIR = SCHEMATICS_DIR
CONVERT_SCRIPT = Path(__file__).resolve().parent.parent / "convert.py"

sys.path.insert(0, str(CONVERT_SCRIPT.parent))
import mouser_client
import ocr_engine
from schematic_imaging import (
    BOARD_PHOTO_EXTENSIONS,
    add_coordinate_grid,
    align_bottom_photo,
    create_alignment_comparison,
    create_quadrant_comparison,
    crop_aligned_quadrants,
    detect_content_bbox,
    encode_board_photo_for_vision,
    encode_image_for_vision,
    enhance_pcb_copper,
    load_board_photo,
    map_bbox_from_rotated,
    map_bbox_to_rotated,
    normalize_flip_axis,
    preprocess_image,
    preprocessing_enabled,
    rotate_image_cw,
)
from schematic_renderer import (
    rasterize_schematic_svg,
    render_schematic_svg,
)

mcp = _MCPServer("service-manual-reader")

_DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
}

_SEARCH_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_TRUSTED_MANUAL_DOMAINS = (
    "elektrotanya.com",
    "hifiengine.com",
    "manualslib.com",
    "audioservicemanuals.com",
    "archive.org",
    "akdatabase.com",
    "vintagehifi.nl",
    "freeservicemanuals.info",
    "eserviceinfo.com",
    "manualsbase.com",
)

_MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024  # 200MB cap for safety

_NAMED_REGIONS = {
    "top-left": (0.0, 0.0, 0.55, 0.55),
    "top-right": (0.45, 0.0, 1.0, 0.55),
    "bottom-left": (0.0, 0.45, 0.55, 1.0),
    "bottom-right": (0.45, 0.45, 1.0, 1.0),
    "top": (0.0, 0.0, 1.0, 0.55),
    "bottom": (0.0, 0.45, 1.0, 1.0),
    "left": (0.0, 0.0, 0.55, 1.0),
    "right": (0.45, 0.0, 1.0, 1.0),
    "center": (0.2, 0.2, 0.8, 0.8),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image_content(data: str, mime_type: str) -> ImageContent:
    """Construct MCP ImageContent compatible with both MCP v2 (mime_type) and v1 (mimeType)."""
    try:
        return ImageContent(type="image", data=data, mime_type=mime_type)
    except TypeError:
        return ImageContent(type="image", data=data, mimeType=mime_type)  # type: ignore[call-arg]


def _load_manifest(manual_dir: Path) -> dict | None:
    manifest_path = manual_dir / "_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _find_manual_dir(manual_name: str) -> Path | None:
    """Resolve a manual name to its extracted directory, with fuzzy matching."""
    if not MANUALS_DIR.exists():
        return None

    exact = MANUALS_DIR / manual_name
    if exact.is_dir():
        return exact

    lower = manual_name.lower().strip()
    slug = re.sub(r"[\s_]+", "-", lower)
    tokens = [t for t in re.split(r"[^a-z0-9]+", lower) if t]

    candidates = [d for d in sorted(MANUALS_DIR.iterdir()) if d.is_dir()]
    # Prefer extracted directories that contain _index.md or *.md
    extracted = [d for d in candidates if (d / "_index.md").exists() or any(d.glob("*.md"))]
    search_order = extracted + [d for d in candidates if d not in extracted]

    for d in search_order:
        d_low = d.name.lower()
        if d_low == lower or d_low == slug:
            return d
    for d in search_order:
        d_low = d.name.lower()
        if slug in d_low or lower in d_low:
            return d
    if tokens:
        for d in search_order:
            d_low = d.name.lower()
            if all(tok in d_low for tok in tokens):
                return d
    return None


def _sidecar_metadata(img_path: Path) -> dict:
    try:
        meta = json.loads(img_path.with_suffix(".text.json").read_text(encoding="utf-8"))
        if meta.get("version") != 1:
            return {}
        if meta.get("image_sha256") != hashlib.sha256(img_path.read_bytes()).hexdigest():
            return {}
        return meta
    except (OSError, ValueError, AttributeError):
        return {}


def _image_orientation(img_path: Path) -> int:
    meta = _sidecar_metadata(img_path)
    deg = meta.get("orientation", 0)
    return int(deg) % 360 if isinstance(deg, (int, float)) and int(deg) % 90 == 0 else 0


def _parse_region(region: str) -> tuple[float, float, float, float] | None:
    """Parse a named region ('top-left', 'center') or 'x0,y0,x1,y1' normalized coordinates."""
    r = region.strip().lower()
    if not r:
        return None
    if r in _NAMED_REGIONS:
        return _NAMED_REGIONS[r]
    parts = [p.strip() for p in r.split(",")]
    if len(parts) == 4:
        try:
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(p))) for p in parts]
            if x1 > x0 and y1 > y0:
                return (x0, y0, x1, y1)
        except ValueError:
            pass
    return None


def _encode_image(
    path: Path,
    max_bytes: int = 700_000,
    *,
    enhance: bool = False,
    auto_rotate: bool = False,
    crop_box: tuple[float, float, float, float] | None = None,
) -> ImageContent:
    """Read an image, optionally crop/rotate/enhance, and compress to fit within max_bytes."""
    with PILImage.open(path) as source:
        img = source.copy()

    if crop_box is not None:
        w, h = img.size
        x0, y0, x1, y1 = crop_box
        left = max(0, min(w - 1, int(round(x0 * w))))
        top = max(0, min(h - 1, int(round(y0 * h))))
        right = max(left + 1, min(w, int(round(x1 * w))))
        bottom = max(top + 1, min(h, int(round(y1 * h))))
        img = img.crop((left, top, right, bottom))

    if auto_rotate:
        deg = _image_orientation(path)
        if deg:
            img = rotate_image_cw(img, deg)

    if enhance:
        img = preprocess_image(img)

    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")

    max_raw = int(max_bytes / 1.34)

    # Prefer lossless PNG for zoomed crops when it fits in budget (zero JPEG ringing on text!)
    if crop_box is not None:
        cropped_img = img
        if max(cropped_img.size) > 1800:
            ratio = 1800 / max(cropped_img.size)
            cropped_img = cropped_img.resize(
                (max(1, int(cropped_img.width * ratio)), max(1, int(cropped_img.height * ratio))),
                PILImage.Resampling.LANCZOS,
            )
        buf = BytesIO()
        cropped_img.save(buf, format="PNG", optimize=True)
        if buf.tell() <= max_raw:
            data = base64.standard_b64encode(buf.getvalue()).decode("ascii")
            return _make_image_content(data, "image/png")

    for max_dim in [1600, 1200, 900, 600]:
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            resized = img.resize(
                (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                PILImage.Resampling.LANCZOS,
            )
        else:
            resized = img

        buf = BytesIO()
        resized.save(buf, format="JPEG", quality=84, optimize=True)
        if buf.tell() <= max_raw:
            data = base64.standard_b64encode(buf.getvalue()).decode("ascii")
            return _make_image_content(data, "image/jpeg")

    ratio = 400 / max(img.size)
    resized = img.resize(
        (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
        PILImage.Resampling.LANCZOS,
    )
    buf = BytesIO()
    resized.save(buf, format="JPEG", quality=65, optimize=True)
    data = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    return _make_image_content(data, "image/jpeg")


def _find_section_file(manual_dir: Path, section: str) -> Path | None:
    """Find a section file by number (e.g. '37') or title substring."""
    section = section.strip()

    if section.isdigit():
        prefix = "{:02d}-".format(int(section))
        for f in manual_dir.glob("{}*.md".format(prefix)):
            return f

    lower = section.lower().replace(" ", "-")
    for f in sorted(manual_dir.glob("*.md")):
        if f.name == "_index.md":
            continue
        if lower in f.name.lower():
            return f

    # Also match against markdown headings inside files
    for f in sorted(manual_dir.glob("*.md")):
        if f.name == "_index.md":
            continue
        first_line = f.read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
        if first_line and section.lower() in first_line[0].lower():
            return f

    return None


def _extract_image_refs(md_text: str) -> list[str]:
    """Extract image filenames from markdown ![alt](filename.png) references."""
    return re.findall(r"!\[[^\]]*\]\(([^)]+\.png)\)", md_text)


def _board_matches_section(board_id: str, section_file: Path, text: str) -> bool:
    """Match a board ID or schematic section name accurately without substring collisions."""
    bid = board_id.upper().strip()
    if not bid:
        return False
    if bid in {"ALL", "MAIN"}:
        return True
    # 1. Explicit board tag written by convert.py: **Board:** `AWH-046`
    tag_match = re.search(r"\*\*Board:\*\*\s*`([^`]+)`", text, re.IGNORECASE)
    if tag_match and tag_match.group(1).upper().strip() == bid:
        return True
    # 2. Word-boundary match in section title (first line) or filename
    first_line = (text.splitlines()[0] if text else "").upper()
    boundary_pat = re.compile(r"(?<![A-Z0-9])" + re.escape(bid) + r"(?![A-Z0-9])")
    if boundary_pat.search(first_line) or boundary_pat.search(section_file.stem.upper()):
        return True
    # 3. Word-boundary match in body text
    return boundary_pat.search(text.upper()) is not None


def _collect_board_sections(manual_dir: Path, board_id: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Return (schematic_sections, parts_list_sections) for a board or schematic name."""
    bid = board_id.upper().strip()
    schematic_files: list[tuple[Path, str]] = []
    parts_list_files: list[tuple[Path, str]] = []

    # Check manifest first for exact board assembly mapping
    manifest = _load_manifest(manual_dir)
    if manifest and bid not in {"ALL", "MAIN"}:
        assemblies = manifest.get("assemblies", {})
        matched_key = next((k for k in assemblies if k.upper() == bid), None)
        if matched_key:
            for entry in assemblies[matched_key]:
                p = manual_dir / entry["file"]
                if not p.exists():
                    continue
                txt = p.read_text(encoding="utf-8")
                if entry.get("type") == "parts-list" or re.search(r"parts.list", p.name, re.IGNORECASE):
                    parts_list_files.append((p, txt))
                else:
                    schematic_files.append((p, txt))
            if schematic_files or parts_list_files:
                return schematic_files, parts_list_files

    # Scan markdown section files
    for f in sorted(manual_dir.glob("*.md")):
        if f.name == "_index.md":
            continue
        text = f.read_text(encoding="utf-8")
        is_parts = bool(re.search(r"parts.list", f.name, re.IGNORECASE)) or "`parts-list`" in text[:250]
        is_schem = bool(re.search(r"schematic|block.diagram|circuit.board|wiring", f.name, re.IGNORECASE)) or "`schematic`" in text[:250]

        if bid in {"ALL", "MAIN"}:
            if is_parts:
                parts_list_files.append((f, text))
            elif is_schem:
                schematic_files.append((f, text))
            continue

        if not _board_matches_section(bid, f, text):
            continue
        if is_parts:
            parts_list_files.append((f, text))
        else:
            schematic_files.append((f, text))

    return schematic_files, parts_list_files


def _resolve_schematic_image(manual_name: str, board_id: str, page: int) -> tuple[Path | None, str]:
    """Resolve a schematic image path from manual_name, board_id, and page number."""
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return None, "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    schematic_files, parts_list_files = _collect_board_sections(manual_dir, board_id)

    all_images = []
    for f, text in schematic_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("schematic", img_name, img_path))
    for f, text in parts_list_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("parts-list", img_name, img_path))

    if not all_images:
        return None, "No images found for board assembly '{}'. Check the board ID in read_index (or pass board_id='ALL').".format(board_id)

    if page < 1 or page > len(all_images):
        listing = "Available images for {} ({} total):\n".format(board_id, len(all_images))
        for i, (kind, name, _) in enumerate(all_images, 1):
            listing += "  page={}: {} ({})\n".format(i, name, kind)
        return None, "Page {} out of range (1-{}).\n\n{}".format(page, len(all_images), listing)

    _, _, img_path = all_images[page - 1]
    return img_path, ""


def _safe_filename(board_id: str) -> str:
    """Convert a board ID to a filesystem-safe filename (no extension)."""
    safe = board_id
    for ch in "/:\\ ":
        safe = safe.replace(ch, "-")
    while "--" in safe:
        safe = safe.replace("--", "-")
    safe = safe.strip("-")
    return safe if safe else "unknown"


def _sanitize_name(text: str) -> str:
    """Make user/input-derived strings safe for folder/file names (blocks path traversal)."""
    cleaned = text.strip().replace("..", "-")
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" .")


def _guess_download_filename(
    url: str, brand: str, model: str, filename: str, content_disposition: str = "",
) -> str:
    """Choose a safe PDF filename for a downloaded manual."""
    if filename.strip():
        base = _sanitize_name(filename)
    else:
        cd_match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', content_disposition, re.IGNORECASE)
        cd_name = unquote(cd_match.group(1)).strip() if cd_match else ""
        path_name = Path(unquote(urlparse(url).path)).name
        if cd_name.lower().endswith(".pdf"):
            base = _sanitize_name(cd_name)
        elif path_name.lower().endswith(".pdf"):
            base = _sanitize_name(path_name)
        elif brand.strip() or model.strip():
            base = _sanitize_name("{} {} Service Manual.pdf".format(brand.strip(), model.strip()))
        else:
            base = "service-manual.pdf"

    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base


def _load_circuit_json(manual_dir: Path, board_id: str) -> dict | None:
    """Load _circuits/<board_id>.json if it exists."""
    circuits_dir = manual_dir / "_circuits"
    if not circuits_dir.is_dir():
        return None
    safe = _safe_filename(board_id.upper())
    target = circuits_dir / "{}.json".format(safe)
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    for f in circuits_dir.glob("*.json"):
        if f.stem.upper() == board_id.upper() or f.stem.upper() == safe.upper():
            return json.loads(f.read_text(encoding="utf-8"))
    return None


def _build_theory_context(circuit_data: dict) -> str:
    """Format circuit JSON into a concise text block for the vision prompt."""
    lines = []

    components = circuit_data.get("components", [])
    if components:
        lines.append("COMPONENTS ({}):".format(len(components)))
        for c in components:
            pins = ", ".join(p["id"] for p in c.get("pins", []))
            value = " {}".format(c["value"]) if c.get("value") else ""
            desc = " ({})".format(c["description"]) if c.get("description") else ""
            lines.append("  {}: {}{}{}  [pins: {}]".format(
                c["designator"], c.get("type", "unknown"), value, desc, pins,
            ))

    blocks = circuit_data.get("functionalBlocks", [])
    if blocks:
        lines.append("")
        lines.append("FUNCTIONAL BLOCKS:")
        for b in blocks:
            ids = ", ".join(b.get("componentIDs", []))
            lines.append("  {}: {}".format(b["name"], ids))
            if b.get("description"):
                lines.append("    -> {}".format(b["description"]))

    if circuit_data.get("description"):
        lines.append("")
        lines.append("CIRCUIT DESCRIPTION: {}".format(circuit_data["description"]))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Manual Management & Reading Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def extract_manual(pdf_path: str, run_ocr: bool = True, vision_sections: bool = False) -> str:
    """Extract a PDF service manual into structured markdown, high-res PNG schematics, and OCR indices.

    Converts the PDF into section-based markdown files with embedded PNG schematics,
    local OCR text/tables on scanned pages, positioned word sidecars (.text.json),
    an indexed table of contents with semiconductor cross-references (_index.md),
    and a machine-readable _manifest.json.

    Args:
        pdf_path: Absolute path to the PDF file on disk.
        run_ocr: Run local offline OCR on scanned pages (default True).
        vision_sections: Use Claude vision API instead of offline OCR for scanned section splitting.
    """
    pdf = Path(pdf_path).expanduser().resolve()
    if not pdf.exists():
        return "Error: File not found: {}".format(pdf)
    if pdf.suffix.lower() != ".pdf":
        return "Error: Not a PDF file: {}".format(pdf)

    MANUALS_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(CONVERT_SCRIPT), str(pdf), "--output-dir", str(MANUALS_DIR)]
    if not run_ocr:
        cmd.append("--no-ocr")
    if vision_sections:
        cmd.append("--vision-sections")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            return "Extraction failed:\n{}".format(result.stderr or result.stdout)
        return result.stdout
    except subprocess.TimeoutExpired:
        return "Error: Extraction timed out after 10 minutes."


def _slugify_name(text: str) -> str:
    """Same slug rule convert.py uses for output folder names."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text.strip("-")[:80]


def _manual_freshness(manual_dir: Path, manifest: dict | None) -> str:
    """Return '' for a current extraction, else a short reason to re-extract."""
    if manifest is None:
        return "no _manifest.json"
    if "ocr_backend" not in manifest.get("stats", {}):
        return "pre-OCR extraction"
    if not any(manual_dir.glob("*.text.json")):
        return "no word sidecars"
    return ""


@mcp.tool()
def list_manuals() -> str:
    """List extracted service manuals, downloaded PDFs awaiting extraction, and stale extractions.

    Extracted manuals show page/board/OCR metadata and their _index.md paths. Manuals
    extracted before local OCR and word sidecars are flagged "re-extract recommended",
    since search_manual and locate_component depend on those sidecars. Download folders
    (one per <Brand Model>) are listed separately, and a PDF whose extraction already
    exists is not reported as pending.
    """
    if not MANUALS_DIR.exists():
        return "No manuals directory found. Extract a manual first."

    current: list[str] = []
    stale: list[str] = []
    extracted_slugs: set[str] = set()
    download_dirs: list[Path] = []
    for d in sorted(MANUALS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        index = d / "_index.md"
        if index.exists():
            extracted_slugs.add(d.name.lower())
            manifest = _load_manifest(d)
            if manifest:
                stats = manifest.get("stats", {})
                boards = len(manifest.get("assemblies", {}))
                line = "- {} ({} pages, {} boards, ocr={}) → {}".format(
                    d.name, stats.get("total", "?"), boards, stats.get("ocr_backend") or "none", index,
                )
            else:
                line = "- {} → {}".format(d.name, index)
            reason = _manual_freshness(d, manifest)
            (stale if reason else current).append(line + ("  [re-extract recommended: {}]".format(reason) if reason else ""))
        else:
            download_dirs.append(d)

    pending: list[str] = []
    downloaded: list[str] = []
    for d in download_dirs:
        pdfs = sorted(d.glob("*.pdf"))
        if not pdfs:
            continue
        waiting = [p for p in pdfs if _slugify_name(p.stem) not in extracted_slugs]
        if waiting:
            pending.append("- {}/ ({})".format(d.name, ", ".join(p.name for p in waiting)))
        else:
            downloaded.append(d.name)

    if not (current or stale or pending or downloaded):
        return "No manuals found in {}".format(MANUALS_DIR)

    parts: list[str] = []
    if current:
        parts.append("Extracted manuals ({}):\n{}".format(len(current), "\n".join(current)))
    if stale:
        parts.append("\nOlder extractions — re-extract to enable search_manual/locate_component ({}):\n{}".format(
            len(stale), "\n".join(stale)))
    if pending:
        parts.append("\nDownloaded PDFs not yet extracted ({}):\n{}".format(len(pending), "\n".join(pending)))
    if downloaded:
        parts.append("\nDownload folders, already extracted ({}): {}".format(len(downloaded), ", ".join(downloaded)))
    return "\n".join(parts)


@mcp.tool()
def download_service_manual(
    url: str,
    brand: str = "",
    model: str = "",
    filename: str = "",
    folder_name: str = "",
) -> str:
    """Download a service manual PDF from a direct URL.

    Saves the file to Schematics/<Brand Model>/ (or Schematics/<folder_name>/)
    and verifies that the downloaded content has PDF magic bytes before keeping it.

    Args:
        url: Direct URL to a PDF file.
        brand: Manufacturer name (used for folder and default filename).
        model: Model number (used for folder and default filename).
        filename: Optional explicit output filename.
        folder_name: Optional override for target folder under Schematics/.
    """
    if not re.match(r"^https?://", url.strip(), re.IGNORECASE):
        return "Error: URL must start with http:// or https://"

    if not folder_name.strip() and (not brand.strip() or not model.strip()):
        return "Error: Both brand and model are required (or specify folder_name). Folder format is '<Brand> <Model>'."

    SCHEMATICS_DIR.mkdir(parents=True, exist_ok=True)

    resolved_folder = _sanitize_name(folder_name.strip() or "{} {}".format(brand.strip(), model.strip()))
    if not resolved_folder:
        return "Error: Invalid folder name."
    target_folder = SCHEMATICS_DIR / resolved_folder
    target_folder.mkdir(parents=True, exist_ok=True)

    total = 0
    dest: Path | None = None
    try:
        with httpx.Client(follow_redirects=True, timeout=60.0, headers=_DOWNLOAD_HEADERS) as client:
            with client.stream("GET", url) as response:
                if response.status_code >= 400:
                    return "Download failed: HTTP {}".format(response.status_code)

                content_type = response.headers.get("Content-Type", "")
                content_disp = response.headers.get("Content-Disposition", "")
                output_name = _guess_download_filename(url, brand, model, filename, content_disp)
                dest = target_folder / output_name

                if dest.exists():
                    return "Already exists, not overwriting: {}".format(dest)

                first_chunk = b""
                stream = response.iter_bytes(chunk_size=262_144)
                for chunk in stream:
                    first_chunk = chunk
                    break

                if not first_chunk:
                    return "Download failed: empty response body"

                if b"%PDF" not in first_chunk[:1024]:
                    return (
                        "Not a PDF (Content-Type: {}). The URL may be a landing page "
                        "rather than a direct PDF link."
                    ).format(content_type or "unknown")

                with open(dest, "wb") as f:
                    f.write(first_chunk)
                    total += len(first_chunk)

                    for chunk in stream:
                        total += len(chunk)
                        if total > _MAX_DOWNLOAD_BYTES:
                            f.close()
                            dest.unlink(missing_ok=True)
                            return "Aborted: file exceeded {} MB cap.".format(_MAX_DOWNLOAD_BYTES // 1024 // 1024)
                        f.write(chunk)
    except Exception as exc:
        if dest is not None:
            dest.unlink(missing_ok=True)
        return "Download failed: {}: {}".format(type(exc).__name__, exc)

    size_mb = total / 1024 / 1024
    return (
        "Saved {:.1f} MB to {}\n"
        "Next step: run extract_manual(pdf_path='{}')"
    ).format(size_mb, dest, dest)


@mcp.tool()
def list_downloads() -> str:
    """List downloaded service manual PDFs in the Schematics directory."""
    if not SCHEMATICS_DIR.exists():
        return "Schematics directory not found yet. Use download_service_manual first."

    pdfs = sorted(SCHEMATICS_DIR.glob("**/*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pdfs:
        return "No downloaded PDFs found in {}".format(SCHEMATICS_DIR)

    lines = ["Downloaded PDFs:"]
    for p in pdfs:
        stat = p.stat()
        size_mb = stat.st_size / 1024 / 1024
        modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        try:
            rel = p.relative_to(SCHEMATICS_DIR)
        except ValueError:
            rel = p
        lines.append("- {} ({:.1f} MB, modified {})".format(rel, size_mb, modified))

    return "\n".join(lines)


@mcp.tool()
def read_index(manual_name: str) -> str:
    """Read the full _index.md for a manual — TOC, metadata, board assemblies, and semiconductor index.

    Args:
        manual_name: Manual directory name (e.g. 'sx-750-service-manual').
                     Partial matches and spaces are accepted.
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    index = manual_dir / "_index.md"
    if not index.exists():
        return "No _index.md found in {}".format(manual_dir)

    return index.read_text(encoding="utf-8")


@mcp.tool()
def read_section(manual_name: str, section: str, text_only: bool = False) -> list:
    """Read a section's markdown text and optionally return associated schematic/diagram images.

    When text_only=True, returns just the markdown text (fast, no size limit issues).
    When text_only=False, images are compressed and included inline.

    Args:
        manual_name: Manual directory name (e.g. 'sx-750-service-manual').
        section: Section number (e.g. '37') or title substring
                 (e.g. 'power amplifier assembly', 'adjustments').
        text_only: If True, return only the markdown text without images.
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return [TextContent(
            type="text",
            text="Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name),
        )]

    section_file = _find_section_file(manual_dir, section)
    if not section_file:
        return [TextContent(
            type="text",
            text="Section '{}' not found in {}. Use read_index to see available sections.".format(
                section, manual_dir.name,
            ),
        )]

    md_text = section_file.read_text(encoding="utf-8")
    image_refs = _extract_image_refs(md_text)

    if text_only:
        note = "\n\n---\n{} image(s) not shown (text_only=True). Set text_only=False to include images.".format(
            len(image_refs),
        ) if image_refs else ""
        return [TextContent(type="text", text=md_text + note)]

    result: list = [TextContent(type="text", text=md_text)]

    text_size = len(md_text.encode("utf-8"))
    remaining = 950_000 - text_size
    num_images = sum(1 for img in image_refs if (manual_dir / img).exists())
    per_image = max(remaining // max(num_images, 1), 80_000)

    for img_name in image_refs:
        img_path = manual_dir / img_name
        if img_path.exists():
            result.append(_encode_image(img_path, max_bytes=per_image, auto_rotate=True))

    return result


@mcp.tool()
def search_manual(manual_name: str, query: str, max_results: int = 20) -> str:
    """Search across all extracted markdown sections and OCR/PDF text sidecars in a manual.

    Finds component designators (e.g. 'Q5', 'R19', 'IC201'), semiconductor part numbers
    (e.g. '2SA798', 'AN6680', 'STV4H'), adjustment steps ('bias', 'idle current'),
    voltages, and board IDs.

    Args:
        manual_name: Manual directory name (partial matches accepted).
        query: Search term or component designator (case-insensitive).
        max_results: Maximum matches to return (default 20).
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    q = query.strip()
    if not q:
        return "Error: Search query cannot be empty."

    # Use word boundaries for short designator-like queries so 'Q1' doesn't match 'Q101'
    is_short_code = bool(re.fullmatch(r"[A-Za-z]{1,4}\d{1,4}[A-Za-z]?", q))
    if is_short_code:
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    else:
        pattern = re.compile(re.escape(q), re.IGNORECASE)

    hits: list[str] = []

    # 1. Search extracted markdown files (tables, prose, headers)
    for md_file in sorted(manual_dir.glob("*.md")):
        if md_file.name == "_index.md":
            continue
        lines = md_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        title = lines[0].lstrip("# ").strip() if lines else md_file.stem
        current_page = ""
        matched_lines = []
        for line in lines[1:]:
            page_m = re.match(r"^\*Page (\d+)\*$", line.strip())
            if page_m:
                current_page = page_m.group(1)
                continue
            if line.strip().startswith("!["):
                continue
            if pattern.search(line):
                prefix = "p.{}: ".format(current_page) if current_page else ""
                matched_lines.append("  - {}{}".format(prefix, line.strip()[:160]))
        if matched_lines:
            hits.append("### {} (`{}`)\n{}".format(title, md_file.name, "\n".join(matched_lines[:6])))
            if len(hits) >= max_results:
                break

    # 2. Search positioned word sidecars (.text.json) for schematic/diagram hits not in markdown
    sidecar_hits: list[str] = []
    for sidecar in sorted(manual_dir.glob("*.text.json")):
        if len(hits) + len(sidecar_hits) >= max_results:
            break
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        words = meta.get("words", [])
        matches = [w for w in words if pattern.search(w.get("text", ""))]
        if matches:
            img_name = sidecar.name.replace(".text.json", ".png")
            page_num = meta.get("page", "?")
            boxes = ", ".join(
                "{} @ ({:.2f},{:.2f})".format(w["text"], w["bbox"][0], w["bbox"][1])
                for w in matches[:4]
            )
            sidecar_hits.append("- `{}` (page {}): {}".format(img_name, page_num, boxes))

    if not hits and not sidecar_hits:
        return "No matches for '{}' in '{}'.".format(query, manual_dir.name)

    out = ["# Search Results for `{}` in `{}`\n".format(query, manual_dir.name)]
    if hits:
        out.append("## Markdown Matches\n")
        out.append("\n\n".join(hits))
    if sidecar_hits:
        out.append("\n## Positioned Schematic / Page OCR Matches\n")
        out.append("\n".join(sidecar_hits))
        if is_short_code:
            out.append("\nTip: Call `locate_component(manual_name='{}', designator='{}')` for high-res zoomed crops.".format(
                manual_dir.name, q.upper(),
            ))
    return "\n".join(out)


@mcp.tool()
def get_parts_list(manual_name: str, board_id: str = "") -> str:
    """Return extracted parts list tables and semiconductor info for a board assembly (or entire manual).

    Args:
        manual_name: Manual directory name (partial matches accepted).
        board_id: Optional board assembly ID (e.g. 'AWH-046', 'P800'). Omit to list all parts lists.
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    if board_id.strip():
        _, parts_files = _collect_board_sections(manual_dir, board_id)
    else:
        parts_files = []
        for f in sorted(manual_dir.glob("*.md")):
            if f.name == "_index.md":
                continue
            txt = f.read_text(encoding="utf-8")
            if re.search(r"parts.list|electrical.parts|miscellaneous.parts", f.name, re.IGNORECASE) or "`parts-list`" in txt[:250]:
                parts_files.append((f, txt))

    if not parts_files:
        return "No parts list sections found for '{}' in '{}'.".format(board_id or "manual", manual_dir.name)

    blocks = []
    for f, txt in parts_files:
        blocks.append("## {} (`{}`)\n\n{}".format(f.stem, f.name, txt))
    return "\n\n---\n\n".join(blocks)


@mcp.tool()
def get_schematic(
    manual_name: str,
    board_id: str,
    page: int = 0,
    enhance: bool = False,
    auto_rotate: bool = True,
    region: str = "",
) -> list:
    """Get schematic images and parts list for a board assembly (or 'ALL' for boardless manuals).

    Without a page number (page=0), returns the markdown text and lists available images.
    With page=N, returns that specific image plus text. Use region='top-left', 'center',
    or 'x0,y0,x1,y1' to return a high-resolution lossless zoom crop.

    Args:
        manual_name: Manual directory name (e.g. 'sx-750-service-manual').
        board_id: Board assembly ID (e.g. 'AWH-046', 'P800') or 'ALL' / section name.
        page: Image page number (1-based). 0 = text only with image listing.
        enhance: Apply scan cleanup (shadow/bleed-through removal & despeckling).
        auto_rotate: Automatically rotate sideways schematics upright using OCR orientation.
        region: Optional zoom region ('top-left', 'top-right', 'bottom-left', 'bottom-right',
                'center', 'top', 'bottom', 'left', 'right', or normalized 'x0,y0,x1,y1').
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return [TextContent(
            type="text",
            text="Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name),
        )]

    schematic_files, parts_list_files = _collect_board_sections(manual_dir, board_id)

    if not schematic_files and not parts_list_files:
        return [TextContent(
            type="text",
            text="No sections found for board assembly '{}'. Check the board ID in read_index (or use board_id='ALL').".format(board_id),
        )]

    all_images = []
    for f, text in schematic_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("schematic", img_name, img_path))

    for f, text in parts_list_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("parts-list", img_name, img_path))

    result: list = []

    for f, text in schematic_files:
        result.append(TextContent(type="text", text="## Schematic: {}\n\n{}".format(f.stem, text)))
    for f, text in parts_list_files:
        result.append(TextContent(type="text", text="## Parts List: {}\n\n{}".format(f.stem, text)))

    if all_images:
        listing = "\n---\n**Available images for {} ({} total):**\n".format(board_id, len(all_images))
        for i, (kind, name, img_p) in enumerate(all_images, 1):
            deg = _image_orientation(img_p)
            rot_note = ", rotated {}° CW when viewed".format(deg) if deg else ""
            listing += "  page={}: {} ({}{})\n".format(i, name, kind, rot_note)
        if page == 0:
            listing += "\nUse page=N to view a specific image (add enhance=True or region='top-left' to zoom)."
        result.append(TextContent(type="text", text=listing))

    if page > 0:
        if page > len(all_images):
            result.append(TextContent(
                type="text",
                text="Page {} not found. Valid range: 1-{}.".format(page, len(all_images)),
            ))
        else:
            _, img_name, img_path = all_images[page - 1]
            crop_box = _parse_region(region) if region else None
            result.append(_encode_image(
                img_path,
                max_bytes=800_000,
                enhance=enhance,
                auto_rotate=auto_rotate,
                crop_box=crop_box,
            ))

    return result


def _designator_references(manual_dir: Path, token_re: re.Pattern) -> tuple[list[str], list[str]]:
    """Return (parts-list table rows, prose lines) in the manual's markdown that mention a designator."""
    parts_rows: list[str] = []
    text_refs: list[str] = []
    seen: set[str] = set()
    for md_file in sorted(manual_dir.glob("*.md")):
        if md_file.name == "_index.md":
            continue
        for line in md_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or not token_re.search(stripped):
                continue
            if stripped.startswith(("![", "<!--", "*Page", "#")):
                continue
            key = re.sub(r"\s+", " ", stripped.lower())
            if key in seen:
                continue
            seen.add(key)
            entry = "- `{}`: {}".format(md_file.name, stripped[:200])
            (parts_rows if "|" in stripped else text_refs).append(entry)
    return parts_rows, text_refs


@mcp.tool()
def locate_component(
    manual_name: str,
    designator: str,
    board_id: str = "",
    padding: float = 0.14,
    enhance: bool = True,
    auto_rotate: bool = True,
    max_crops: int = 3,
) -> list:
    """Locate a component designator on schematics and return zoomed high-res crops directly.

    Uses positioned PDF text and local OCR sidecars (.text.json) — requires NO Anthropic API
    calls. Returns matching parts-list entries plus upright, cleaned close-up image crops
    centered on the component so you can read surrounding values and trace wires directly.

    Args:
        manual_name: Manual directory name (partial matches accepted).
        designator: Component reference designator (e.g. 'Q5', 'R19', 'IC201', 'VR201').
        board_id: Optional board ID to restrict search to one board's schematics.
        padding: Normalized padding around the located component (default 0.14 = 14% of page).
        enhance: Clean shadows/bleed-through/speckles on returned crops (default True).
        auto_rotate: Rotate sideways schematics upright before returning crops (default True).
        max_crops: Maximum zoomed crops to return (default 3).
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return [TextContent(
            type="text",
            text="Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name),
        )]

    target = designator.strip().upper()
    if not target:
        return [TextContent(type="text", text="Error: designator cannot be empty.")]

    pad = max(0.05, min(0.40, float(padding)))
    token_re = re.compile(r"(?<![A-Z0-9])" + re.escape(target) + r"(?![A-Z0-9])", re.IGNORECASE)

    if board_id.strip():
        candidate_images = _board_schematic_images(manual_dir, board_id)
    else:
        candidate_images = sorted(manual_dir.glob("*.png"))

    matches: list[tuple[float, Path, list[float], str]] = []
    for img_path in candidate_images:
        low_name = img_path.name.lower()
        is_parts = "-parts-" in low_name or "parts-list" in low_name
        is_schematic = "-schematic-" in low_name
        is_adjustment = "-adjustment-" in low_name
        meta = _sidecar_metadata(img_path)
        for word in meta.get("words", []):
            wtext = word.get("text", "").strip(".,:;()[]{}").upper()
            if wtext == target or token_re.search(wtext):
                score = (2.0 if wtext == target else 1.0)
                if word.get("visible"):
                    score += 1.0
                if is_schematic:
                    score += 2.5
                elif is_adjustment:
                    score += 1.2
                elif not is_parts:
                    score += 0.5
                score += float(word.get("confidence", 0.5))
                matches.append((score, img_path, word["bbox"], word.get("source", "ocr")))

    # Also pull matching parts-list rows and prose mentions (adjustment tables,
    # troubleshooting charts) from extracted markdown. Test points never appear in
    # parts lists, so the prose mentions are what give a TP its expected value.
    parts_rows, text_refs = _designator_references(manual_dir, token_re)

    if not matches:
        msg = "Designator '{}' was not found in .text.json sidecars for '{}'. ".format(target, manual_dir.name)
        msg += "Re-extract with OCR enabled or use get_schematic(..., region=...) to inspect manually."
        if parts_rows:
            msg += "\n\nMatching parts list entries:\n" + "\n".join(parts_rows[:8])
        if text_refs:
            msg += "\n\nManual text mentioning {}:\n".format(target) + "\n".join(text_refs[:8])
        return [TextContent(type="text", text=msg)]

    matches.sort(key=lambda m: -m[0])
    # Deduplicate overlapping hits on the same image
    selected: list[tuple[Path, list[float], str]] = []
    for _, img_path, bbox, src in matches:
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        if any(
            p == img_path and abs((b[0] + b[2]) / 2 - cx) < 0.08 and abs((b[1] + b[3]) / 2 - cy) < 0.08
            for p, b, _ in selected
        ):
            continue
        selected.append((img_path, bbox, src))
        if len(selected) >= max(1, min(6, max_crops)):
            break

    summary_lines = ["# Located `{}` in `{}` ({} crop(s))\n".format(target, manual_dir.name, len(selected))]
    if parts_rows:
        summary_lines.append("## Parts List References")
        summary_lines.extend(parts_rows[:8])
        summary_lines.append("")
    if text_refs:
        summary_lines.append("## Manual Text References")
        summary_lines.extend(text_refs[:8])
        summary_lines.append("")
    summary_lines.append("## Schematic Crops")
    for idx, (img_path, bbox, src) in enumerate(selected, 1):
        summary_lines.append(
            "{}. `{}` — center ({:.2f}, {:.2f}), source=`{}`".format(
                idx, img_path.name, (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, src,
            )
        )

    result: list = [TextContent(type="text", text="\n".join(summary_lines))]
    budget = max(250_000, 850_000 // max(len(selected), 1))
    for img_path, bbox, _ in selected:
        crop_box = (
            max(0.0, bbox[0] - pad),
            max(0.0, bbox[1] - pad),
            min(1.0, bbox[2] + pad),
            min(1.0, bbox[3] + pad),
        )
        result.append(_encode_image(
            img_path,
            max_bytes=budget,
            enhance=enhance,
            auto_rotate=auto_rotate,
            crop_box=crop_box,
        ))

    return result


@mcp.tool()
def ic_pinout(manual_name: str, ic: str, max_crops: int = 4) -> list:
    """Show an IC's pin connections and reference pin voltages from a service manual.

    Accepts a designator (e.g. 'IC201') or a part number (e.g. 'AN6680'). Maps one to
    the other through the parts list, then returns zoomed crops of (a) the IC on the
    schematic, for pin-to-net connections, and (b) the manual's reference voltage /
    waveform table for that part, where one exists — plus every text line that
    mentions it. Uses local OCR sidecars only; no Anthropic API calls.

    Args:
        manual_name: Manual directory name (partial matches accepted).
        ic: IC designator (IC201) or semiconductor part number (AN6680).
        max_crops: Maximum crops to return across schematic and table pages (default 4).
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return [TextContent(type="text", text="Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name))]
    query = ic.strip().upper()
    if not query:
        return [TextContent(type="text", text="Error: ic cannot be empty.")]

    def _tok_re(tok: str) -> re.Pattern:
        return re.compile(r"(?<![A-Z0-9])" + re.escape(tok) + r"(?![A-Z0-9])", re.IGNORECASE)

    is_designator = ocr_engine.is_valid_designator(query)
    parts_rows, _ = _designator_references(manual_dir, _tok_re(query))
    designators: list[str] = [query] if is_designator else []
    part_numbers: list[str] = [] if is_designator else [query]
    for row in parts_rows:
        if is_designator:
            for semi in ocr_engine.extract_semiconductors(row):
                if semi not in part_numbers:
                    part_numbers.append(semi)
        else:
            for des in ocr_engine.extract_designators_from_text(row):
                if des.startswith(("IC", "U", "Q")) and des not in designators:
                    designators.append(des)

    lines = ["# IC pinout lookup: `{}` in `{}`".format(query, manual_dir.name)]
    if is_designator:
        lines.append("Part number(s) from parts list: {}".format(", ".join(part_numbers) or "not found"))
    else:
        lines.append("Designator(s) from parts list: {}".format(", ".join(designators) or "not found"))
    if len(part_numbers) > 1 or len(designators) > 1:
        lines.append("> More than one candidate: the parts-list row may be garbled by OCR. Confirm on the schematic crop.")

    budget = max(1, min(8, int(max_crops)))
    images: list = []
    # Schematic crops: the designator shows the IC body and its pin numbers.
    for des in designators[:2]:
        res = locate_component(manual_dir.name, des, padding=0.18, max_crops=max(1, budget // 2))
        images.extend(r for r in res[1:])
    # Table crops: reference-voltage tables are headed by the part number.
    for part in part_numbers[:2]:
        res = locate_component(manual_dir.name, part, padding=0.25, max_crops=max(1, budget - len(images)))
        images.extend(r for r in res[1:])
        if len(images) >= budget:
            break

    tokens = designators + part_numbers
    _, text_refs = _designator_references(manual_dir, re.compile("|".join(_tok_re(t).pattern for t in tokens), re.IGNORECASE)) if tokens else ([], [])
    if text_refs:
        lines.append("\n## Manual text mentioning {}".format(", ".join(tokens)))
        lines.extend(text_refs[:12])
    lines.append("\n## Crops ({}): schematic first, then reference voltage/waveform table pages".format(len(images[:budget])))
    if not images:
        lines.append("No crops found — re-extract the manual with OCR enabled, or use get_schematic(..., region=...).")
    return [TextContent(type="text", text="\n".join(lines))] + images[:budget]


# ---------------------------------------------------------------------------
# Vision Analysis Configuration & Helpers
# ---------------------------------------------------------------------------

VISION_MODEL = os.environ.get("SCHEMATIC_VISION_MODEL", "claude-haiku-5-5")
HARD_VISION_MODEL = os.environ.get("SCHEMATIC_HARD_MODEL", "claude-sonnet-5-5")
ANALYSIS_MODEL = os.environ.get("SCHEMATIC_ANALYSIS_MODEL", HARD_VISION_MODEL)
VISION_MAX_PX = 2000
VISION_QUALITY = 88
COVERAGE_TARGET = 95  # % coverage before we stop cropping
CROP_GRIDS = [(2, 2), (3, 3)]  # progressive tile grids for higher-res passes

_ANALYZE_PROMPT = """\
You are an expert electronics technician analyzing a service manual schematic.
Examine the provided schematic image(s) carefully — including all high-resolution \
detail crops — and provide a structured analysis:

1. **Circuit Overview**: What type of circuit is this? (e.g. power amplifier, \
tone control, power supply, motor servo, tuner, protection circuit)

2. **Key Components**: List the major active and control components you can \
identify (ICs, transistors, LEDs/diodes, potentiometers/switches) with their \
designators (e.g. Q202, IC201, D401, VR303) and exact role in the circuit.

3. **Signal Path & Control Loops**: Describe the main signal or servo/control \
flow through the circuit from input to output, referencing IC pin numbers where legible.

4. **Power Rails**: Identify supply voltages visible on the schematic and \
which sections they feed.

5. **Notable Design Features & Discrepancies**: Protection circuits, bias \
arrangements, adjustment trimmers, factory print vs parts-list value discrepancies, \
and any wires/ICs that continue onto an adjacent foldout page.

CRITICAL ACCURACY RULES:
- When a PARTS LIST REFERENCE is provided below, use it as ground truth for \
component identities, functions (e.g. LED vs photodiode, slide control vs trimmer), \
and values. If the schematic drawing prints a different value than the parts list, \
explicitly note BOTH values as a discrepancy.
- Pay close attention to arrow directions on diode symbols: arrows pointing OUT \
indicate an LED; arrows pointing IN indicate a photodiode/phototransistor.
- Never guess or fabricate details past a clipped foldout page edge — explicitly \
state when a circuit or IC continues onto an adjacent page.
- Reference actual component designators and values; flag genuine uncertainty."""

_ANALYZE_TEST_POINTS = """

6. **Test Points**: List every test point (TP#) visible, with the IC pin, \
transistor terminal, or net it sits on and the signal it carries (e.g. "TP27 — \
IC301 pin 4, pitch oscillator output"). Mark any TP whose connection you cannot \
follow on this page as continuing off-page rather than guessing."""


def _image_to_base64(
    img_path: Path, enhance: bool = True, auto_rotate: bool = False,
) -> tuple[str, int, int]:
    """Load an image, resize for vision API, return (base64_data, width, height)."""
    with PILImage.open(img_path) as source:
        img = source.copy()
    if auto_rotate:
        deg = _image_orientation(img_path)
        if deg:
            img = rotate_image_cw(img, deg)
    if enhance:
        img = preprocess_image(img)
    data, _media_type, w, h = encode_image_for_vision(
        img, max_px=VISION_MAX_PX, prefer_png=False, jpeg_quality=VISION_QUALITY,
    )
    return data, w, h


def _image_for_vision(
    img_path: Path, enhance: bool = True, auto_rotate: bool = False,
) -> tuple[str, str, int, int, int]:
    """Load and encode a schematic image for Claude vision, preferring lossless PNG for sharp text.

    Returns ``(base64_data, media_type, width, height, applied_rotation_cw)``.
    """
    with PILImage.open(img_path) as source:
        img = source.copy()
    deg = _image_orientation(img_path) if auto_rotate else 0
    if deg:
        img = rotate_image_cw(img, deg)
    if enhance:
        img = preprocess_image(img)
    data, media_type, w, h = encode_image_for_vision(
        img, max_px=VISION_MAX_PX, max_bytes=3_000_000, prefer_png=True, jpeg_quality=VISION_QUALITY,
    )
    return data, media_type, w, h, deg


def _tile_boxes(width: int, height: int, grid: tuple[int, int], overlap: float = 0.10) -> list[tuple]:
    rows, cols = grid
    if rows < 1 or cols < 1 or rows > height or cols > width:
        raise ValueError("Grid must fit within the image dimensions")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be between 0 and 1")
    pad_x = round(width / cols * overlap / 2)
    pad_y = round(height / rows * overlap / 2)
    return [
        (max(0, column * width // cols - pad_x), max(0, row * height // rows - pad_y),
         min((column + 1) * width // cols + pad_x, width), min((row + 1) * height // rows + pad_y, height))
        for row in range(rows) for column in range(cols)
    ]


def _crop_image_tiles(
    img_path: Path, grid: tuple[int, int], overlap: float = 0.10,
    enhance: bool = True, auto_rotate: bool = False,
) -> list[tuple[str, str]]:
    """Split an image into overlapping tiles at full resolution for detailed scanning.

    Uses lossless PNG when under budget so tiny schematic designators have zero
    JPEG compression artifacts.
    """
    with PILImage.open(img_path) as source:
        img = source.copy()
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    deg = _image_orientation(img_path) if auto_rotate else 0

    tiles = []
    for box in _tile_boxes(img.width, img.height, grid, overlap):
        tile = img.crop(box)
        if deg:
            tile = rotate_image_cw(tile, deg)
        if enhance:
            tile = preprocess_image(tile)
        data, media_type, _, _ = encode_image_for_vision(
            tile, max_px=VISION_MAX_PX, max_bytes=2_500_000, prefer_png=True, jpeg_quality=VISION_QUALITY,
        )
        tiles.append((data, media_type))

    return tiles


def _hard_call_budget() -> int:
    try:
        return max(0, min(20, int(os.environ.get("SCHEMATIC_MAX_HARD_CALLS", "4"))))
    except ValueError:
        return 4


def _source_fingerprints(images: list[Path]) -> dict:
    result = {}
    for image in sorted(set(images)):
        for path in (image, image.with_suffix(".text.json")):
            result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return result


def _reading_settings() -> dict:
    return {"model": VISION_MODEL, "hardModel": HARD_VISION_MODEL, "preprocess": preprocessing_enabled()}


def _cached_readings(circuit: dict | None, images: list[Path]) -> dict:
    cache = (circuit or {}).get("schematicReadings", {})
    if cache.get("version") != 1 or cache.get("settings") != _reading_settings():
        return {}
    if sorted(cache.get("schematicImages", [])) != sorted({path.name for path in images}):
        return {}
    sources = cache.get("sources", {})
    if not images or not sources:
        return {}
    for name, expected in sources.items():
        if Path(name).name != name:
            return {}
        path = images[0].parent / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if actual != expected:
            return {}
    return cache


def _save_circuit_json(manual_dir: Path, board_id: str, circuit: dict) -> Path:
    directory = manual_dir / "_circuits"
    directory.mkdir(exist_ok=True)
    destination = directory / "{}.json".format(_safe_filename(board_id.upper()))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(circuit, stream, indent=2, ensure_ascii=False)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _component_centered_crops(
    img_path: Path, targets: set[str], readings: dict, hard: bool = False,
) -> list[tuple[int, list[tuple[str, str]], dict]]:
    """Build tight, full-resolution crops centered on localized unresolved targets (from OCR/cache)."""
    clusters: list[list[float]] = []
    for target in sorted(targets):
        for loc in readings.get(target, {}).get("evidence", []):
            if loc.get("image") != img_path.name:
                continue
            bb = loc.get("bbox", [0, 0, 1, 1])
            # Only use genuinely localized detections (not full-page [0,0,1,1] boxes)
            if (bb[2] - bb[0]) > 0.30 or (bb[3] - bb[1]) > 0.30:
                continue
            pad = 0.14
            box = [max(0.0, bb[0] - pad), max(0.0, bb[1] - pad), min(1.0, bb[2] + pad), min(1.0, bb[3] + pad)]
            # Merge with an existing overlapping cluster if combined span stays tight (<= 0.42)
            merged = False
            for c in clusters:
                if box[0] < c[2] and box[2] > c[0] and box[1] < c[3] and box[3] > c[1]:
                    nx0, ny0, nx1, ny1 = min(c[0], box[0]), min(c[1], box[1]), max(c[2], box[2]), max(c[3], box[3])
                    if (nx1 - nx0) <= 0.42 and (ny1 - ny0) <= 0.42:
                        c[0], c[1], c[2], c[3] = nx0, ny0, nx1, ny1
                        merged = True
                        break
            if not merged:
                clusters.append(box)

    if not clusters:
        return []

    deg = _image_orientation(img_path)
    crops = []
    with PILImage.open(img_path) as source:
        w, h = source.size
        for idx, box in enumerate(clusters):
            px_box = (
                max(0, int(round(box[0] * w))),
                max(0, int(round(box[1] * h))),
                min(w, int(round(box[2] * w))),
                min(h, int(round(box[3] * h))),
            )
            if px_box[2] - px_box[0] < 16 or px_box[3] - px_box[1] < 16:
                continue
            raw_crop = source.crop(px_box)
            if deg:
                raw_crop = rotate_image_cw(raw_crop, deg)
            enh_crop = preprocess_image(raw_crop)
            e_data, e_mime, _, _ = encode_image_for_vision(enh_crop, max_px=VISION_MAX_PX, prefer_png=True)
            if hard:
                o_data, o_mime, _, _ = encode_image_for_vision(raw_crop, max_px=VISION_MAX_PX, prefer_png=True)
                imgs = [(o_data, o_mime), (e_data, e_mime)]
            else:
                imgs = [(e_data, e_mime)]
            evidence = {
                "image": img_path.name,
                "bbox": [round(c, 5) for c in box],
                "source": "vision-focused",
                "model": HARD_VISION_MODEL if hard else VISION_MODEL,
            }
            crops.append((idx, imgs, evidence))
    return crops


def _refinement_tiles(img_path: Path, grid: tuple[int, int], targets: set, readings: dict, hard: bool = False):
    with PILImage.open(img_path) as source:
        width, height = source.size
    boxes = _tile_boxes(width, height, grid)
    enhanced = _crop_image_tiles(img_path, grid, auto_rotate=True)
    original = _crop_image_tiles(img_path, grid, enhance=False, auto_rotate=True) if hard else []
    candidates = []
    for index, (left, top, right, bottom) in enumerate(boxes):
        box = [left / width, top / height, right / width, bottom / height]
        score = 0
        unknown_location = False
        for target in targets:
            locations = readings.get(target, {}).get("evidence", [])
            if not locations:
                unknown_location = True
            for location in locations:
                if location.get("image") != img_path.name:
                    continue
                bounds = location.get("bbox", [0, 0, 1, 1])
                if bounds[0] < box[2] and bounds[2] > box[0] and bounds[1] < box[3] and bounds[3] > box[1]:
                    score += 1
        if score or unknown_location:
            evidence = {"image": img_path.name, "bbox": box, "source": "vision",
                        "model": HARD_VISION_MODEL if hard else VISION_MODEL}
            images = [original[index], enhanced[index]] if hard else [enhanced[index]]
            candidates.append((score, index, images, evidence))
    for _, index, images, evidence in sorted(candidates, key=lambda candidate: -candidate[0]):
        yield index, images, evidence


_TARGETED_DESIGNATOR_PROMPT = """\
Look carefully at this schematic crop for these specific component designators:
{}

List every one from the target list above that you can find, one per line.
If a designator is partially readable, include your best guess with a ? suffix.
Only list designators from the target list — ignore everything else.
If none are found, respond with: NONE_FOUND"""

_NETLIST_EXTRACTION_PROMPT = """\
You are an expert electronics technician generating a SPICE netlist from this \
schematic image. Trace every wire carefully and identify how each component \
pin connects to the circuit.

Use this circuit theory to understand the components and their roles:

{}

CRITICAL RULES FOR TRACING CONNECTIONS:
- Follow each wire from a component pin to its destination node or junction.
- Each pin of a 2-terminal component (resistor, capacitor) connects to a \
DIFFERENT node. A resistor always bridges two distinct nets.
- Read transistor pin identities from the symbol; never infer pin order from layout.
- When a wire runs from one component pin to another component pin, both pins \
share the SAME node name. This is how you build nets.
- Look for labeled voltage rails (VCC, VEE, +33V, -33V, +41V, -41V, GND) and use \
those exact names. Trace rails across the full width of the schematic.
- For unlabeled junctions where wires meet, assign node names (n1, n2, n3...). \
REUSE the same name for all pins that connect at that junction.
- A bias resistor typically has one end on a drive/signal rail and the other \
end on a transistor base — the two ends go to DIFFERENT nodes.

FORMAT — one component per line, nothing else:
  Resistors:      R807 node_end1 node_end2 820
  Capacitors:     C807 node1 node2 470u
  Electrolytic:   C809 node_plus node_minus 2200u
  Potentiometer:  VR1 node_cw node_wiper node_ccw 100
  NPN transistor: Q_HB01 collector_node base_node emitter_node NPN
  PNP transistor: Q_HB05 collector_node base_node emitter_node PNP
  Diode:          D801 anode_node cathode_node D
  IC (multi-pin): X_IC201 pin1_node pin2_node ... AN6680
  Connector:      X_J801 pin1_node pin2_node ... CONN
  Inductor:       L801 node1 node2 value

Start with a comment line: * SPICE Netlist: <board name>
End with: .END

If a connection is uncertain, append a ? to the node name (e.g. n5?).
If you cannot determine a component's connections at all, write a comment: \
* UNRESOLVED: R816 — not enough detail visible"""

_TARGETED_NET_PROMPT = """\
Look carefully at this schematic crop. I need SPICE netlist lines for these \
specific components whose connections are incomplete:
{}

For each one you can see, trace its wire connections and write the SPICE line.

FORMAT — one component per line:
  Resistors:      R807 node1 node2 820
  Capacitors:     C807 node1 node2 470u
  Potentiometer:  VR1 cw wiper ccw 100
  NPN transistor: Q_HB01 collector base emitter NPN
  PNP transistor: Q_HB05 collector base emitter PNP
  IC (multi-pin): X_IC201 p1 p2 ... PART
  Connector:      X_J801 pin1_node pin2_node ... CONN

Use named nets for labeled nodes (VCC, GND, signal names). Use n1, n2... for \
unlabeled junctions. Append ? to uncertain node names.
If none of the target components are visible, respond with: NONE_FOUND"""


def _build_parts_list_context(manual_dir: Path, board_id: str, target_images: list[Path], max_chars: int = 6000) -> str:
    """Gather extracted parts-list rows relevant to the schematic page(s) for grounding vision."""
    _, parts_sections = _collect_board_sections(manual_dir, board_id)
    if not parts_sections:
        for f in sorted(manual_dir.glob("*.md")):
            if f.name == "_index.md":
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"parts.list|electrical.parts", f.name, re.IGNORECASE) or "`parts-list`" in txt[:250]:
                parts_sections.append((f, txt))
    if not parts_sections:
        return ""

    # Collect designators mentioned on the target schematic page(s) to prioritize matching rows
    page_desigs: set[str] = set()
    for img_path in target_images:
        for w in _page_words(img_path):
            tok = w.get("text", "").strip(".,:;()[]{}").upper()
            if ocr_engine.is_valid_designator(tok):
                page_desigs.add(tok)

    prioritized: list[str] = []
    general_rows: list[str] = []
    for sec_file, text in parts_sections:
        # Skip mechanical-only parts lists when electrical parts lists exist
        if "mechanical" in sec_file.name.lower() and any("electrical" in f.name.lower() for f, _ in parts_sections):
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("![") or stripped.startswith("---") or stripped.startswith("*Page") or stripped.startswith("<!--"):
                continue
            if re.match(r"^\|\s*---", stripped):
                continue
            if stripped.startswith("|") or re.match(r"^[A-Z]{1,3}\d{1,4}\b", stripped):
                line_desigs = set(ocr_engine.extract_designators_from_text(stripped))
                if page_desigs and (line_desigs & page_desigs):
                    prioritized.append(stripped)
                else:
                    general_rows.append(stripped)
            elif stripped.startswith("#"):
                general_rows.append(stripped)

    chosen = prioritized + [r for r in general_rows if r not in prioritized]
    if not chosen:
        return ""

    block = "\n\nPARTS LIST REFERENCE (authoritative for component types, functions, and values — flag any discrepancy with the schematic drawing):\n"
    buf = []
    total = 0
    for row in chosen:
        if total + len(row) + 1 > max_chars:
            break
        buf.append(row)
        total += len(row) + 1
    return block + "\n".join(buf)


def _resolve_schematic_pages(
    manual_name: str, board_id: str, start_page: int, end_page: int = 0,
) -> tuple[Path | None, list[tuple[str, str, Path]], int, str]:
    """Resolve one or a range of schematic pages (for 2-page foldout spreads).

    Returns ``(manual_dir, selected_items, total_available, error_message)``.
    """
    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return None, [], 0, "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    schematic_files, parts_list_files = _collect_board_sections(manual_dir, board_id)
    all_images: list[tuple[str, str, Path]] = []
    for _f, text in schematic_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("schematic", img_name, img_path))
    for _f, text in parts_list_files:
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                all_images.append(("parts-list", img_name, img_path))

    if not all_images:
        return None, [], 0, "No images found for board assembly '{}'. Check read_index or pass board_id='ALL'.".format(board_id)

    last_page = end_page if end_page >= start_page else start_page
    if start_page < 1 or last_page > len(all_images):
        listing = "Available images for {} ({} total):\n".format(board_id, len(all_images))
        for i, (kind, name, _) in enumerate(all_images, 1):
            listing += "  page={}: {} ({})\n".format(i, name, kind)
        return None, [], len(all_images), "Page range {}-{} out of range (1-{}).\n\n{}".format(
            start_page, last_page, len(all_images), listing,
        )

    if last_page - start_page + 1 > 4:
        return None, [], len(all_images), "Requested {} pages; analyze at most 4 pages per call.".format(
            last_page - start_page + 1,
        )

    return manual_dir, all_images[start_page - 1 : last_page], len(all_images), ""


@mcp.tool()
def analyze_schematic(
    manual_name: str,
    board_id: str,
    page: int,
    end_page: int = 0,
    detail_crops: bool = True,
    model: str = "",
) -> str:
    """Analyze a schematic (or multi-page foldout spread) using a strong Claude vision model.

    Defaults to ANALYSIS_MODEL (claude-sonnet-5-5; override via SCHEMATIC_ANALYSIS_MODEL
    or the per-call ``model`` parameter, e.g. 'claude-opus-5-5'). Automatically injects
    matching parts-list tables to prevent component/value misidentification, and sends
    high-resolution 2x2 quadrant detail crops alongside the full overview so small pin
    numbers, LED arrows, and values remain legible.

    Requires ANTHROPIC_API_KEY environment variable.

    Args:
        manual_name: Manual directory name (e.g. 'technics-sl1200mk2-tt-sm').
        board_id: Board assembly ID (e.g. 'AWH-046', 'P800', 'ALL').
        page: Starting image page number (1-based). Use get_schematic with page=0 first.
        end_page: Optional ending page number to analyze a 2-page foldout spread together
                  (e.g. page=1, end_page=2). 0 = single page only.
        detail_crops: Include 4 overlapping 2x2 high-resolution quadrant crops for crisp
                      reading of tiny labels and pin numbers (default True for single page).
        model: Optional Anthropic model override (e.g. 'claude-opus-5-5', 'claude-sonnet-5-5').
               Defaults to SCHEMATIC_ANALYSIS_MODEL (claude-sonnet-5-5).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return "Error: ANTHROPIC_API_KEY not set. Required for vision analysis."

    manual_dir, selected, total_available, error = _resolve_schematic_pages(
        manual_name, board_id, page, end_page,
    )
    if manual_dir is None or not selected:
        return error

    chosen_model = model.strip() or ANALYSIS_MODEL
    target_paths = [p for _, _, p in selected]
    is_spread = len(target_paths) > 1

    # Detect if a single selected page belongs to a multi-page schematic section (e.g. 2-page foldout)
    spread_hint = ""
    if not is_spread:
        stem_base = re.sub(r"-p\d{3}$", "", target_paths[0].stem)
        siblings = sorted(manual_dir.glob("{}-p*.png".format(stem_base)))
        if len(siblings) > 1:
            spread_hint = (
                "Note: `{}` is part of a {}-page schematic section ({} pages total). "
                "If wires or ICs continue past a page edge, call analyze_schematic with "
                "end_page={} to analyze the full spread together."
            ).format(target_paths[0].name, len(siblings), len(siblings), min(total_available, page + len(siblings) - 1))

    vision_images: list[tuple] = []
    image_notes: list[str] = []
    dims_summary: list[str] = []

    try:
        for idx, img_path in enumerate(target_paths, 1):
            enh_data, enh_mime, w, h, rot_deg = _image_for_vision(img_path, enhance=True, auto_rotate=True)
            rot_note = " (rotated {}° CW)".format(rot_deg) if rot_deg else ""
            dims_summary.append("{} ({}x{}{})".format(img_path.name, w, h, rot_note))

            if detail_crops and not is_spread:
                # Full cleaned overview + 4 overlapping high-res quadrant crops so every corner
                # stays crisp past Claude's ~1568px per-image internal resize.
                vision_images.append((enh_data, enh_mime))
                image_notes.append("Image 1: full-page cleaned overview of {}.".format(img_path.name))
                quads = _crop_image_tiles(img_path, (2, 2), overlap=0.12, enhance=True, auto_rotate=True)
                quad_labels = ["top-left", "top-right", "bottom-left", "bottom-right"]
                for q_idx, (q_data, q_mime) in enumerate(quads):
                    vision_images.append((q_data, q_mime))
                    image_notes.append("Image {}: high-resolution {} quadrant crop.".format(q_idx + 2, quad_labels[q_idx]))
            elif detail_crops and is_spread:
                # For 2-page foldout spreads, send overview + left/right halves of each page
                vision_images.append((enh_data, enh_mime))
                image_notes.append("Spread page {} ({}): full-page cleaned overview.".format(idx, img_path.name))
                halves = _crop_image_tiles(img_path, (1, 2), overlap=0.12, enhance=True, auto_rotate=True)
                for h_idx, (h_data, h_mime) in enumerate(halves):
                    vision_images.append((h_data, h_mime))
                    side = "left half" if h_idx == 0 else "right half"
                    image_notes.append("Spread page {} ({}): high-res {}.".format(idx, img_path.name, side))
            else:
                orig_data, orig_mime, _, _, _ = _image_for_vision(img_path, enhance=False, auto_rotate=True)
                vision_images.append((orig_data, orig_mime))
                vision_images.append((enh_data, enh_mime))
                image_notes.append("Page {} ({}): original first, enhanced second.".format(idx, img_path.name))
    except Exception as exc:
        return "Error loading image(s): {}".format(exc)

    # Assemble authoritative grounding context: parts list + circuit theory + OCR text
    prompt_parts = [_ANALYZE_PROMPT + _ANALYZE_TEST_POINTS]
    prompt_parts.append("\nIMAGE LAYOUT:\n" + "\n".join(image_notes))
    if spread_hint:
        prompt_parts.append("\n" + spread_hint)

    circuit_data = _load_circuit_json(manual_dir, board_id)
    if circuit_data:
        theory = _build_theory_context(circuit_data)
        if theory:
            prompt_parts.append("\nEXISTING CIRCUIT CONTEXT:\n" + theory)

    parts_ctx = _build_parts_list_context(manual_dir, board_id, target_paths)
    if parts_ctx:
        prompt_parts.append(parts_ctx)

    for img_path in target_paths:
        txt_ctx = _page_text_context(img_path)
        if txt_ctx:
            prompt_parts.append(txt_ctx)

    client = anthropic.Anthropic(api_key=api_key, max_retries=3)

    try:
        analysis = _vision_call(
            client,
            vision_images,
            "\n".join(prompt_parts),
            max_tokens=4096,
            model=chosen_model,
        )
    except Exception as exc:
        return "Vision API error: {}".format(exc)

    page_label = "{}-{}".format(page, page + len(target_paths) - 1) if is_spread else str(page)
    header = "# Schematic Analysis: {} (board {}, page {})\n".format(
        ", ".join(p.name for p in target_paths), board_id, page_label,
    )
    header += "Images: {} | Views sent: {} | Parts-list grounded: {} | Model: {}\n".format(
        "; ".join(dims_summary), len(vision_images), "yes" if parts_ctx else "no", chosen_model,
    )
    if spread_hint:
        header += "> {}\n".format(spread_hint)
    header += "\n"

    return header + analysis


_EXTRACT_PARTS_LIST_PROMPT = """\
Extract component designators from this parts list page for board "{}" ONLY.

Look for a section header matching the board ID (e.g. "P800 POWER SUPPLY BOARD").
If this page does not contain parts for that board, respond with just: NO_MATCH

IMPORTANT: Parts list pages often contain multiple board sections. STOP reading \
when you reach a different board's header or a new section (e.g. a line like \
"MISCELLANEOUS PARTS", another board ID, or a clearly different numbering series). \
Only include designators that belong to the "{}" board — these typically share \
the board's numbering series (e.g. P800 components use 8xx numbers like R801, C802).

Return one designator per line, nothing else. Example:
R801
R802
C801
Q801
D801"""

_EXTRACT_SCHEMATIC_DESIGNATORS_PROMPT = """\
List every component designator you can read on this schematic image.
Include resistors (R), capacitors (C), transistors (Q), diodes (D), \
inductors (L), ICs (IC), transformers (T), connectors (J/P), fuses (F), \
potentiometers (VR), switches (S/SW), crystals (X), and any other components \
with visible reference designators.

Return one designator per line, nothing else. If a designator is partially \
readable, include your best guess with a ? suffix (e.g. R80? or C8??)."""


def _find_parts_list_images(manual_dir: Path) -> list[Path]:
    """Find all parts list PNG images in a manual directory."""
    images = []
    for f in sorted(manual_dir.glob("*.md")):
        if f.name == "_index.md":
            continue
        if not re.search(r"parts.list|electrical.parts", f.name, re.IGNORECASE):
            continue
        text = f.read_text(encoding="utf-8")
        for img_name in _extract_image_refs(text):
            img_path = manual_dir / img_name
            if img_path.exists():
                images.append(img_path)
    return images


def _vision_call(
    client: anthropic.Anthropic | None,
    images: list[tuple],
    prompt: str,
    max_tokens: int = 4096,
    model: str | None = None,
) -> str:
    """Make a vision API call with one or more images and a text prompt.

    images: list of ``(base64_data, media_type)`` or ``(base64_data, media_type, cache_ephemeral)`` tuples.
    When ``cache_ephemeral`` is truthy, attaches ephemeral prompt caching to avoid
    re-processing repeated overview schematic pages across tile refinement calls.
    """
    if client is None:
        raise ValueError("ANTHROPIC_API_KEY not set. Required for vision analysis.")
    content = []
    for entry in images:
        data, media_type = entry[0], entry[1]
        cache_ephemeral = len(entry) > 2 and bool(entry[2])
        block: dict = {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
        if cache_ephemeral:
            block["cache_control"] = {"type": "ephemeral"}
        content.append(block)
    content.append({"type": "text", "text": prompt})

    response = client.messages.create(
        model=model or VISION_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "max_tokens":
        raise ValueError("Vision response was truncated; refusing incomplete results")
    return "\n".join(block.text for block in response.content if block.type == "text")


def _parse_designator_lines(text: str) -> tuple[set[str], set[str]]:
    """Parse vision output into confirmed and uncertain designator sets."""
    confirmed = set()
    uncertain = set()
    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("*") or "NONE_FOUND" in line:
            continue
        # Strip markdown bullet / numbered list prefixes ("- R101", "1. R101")
        line = re.sub(r"^(?:[-•]|\d+[.)])\s+", "", line).strip()
        # Take first whitespace-delimited token (ignore trailing annotations like "(4.7k)")
        token = line.split()[0].strip(",;:`") if line.split() else ""
        if not token:
            continue
        upper = token.upper()
        if not re.fullmatch(r"[A-Z]{1,4}[\d?][A-Z\d?-]*", upper):
            continue
        if "?" in upper:
            uncertain.add(upper)
        else:
            confirmed.add(upper)
    return confirmed, uncertain


def _compute_coverage(parts: set, found: set) -> float:
    """Return coverage percentage."""
    return len(parts & found) / len(parts) * 100 if parts else 100.0


def _page_words(img_path: Path) -> list[dict]:
    meta = _sidecar_metadata(img_path)
    words = meta.get("words")
    return words if isinstance(words, list) else []


def _native_designators(img_path: Path) -> dict[str, list[dict]]:
    evidence: dict[str, list[dict]] = {}
    for word in _page_words(img_path):
        designator = word.get("text", "").strip(".,:;()[]{}").upper()
        if word.get("visible") and re.fullmatch(r"[A-Z]{1,4}\d[A-Z0-9-]*", designator):
            evidence.setdefault(designator, []).append({
                "image": img_path.name, "bbox": word["bbox"], "source": "pdf-text",
            })
    return evidence


def _ocr_location_hints(img_path: Path) -> dict[str, list[dict]]:
    """Extract non-authoritative bounding-box hints from local OCR words for targeted cropping."""
    hints: dict[str, list[dict]] = {}
    for word in _page_words(img_path):
        if word.get("visible"):
            continue
        if word.get("source") != "local-ocr":
            continue
        if float(word.get("confidence", 0.0)) < 0.45:
            continue
        designator = word.get("text", "").strip(".,:;()[]{}").upper()
        if ocr_engine.is_valid_designator(designator):
            hints.setdefault(designator, []).append({
                "image": img_path.name, "bbox": word["bbox"], "source": "local-ocr",
            })
    return hints


def _page_text_context(img_path: Path) -> str:
    words = _page_words(img_path)
    if not words:
        return ""
    return "\nPDF/OCR text layer (may include faulty OCR; labels do not prove connections):\n" + " ".join(
        word["text"] for word in words
    )[:12000]


def _board_schematic_images(manual_dir: Path, board_id: str) -> list[Path]:
    schematic_files, _ = _collect_board_sections(manual_dir, board_id)
    images = []
    for _section, text in schematic_files:
        images.extend(manual_dir / name for name in _extract_image_refs(text) if (manual_dir / name).exists())
    return list(dict.fromkeys(images))


def _matches_uncertain(pattern: str, designator: str) -> bool:
    return pattern == designator + "?" or re.fullmatch(re.escape(pattern).replace(r"\?", "."), designator) is not None


def _record_readings(readings: dict, confirmed: set, uncertain: set, targets: set, evidence: dict):
    for designator in confirmed:
        entry = readings.setdefault(designator, {"status": "confirmed", "evidence": []})
        entry["status"] = "confirmed"
        if evidence not in entry["evidence"]:
            entry["evidence"].append(evidence)
    for designator in targets - confirmed:
        candidates = sorted(pattern for pattern in uncertain if _matches_uncertain(pattern, designator))
        if not candidates:
            continue
        entry = readings.setdefault(designator, {"status": "uncertain", "evidence": []})
        if entry["status"] == "confirmed":
            continue
        entry["status"] = "uncertain"
        entry["candidates"] = sorted(set(entry.get("candidates", [])) | set(candidates))
        if evidence not in entry["evidence"]:
            entry["evidence"].append(evidence)


# ---------------------------------------------------------------------------
# SPICE Netlist Parsing, Merging & Electrical Sanity Validation
# ---------------------------------------------------------------------------

_SPICE_2TERM = re.compile(
    r"^([A-Z]\w*)\s+(\S+)\s+(\S+)\s+(\S+)$", re.IGNORECASE,
)
_SPICE_3TERM = re.compile(
    r"^((?:Q|VR|U|IC|M|J)\w*)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$", re.IGNORECASE,
)
_SPICE_MULTITERM = re.compile(
    r"^((?:X_|IC|U|T|RY|SW|S|J|CN)\w*)\s+((?:\S+\s+){2,})(\S+)$", re.IGNORECASE,
)


def _bare_designator(spice_name: str) -> str:
    return re.sub(r"^[QX]_", "", spice_name.strip().upper())


def _parse_spice_lines(text: str) -> tuple[list[dict], set[str]]:
    """Parse SPICE netlist text from vision output (2-pin, 3-pin, and multi-pin ICs/connectors)."""
    entries = []
    netted = set()

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("*") or line.startswith(".") or "NONE_FOUND" in line:
            continue
        # Normalize stray whitespace before trailing uncertainty marker (e.g. "SPST ?" -> "SPST?")
        line = re.sub(r"\s+\?$", "?", line)

        # Try 3-terminal (transistor / potentiometer / 3-pin regulator)
        m3 = _SPICE_3TERM.match(line)
        if m3:
            desig = m3.group(1).upper()
            nodes = [m3.group(2), m3.group(3), m3.group(4)]
            value = m3.group(5)
            bare = _bare_designator(desig)
            entries.append({"raw": line, "designator": desig, "nodes": nodes, "value": value})
            if "?" not in " ".join(nodes + [value]):
                netted.add(bare)
            continue

        # Try 2-terminal (R, C, L, D, F, 2-pin connector)
        m2 = _SPICE_2TERM.match(line)
        if m2:
            desig = m2.group(1).upper()
            nodes = [m2.group(2), m2.group(3)]
            value = m2.group(4)
            bare = _bare_designator(desig)
            entries.append({"raw": line, "designator": desig, "nodes": nodes, "value": value})
            if "?" not in " ".join(nodes + [value]):
                netted.add(bare)
            continue

        # Try multi-terminal (ICs, multi-pin connectors, transformers, relays)
        mm = _SPICE_MULTITERM.match(line)
        if mm:
            desig = mm.group(1).upper()
            nodes = mm.group(2).split()
            value = mm.group(3)
            bare = _bare_designator(desig)
            entries.append({"raw": line, "designator": desig, "nodes": nodes, "value": value})
            if "?" not in " ".join(nodes + [value]):
                netted.add(bare)
            continue

    return entries, netted


def _validate_spice_entries(entries: list[dict]) -> tuple[list[dict], list[str]]:
    """Apply basic electrical sanity checks to vision-traced SPICE entries.

    - Downgrades impossible self-shorted 2-pin passives (R/C/L/D with both ends on
      the exact same resolved net) to uncertain ('?') so corrupt traces don't save.
    - Downgrades transistors with all 3 pins shorted to the same net.
    - Flags dangling single-pin internal nets as warnings for manual inspection.
    """
    validated = []
    warnings = []
    for entry in entries:
        desig = entry["designator"]
        bare = _bare_designator(desig)
        nodes = list(entry["nodes"])
        value = entry["value"]
        prefix = re.match(r"^[A-Z]+", bare)
        pstr = prefix.group() if prefix else ""

        is_resolved = "?" not in " ".join(nodes + [value])
        if is_resolved and len(nodes) == 2 and pstr in {"R", "C", "L", "D"} and nodes[0].upper() == nodes[1].upper():
            flagged = [n.rstrip("?") + "?" for n in nodes]
            validated.append(dict(entry, nodes=flagged, raw="{} {} {}".format(desig, " ".join(flagged), value)))
            warnings.append("{}: both terminals traced to '{}' (impossible short — marked uncertain)".format(bare, nodes[0]))
            continue
        if is_resolved and len(nodes) == 3 and (desig.startswith("Q") or pstr == "Q") and len({n.upper() for n in nodes}) == 1:
            flagged = [n.rstrip("?") + "?" for n in nodes]
            validated.append(dict(entry, nodes=flagged, raw="{} {} {}".format(desig, " ".join(flagged), value)))
            warnings.append("{}: all 3 transistor pins traced to '{}' (marked uncertain)".format(bare, nodes[0]))
            continue
        validated.append(entry)

    # Check for dangling single-pin anonymous nets across resolved entries
    net_counts: dict[str, list[str]] = defaultdict(list)
    for entry in validated:
        if "?" in " ".join(entry["nodes"] + [entry["value"]]):
            continue
        bare = _bare_designator(entry["designator"])
        for n in entry["nodes"]:
            net_counts[n].append(bare)
    for net, comps in sorted(net_counts.items()):
        if len(comps) == 1 and re.match(r"^(?:p\d+_)?n\d+$", net, re.IGNORECASE):
            warnings.append("Net '{}' has only 1 connected pin ({}) — check schematic continuation".format(net, comps[0]))

    return validated, warnings


def _resolved_designators(entries: list[dict]) -> set[str]:
    return {
        _bare_designator(entry["designator"]) for entry in entries
        if "?" not in " ".join(entry["nodes"] + [entry["value"]])
    }


def _scope_spice_entries(entries: list[dict], scope: str, tile: bool = False) -> list[dict]:
    result = []
    for entry in entries:
        nodes = [
            "{}_{}{}".format(scope, node.rstrip("?"), "?" if tile or "?" in node else "")
            if re.fullmatch(r"n\d+\??", node, re.IGNORECASE) else node
            for node in entry["nodes"]
        ]
        result.append(dict(entry, nodes=nodes, raw="{} {} {}".format(
            entry["designator"], " ".join(nodes), entry["value"],
        )))
    return result


def _merge_spice_entries(existing: list[dict], incoming: list[dict]) -> list[dict]:
    merged = {_bare_designator(entry["designator"]): entry for entry in existing}
    for entry in incoming:
        designator = _bare_designator(entry["designator"])
        previous = merged.get(designator)
        if previous and _resolved_designators([previous]):
            if not _resolved_designators([entry]):
                continue
            if previous["nodes"] != entry["nodes"] or previous["value"] != entry["value"]:
                nodes = [node.rstrip("?") + "?" for node in entry["nodes"]]
                entry = dict(entry, nodes=nodes, raw="{} {} {}".format(
                    entry["designator"], " ".join(nodes), entry["value"],
                ))
        merged[designator] = entry
    return list(merged.values())


def _spice_entries_to_standalone_json(entries: list[dict], board_id: str, manual_name: str) -> dict:
    """Build a complete circuit JSON from SPICE entries alone."""
    PREFIX_TYPE = {
        "R": "resistor", "C": "capacitor", "L": "inductor",
        "D": "diode", "ZD": "diode", "Q": "transistor", "T": "transformer",
        "F": "fuse", "VR": "potentiometer", "TR": "transformer",
        "IC": "ic", "U": "ic", "J": "connector", "CN": "connector",
        "S": "switch", "SW": "switch", "RY": "relay", "X": "crystal",
    }

    components = {}
    node_map: dict[str, list[tuple[str, str]]] = {}

    for entry in entries:
        bare = _bare_designator(entry["designator"])
        if bare not in components:
            prefix = re.match(r"^[A-Z]+", bare)
            comp_type = PREFIX_TYPE.get(prefix.group() if prefix else "", "component")
            pin_ids = [str(i + 1) for i in range(len(entry["nodes"]))]
            if comp_type == "transistor" and len(pin_ids) == 3:
                pin_ids = ["C", "B", "E"]
            elif comp_type == "potentiometer" and len(pin_ids) == 3:
                pin_ids = ["1", "W", "3"]
            components[bare] = {
                "designator": bare,
                "type": comp_type,
                "value": entry.get("value", ""),
                "pins": [{"id": p, "netID": ""} for p in pin_ids],
            }

        comp = components[bare]
        pin_ids = [p["id"] for p in comp["pins"]]
        for i, node_name in enumerate(entry["nodes"]):
            pin_id = pin_ids[i] if i < len(pin_ids) else str(i + 1)
            node_map.setdefault(node_name, []).append((bare, pin_id))
            if i < len(comp["pins"]):
                comp["pins"][i]["netID"] = node_name

    nets = []
    for node_name, connections in sorted(node_map.items()):
        nets.append({
            "id": node_name,
            "connectedPins": [
                {"componentID": cid, "pinID": pid}
                for cid, pid in connections
            ],
        })

    return {
        "name": "{} ({})".format(board_id, manual_name),
        "description": "Auto-generated from schematic vision analysis",
        "components": list(components.values()),
        "nets": nets,
        "functionalBlocks": [],
    }


def _spice_to_circuit_json(entries: list[dict], circuit_data: dict) -> dict:
    """Update a circuit JSON's nets array with vision-extracted SPICE data."""
    node_map: dict[str, list[tuple[str, str]]] = {}

    circuit_data = json.loads(json.dumps(circuit_data))
    generated = _spice_entries_to_standalone_json(entries, "", "")
    components = circuit_data.setdefault("components", [])
    existing = {component["designator"].upper() for component in components}
    components.extend(component for component in generated["components"] if component["designator"].upper() not in existing)

    comp_pins = {}
    for c in circuit_data.get("components", []):
        comp_pins[c["designator"].upper()] = [p["id"] for p in c.get("pins", [])]
        for pin in c.get("pins", []):
            pin["netID"] = ""

    for entry in entries:
        bare = _bare_designator(entry["designator"])
        pins = comp_pins.get(bare, [])
        if len(entry["nodes"]) == 3 and set(pins) == {"C", "B", "E"}:
            pins = ["C", "B", "E"]

        for i, node_name in enumerate(entry["nodes"]):
            pin_id = pins[i] if i < len(pins) else str(i + 1)
            node_map.setdefault(node_name, []).append((bare, pin_id))
            for component in components:
                if component["designator"].upper() == bare:
                    for pin in component.get("pins", []):
                        if pin["id"] == pin_id:
                            pin["netID"] = node_name

    nets = []
    for node_name, connections in sorted(node_map.items()):
        nets.append({
            "id": node_name,
            "connectedPins": [
                {"componentID": comp_id, "pinID": pin_id}
                for comp_id, pin_id in connections
            ],
        })

    result = dict(circuit_data)
    result["nets"] = nets
    return result


# ---------------------------------------------------------------------------
# Cross-Check & Netlist Tools
# ---------------------------------------------------------------------------

def _extract_local_parts_for_board(manual_dir: Path, board_id: str, parts_list_images: list[Path]) -> tuple[set[str], list[str]]:
    """Extract parts-list designators from local OCR/native markdown tables if already extracted."""
    _, parts_sections = _collect_board_sections(manual_dir, board_id)
    if not parts_sections:
        return set(), []
    allowed_names = {p.name for p in parts_list_images}
    found: set[str] = set()
    matched_imgs: list[str] = []
    for _sec_file, text in parts_sections:
        sec_imgs = [img for img in _extract_image_refs(text) if img in allowed_names]
        if not sec_imgs:
            continue
        # Only trust structured markdown tables written by convert.py's OCR/table extractor
        table_lines = [ln for ln in text.splitlines() if ln.strip().startswith("|") and not re.match(r"^\|\s*---", ln.strip())]
        if len(table_lines) < 3:
            continue
        for ln in table_lines:
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not cells or not cells[0]:
                continue
            first_tok = cells[0].split()[0].upper()
            if ocr_engine.is_valid_designator(first_tok):
                found.add(first_tok)
        if found:
            matched_imgs.extend(sec_imgs)
    return found, list(dict.fromkeys(matched_imgs))


@mcp.tool()
def cross_check_schematic(manual_name: str, board_id: str, parts_list_page: int = 0, refresh: bool = False) -> str:
    """Cross-check a schematic against its parts list to find unreadable components.

    Combines local OCR/PDF text localization with progressive lossless vision crops
    (component-centered crops + overlapping tile grids) and bounded stronger-model
    retries. Readings are cached with source hashes; confirmed labels do not verify
    electrical connectivity.

    Requires ANTHROPIC_API_KEY environment variable when uncached vision reads are needed.

    Args:
        manual_name: Manual directory name (e.g. 'sx-750-service-manual').
        board_id: Board assembly ID (e.g. 'AWH-046', 'P800', 'ALL').
        parts_list_page: PDF page number of the parts list for this board (0 = auto-detect).
        refresh: Ignore cached readings and recheck the source images.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    client = anthropic.Anthropic(api_key=api_key, max_retries=3) if api_key else None
    pass_log = []
    schematic_images = _board_schematic_images(manual_dir, board_id)
    if not schematic_images:
        return "No schematic images found for board '{}'. Check the board ID (or use board_id='ALL').".format(board_id)
    circuit_data = _load_circuit_json(manual_dir, board_id) or {}

    # --- Step 1: Extract designators from parts list ---
    parts_list_images = _find_parts_list_images(manual_dir)
    if not parts_list_images:
        return "No parts list images found in {}. Cannot cross-check.".format(manual_dir.name)

    if parts_list_page > 0:
        match = [p for p in parts_list_images if "-p{:03d}.png".format(parts_list_page) in p.name]
        if not match:
            available = ", ".join(
                re.search(r"-p(\d+)\.png", p.name).group(1).lstrip("0") for p in parts_list_images
            )
            return "Parts list page {} not found. Available pages: {}".format(
                parts_list_page, available,
            )
        parts_list_images = match

    parts_list_images = list(dict.fromkeys(parts_list_images))
    sources = _source_fingerprints(schematic_images + parts_list_images)
    cache = {} if refresh else _cached_readings(circuit_data, schematic_images)
    if cache.get("sources") != sources or cache.get("partsListPage") != parts_list_page or not cache.get("partsComplete"):
        cache = {}
    parts_designators = set(cache.get("partsDesignators", []))
    matched_pages = list(cache.get("matchedPages", []))
    parts_complete = True

    # Try local extracted markdown parts tables before spending Vision API calls
    if not cache and not refresh and parts_list_page == 0:
        local_parts, local_pages = _extract_local_parts_for_board(manual_dir, board_id, parts_list_images)
        if local_parts:
            parts_designators |= local_parts
            matched_pages.extend(local_pages)
            pass_log.append("Extracted {} parts list designators locally from markdown tables.".format(len(local_parts)))

    if not parts_designators:
        if client is None:
            return "Error: ANTHROPIC_API_KEY not set. Required to read uncached parts lists."
        for pl_path in parts_list_images:
            try:
                img_data, img_mime, _, _, _ = _image_for_vision(pl_path, enhance=True, auto_rotate=True)
            except Exception as exc:
                parts_complete = False
                pass_log.append("Parts list {}: {}".format(pl_path.name, exc))
                continue

            prompt = _EXTRACT_PARTS_LIST_PROMPT.format(board_id.upper(), board_id.upper()) + _page_text_context(pl_path)
            try:
                result = _vision_call(client, [(img_data, img_mime)], prompt, max_tokens=2048)
            except Exception as exc:
                parts_complete = False
                pass_log.append("Parts list {}: {}".format(pl_path.name, exc))
                continue

            if "NO_MATCH" in result:
                continue

            matched_pages.append(pl_path.name)
            confirmed, uncertain = _parse_designator_lines(result)
            if uncertain or not confirmed:
                parts_complete = False
            parts_designators |= confirmed

    if not parts_designators:
        return "Could not find parts for board '{}' in {} parts list page(s). Try specifying parts_list_page.".format(
            board_id, len(parts_list_images),
        ) + "\n" + "\n".join(pass_log)

    # --- Pass 1: Seed from cache, native visible PDF text, and local OCR location hints ---
    readings = cache.get("designators", {})
    schematic_designators = {name for name, entry in readings.items() if entry["status"] == "confirmed"}
    uncertain_designators = set(cache.get("uncertainReadings", []))
    pass_log.append("Reused {} cached confirmed labels.".format(len(schematic_designators)))
    ocr_hints_count = 0
    for sch_path in schematic_images:
        for designator, evidence in _native_designators(sch_path).items():
            for source in evidence:
                _record_readings(readings, {designator}, set(), parts_designators, source)
            schematic_designators.add(designator)
        for designator, hints in _ocr_location_hints(sch_path).items():
            if designator in parts_designators and designator not in schematic_designators:
                entry = readings.setdefault(designator, {"status": "missing", "evidence": []})
                for h_ev in hints:
                    if h_ev not in entry["evidence"]:
                        entry["evidence"].append(h_ev)
                        ocr_hints_count += 1
    pass_log.append("Cache + visible PDF text: {} labels found ({} OCR location hints).".format(
        len(schematic_designators), ocr_hints_count,
    ))

    for sch_path in schematic_images:
        missing = parts_designators - schematic_designators
        if not missing or client is None:
            break
        try:
            img_data, img_mime, _, _, _ = _image_for_vision(sch_path, enhance=True, auto_rotate=True)
        except Exception:
            continue
        try:
            result = _vision_call(
                client, [(img_data, img_mime)],
                _TARGETED_DESIGNATOR_PROMPT.format("\n".join(sorted(missing))), max_tokens=4096,
            )
        except Exception as exc:
            pass_log.append("Full image {}: {}".format(sch_path.name, exc))
            continue
        confirmed, uncertain = _parse_designator_lines(result)
        _record_readings(readings, confirmed, uncertain, parts_designators, {
            "image": sch_path.name, "bbox": [0, 0, 1, 1], "source": "vision", "model": VISION_MODEL,
        })
        schematic_designators |= confirmed
        uncertain_designators |= uncertain

    coverage = _compute_coverage(parts_designators, schematic_designators)
    still_missing = parts_designators - schematic_designators
    pass_log.append("Pass 1 (full image): found {}/{}, coverage {:.0f}%".format(
        len(parts_designators & schematic_designators), len(parts_designators), coverage,
    ))

    # --- Pass 1.5: Component-centered focused crops using OCR/prior bounding boxes ---
    if coverage < COVERAGE_TARGET and still_missing and client is not None:
        focused_found = set()
        for sch_path in schematic_images:
            if not still_missing:
                break
            for _, crop_images, evidence in _component_centered_crops(sch_path, still_missing, readings, hard=False):
                if not still_missing:
                    break
                prompt = _TARGETED_DESIGNATOR_PROMPT.format("\n".join(sorted(still_missing)))
                try:
                    result = _vision_call(client, crop_images, prompt, max_tokens=2048, model=VISION_MODEL)
                except Exception as exc:
                    pass_log.append("Focused crop {}: {}".format(sch_path.name, exc))
                    continue
                confirmed, uncertain = _parse_designator_lines(result)
                _record_readings(readings, confirmed, uncertain, parts_designators, evidence)
                for d in confirmed:
                    if d in still_missing:
                        schematic_designators.add(d)
                        still_missing.discard(d)
                        focused_found.add(d)
                uncertain_designators |= uncertain
        if focused_found:
            coverage = _compute_coverage(parts_designators, schematic_designators)
            pass_log.append("Focused OCR-guided crops: +{} new ({}), coverage {:.0f}%".format(
                len(focused_found), ", ".join(sorted(focused_found)), coverage,
            ))

    # --- Pass 2+: Progressive higher-resolution tile crops ---
    hard_calls = 0
    passes = [(grid, False) for grid in CROP_GRIDS] + [(CROP_GRIDS[-1], True)]
    for grid, hard in passes:
        if coverage >= COVERAGE_TARGET or not still_missing or client is None:
            break
        model = HARD_VISION_MODEL if hard else VISION_MODEL

        newly_found = set()
        grid_label = "{}x{}".format(grid[0], grid[1])

        for sch_path in schematic_images:
            try:
                tiles = list(_refinement_tiles(sch_path, grid, still_missing, readings, hard=hard))
            except Exception:
                continue

            for _, tile_images, evidence in tiles:
                if not still_missing or (hard and hard_calls >= _hard_call_budget()):
                    break

                prompt = _TARGETED_DESIGNATOR_PROMPT.format(
                    "\n".join(sorted(still_missing)),
                )
                if hard:
                    hard_calls += 1
                    prompt += "\nImages show the same region: original first, enhanced second. Do not infer invisible labels."
                try:
                    result = _vision_call(client, tile_images, prompt, max_tokens=2048, model=model)
                except Exception as exc:
                    pass_log.append("{} crop: {}".format(model, exc))
                    continue

                confirmed, uncertain = _parse_designator_lines(result)
                _record_readings(readings, confirmed, uncertain, parts_designators, evidence)
                for d in confirmed:
                    if d in still_missing:
                        schematic_designators.add(d)
                        still_missing.discard(d)
                        newly_found.add(d)
                uncertain_designators |= uncertain

        coverage = _compute_coverage(parts_designators, schematic_designators)
        pass_log.append("Pass {} ({} crop, {}): +{} new ({}), coverage {:.0f}%".format(
            len(pass_log) + 1, grid_label, model, len(newly_found),
            ", ".join(sorted(newly_found)) if newly_found else "none",
            coverage,
        ))

    pass_log.append("Stronger-model calls: {}/{}".format(hard_calls, _hard_call_budget()))
    for designator in parts_designators:
        readings.setdefault(designator, {"status": "missing", "evidence": []})
    if not parts_complete:
        pass_log.append("Parts list extraction was incomplete; coverage is provisional and the baseline will be retried.")
    circuit_data.setdefault("name", "{} ({})".format(board_id, manual_dir.name))
    for field in ("components", "nets", "functionalBlocks"):
        circuit_data.setdefault(field, [])
    circuit_data["schematicReadings"] = {
        "version": 1, "updatedAt": datetime.now().astimezone().isoformat(),
        "settings": _reading_settings(), "sources": sources,
        "schematicImages": [path.name for path in schematic_images],
        "partsListPage": parts_list_page, "partsDesignators": sorted(parts_designators),
        "partsComplete": parts_complete,
        "matchedPages": matched_pages, "designators": readings,
        "uncertainReadings": sorted(uncertain_designators),
    }
    try:
        _save_circuit_json(manual_dir, board_id, circuit_data)
        pass_log.append("Saved per-designator readings and source hashes to circuit JSON.")
    except OSError as exc:
        pass_log.append("Could not save readings: {}".format(exc))
    if client is None and still_missing:
        pass_log.append("ANTHROPIC_API_KEY not set; unresolved readings need a vision retry.")

    found = parts_designators & schematic_designators
    remaining_missing = parts_designators - schematic_designators

    maybe_found = set()
    still_missing_final = set()
    for m in remaining_missing:
        matched = False
        for u in uncertain_designators:
            if _matches_uncertain(u, m):
                maybe_found.add("{} (possibly read as {})".format(m, u))
                matched = True
                break
        if not matched:
            still_missing_final.add(m)

    lines = []
    lines.append("# Cross-Check: {} schematic vs parts list".format(board_id))
    lines.append("")
    lines.append("Parts list source: {} ({} page(s))".format(
        ", ".join(matched_pages), len(matched_pages),
    ))
    lines.append("Schematic source: {} image(s)".format(len(schematic_images)))
    lines.append("")

    lines.append("## Scan Passes")
    for entry in pass_log:
        lines.append("- {}".format(entry))
    lines.append("")

    lines.append("## Summary")
    lines.append("- Parts list designators: **{}**".format(len(parts_designators)))
    lines.append("- Readable on schematic: **{}**".format(len(found)))
    lines.append("- Uncertain reads: **{}**".format(len(uncertain_designators)))
    lines.append("- Still missing: **{}**".format(len(still_missing_final)))
    lines.append("- Final coverage: **{:.0f}%**".format(coverage))
    lines.append("")

    if still_missing_final:
        by_type: dict[str, list[str]] = {}
        for d in sorted(still_missing_final):
            prefix = re.match(r"[A-Z]+", d)
            key = prefix.group() if prefix else "OTHER"
            by_type.setdefault(key, []).append(d)

        lines.append("## Still Missing After All Passes")
        lines.append("")
        for prefix in sorted(by_type):
            lines.append("- **{}**: {}".format(prefix, ", ".join(sorted(by_type[prefix]))))
        lines.append("")

    if maybe_found:
        lines.append("## Uncertain Matches")
        for item in sorted(maybe_found):
            lines.append("- {}".format(item))
        lines.append("")

    if coverage >= COVERAGE_TARGET:
        lines.append("**Verdict**: Label coverage target met ({:.0f}% >= {}%). Values and connections still need verification.".format(
            coverage, COVERAGE_TARGET,
        ))
    else:
        lines.append("**Verdict**: {:.0f}% coverage after all passes. {} designator(s) remain unreadable — these may require manual inspection of the original PDF.".format(
            coverage, len(remaining_missing),
        ))

    return "\n".join(lines)


@mcp.tool()
def generate_netlist(manual_name: str, board_id: str, save_json: bool = True) -> str:
    """Trace connections on a schematic and produce a validated SPICE netlist.

    Uses Claude vision with upright orientation, lossless PNG encoding, prompt-cached
    overview pages, component-centered crops, overlapping tile refinement, multi-terminal
    SPICE parsing, and electrical sanity checks (short/dangling-net detection).

    Requires ANTHROPIC_API_KEY environment variable.

    Args:
        manual_name: Manual directory name (e.g. 'sx-750-service-manual').
        board_id: Board assembly ID (e.g. 'AWH-046', 'P800', 'ALL').
        save_json: If True, write the updated circuit JSON to _circuits/<board_id>.json.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return "Error: ANTHROPIC_API_KEY not set. Required for vision analysis."

    manual_dir = _find_manual_dir(manual_name)
    if not manual_dir:
        return "Manual '{}' not found. Use list_manuals to see available manuals.".format(manual_name)

    def _progress(msg):
        print(msg, file=sys.stderr, flush=True)

    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    pass_log = []

    # --- Step 1: Gather context ---
    _progress("Step 1/4: Loading circuit context for {}...".format(board_id))
    circuit_data = _load_circuit_json(manual_dir, board_id)
    theory_context = _build_theory_context(circuit_data) if circuit_data else ""

    known_components = set()
    if circuit_data:
        for c in circuit_data.get("components", []):
            known_components.add(c["designator"].upper())
        _progress("Found {} known components from circuit data".format(len(known_components)))
    else:
        _progress("No existing circuit data — will create from scratch")

    schematic_images = _board_schematic_images(manual_dir, board_id)
    if not schematic_images:
        return "No schematic images found for board '{}'. Check the board ID (or use board_id='ALL').".format(board_id)

    _progress("Found {} schematic image(s) for {}".format(len(schematic_images), board_id))
    cache = _cached_readings(circuit_data, schematic_images)
    readings = cache.get("designators", {})
    for sch_path in schematic_images:
        for designator, evidence in _native_designators(sch_path).items():
            for source in evidence:
                _record_readings(readings, {designator}, set(), set(), source)
        for designator, hints in _ocr_location_hints(sch_path).items():
            entry = readings.setdefault(designator, {"status": "missing", "evidence": []})
            for h_ev in hints:
                if h_ev not in entry["evidence"]:
                    entry["evidence"].append(h_ev)
    known_components |= set(cache.get("partsDesignators", [])) | {
        name for name, entry in readings.items() if entry.get("status") != "missing"
    }
    if readings:
        label_context = "\n".join("{}: {}".format(name, entry["status"]) for name, entry in sorted(readings.items()))
        theory_context += "\nPrior label readings (not verified connections):\n" + label_context
        pass_log.append("Reused {} label readings; tracing connections independently.".format(len(readings)))

    # --- Pass 1: Full image netlist extraction ---
    _progress("Step 2/4: Pass 1 — analyzing full schematic image(s)...")
    all_entries = []
    netted_designators = set()

    for i, sch_path in enumerate(schematic_images):
        _progress("Pass 1: Analyzing image {}/{} ({})...".format(i + 1, len(schematic_images), sch_path.name))
        try:
            enh_data, enh_mime, _, _, _ = _image_for_vision(sch_path, enhance=True, auto_rotate=True)
            orig_data, orig_mime, _, _, _ = _image_for_vision(sch_path, enhance=False, auto_rotate=True)
        except Exception:
            continue

        prompt = _NETLIST_EXTRACTION_PROMPT.format(theory_context) + _page_text_context(sch_path)
        prompt += "\nImages show the same page: original first, enhanced second. Only trace visible wires, not expected circuit topology."
        try:
            # Wire tracing is the hardest vision task here: use the analysis-tier model, not the triage model.
            result = _vision_call(
                client, [(orig_data, orig_mime), (enh_data, enh_mime)], prompt, max_tokens=4096, model=ANALYSIS_MODEL,
            )
        except Exception as exc:
            pass_log.append("Pass 1: Vision error on {}: {}".format(sch_path.name, exc))
            _progress("Pass 1: Vision error on {}: {}".format(sch_path.name, exc))
            continue

        entries, _ = _parse_spice_lines(result)
        all_entries = _merge_spice_entries(all_entries, _scope_spice_entries(entries, "p{}".format(i + 1)))
        netted_designators = _resolved_designators(all_entries)
        _progress("Pass 1: Found {} connections so far".format(len(all_entries)))

    known_components |= {_bare_designator(entry["designator"]) for entry in all_entries}
    coverage = _compute_coverage(known_components, netted_designators) if known_components else 0
    still_missing = known_components - netted_designators
    pass1_msg = "Pass 1 (full image): netted {}/{} components, coverage {:.0f}%".format(
        len(known_components & netted_designators) if known_components else len(netted_designators),
        len(known_components) if known_components else "?",
        coverage,
    )
    pass_log.append(pass1_msg)
    _progress(pass1_msg)

    # --- Pass 2+: Progressive tile crop refinement (with prompt-cached overview) ---
    _progress("Step 3/4: Tile refinement passes ({} missing)...".format(len(still_missing)))
    hard_calls = 0
    passes = [(grid, False) for grid in CROP_GRIDS] + [(CROP_GRIDS[-1], True)]
    for grid_idx, (grid, hard) in enumerate(passes):
        if coverage >= COVERAGE_TARGET or not still_missing:
            _progress("Coverage target met or no missing components — skipping tile passes")
            break

        newly_found = set()
        model = HARD_VISION_MODEL if hard else VISION_MODEL
        grid_label = "{}x{}".format(grid[0], grid[1])
        _progress("Pass {} ({} crop): scanning for {} missing components...".format(
            grid_idx + 2, grid_label, len(still_missing)))

        for image_index, sch_path in enumerate(schematic_images, 1):
            try:
                tiles = list(_refinement_tiles(sch_path, grid, still_missing, readings, hard=hard))
                overview_data, overview_mime, _, _, _ = _image_for_vision(sch_path, enhance=False, auto_rotate=True)
            except Exception:
                continue

            for tile_idx, tile_images, evidence in tiles:
                if not still_missing or (hard and hard_calls >= _hard_call_budget()):
                    break

                _progress("Pass {} tile {}/{}: {} still missing...".format(
                    grid_idx + 2, tile_idx + 1, len(tiles), len(still_missing)))
                prompt = _TARGETED_NET_PROMPT.format(
                    "\n".join(sorted(still_missing)),
                )
                prompt += "\nFirst image: full original page. Remaining images: the target crop"
                prompt += " (original then enhanced)." if hard else " (enhanced)."
                prompt += "\nCrop bounds in normalized original-page coordinates: {}".format(evidence["bbox"])
                prompt += "\nExisting net names (reuse only when visibly connected):\n" + "\n".join(
                    entry["raw"] for entry in all_entries if _resolved_designators([entry])
                )
                prompt += "\nNew anonymous crop-local nodes must have a ? suffix; their global connection is unresolved."
                if hard:
                    hard_calls += 1
                try:
                    result = _vision_call(
                        client,
                        [(overview_data, overview_mime, True)] + tile_images,
                        prompt,
                        max_tokens=2048,
                        model=model,
                    )
                except Exception as exc:
                    pass_log.append("{} crop: {}".format(model, exc))
                    continue

                entries, _ = _parse_spice_lines(result)
                entries = _scope_spice_entries(entries, "p{}_g{}_t{}".format(image_index, grid_idx, tile_idx), tile=True)
                for entry in entries:
                    bare = _bare_designator(entry["designator"])
                    if bare in still_missing:
                        all_entries = _merge_spice_entries(all_entries, [entry])
                        if _resolved_designators([entry]):
                            netted_designators.add(bare)
                            still_missing.discard(bare)
                            newly_found.add(bare)

        coverage = _compute_coverage(known_components, netted_designators)
        pass_msg = "Pass {} ({} crop, {}): +{} new ({}), coverage {:.0f}%".format(
            len(pass_log) + 1, grid_label, model, len(newly_found),
            ", ".join(sorted(newly_found)) if newly_found else "none",
            coverage,
        )
        pass_log.append(pass_msg)
        _progress(pass_msg)

    pass_log.append("Stronger-model calls: {}/{}".format(hard_calls, _hard_call_budget()))

    # --- Electrical sanity validation ---
    all_entries, sanity_warnings = _validate_spice_entries(all_entries)
    netted_designators = _resolved_designators(all_entries)
    still_missing = known_components - netted_designators
    coverage = _compute_coverage(known_components, netted_designators) if known_components else 0

    # --- Save updated JSON ---
    _progress("Step 4/4: Saving circuit JSON...")
    json_saved = False
    resolved_entries = [entry for entry in all_entries if _resolved_designators([entry])]
    if save_json and resolved_entries:
        try:
            if circuit_data:
                updated = _spice_to_circuit_json(resolved_entries, circuit_data)
            else:
                updated = _spice_entries_to_standalone_json(resolved_entries, board_id, manual_dir.name)
            out_path = _save_circuit_json(manual_dir, board_id, updated)
            json_saved = True
            _progress("Saved circuit JSON: {}".format(out_path.name))
        except Exception as exc:
            pass_log.append("Could not save circuit JSON: {}".format(exc))
            _progress("Error saving JSON: {}".format(exc))

    # --- Build SPICE output ---
    spice_lines = ["* SPICE Netlist: {} ({})".format(board_id, manual_dir.name)]
    spice_lines.append("* Generated by service-manual-reader vision analysis")
    spice_lines.append("* DRAFT: verify values, pin identities, and junctions against the original before use.")
    spice_lines.append("*")
    for entry in all_entries:
        spice_lines.append(entry["raw"] if _resolved_designators([entry]) else "* UNRESOLVED: " + entry["raw"])
    spice_lines.append(".END")
    spice_text = "\n".join(spice_lines)

    # --- Build report ---
    report = []
    report.append("# Netlist: {} ({})".format(board_id, manual_dir.name))
    report.append("")
    report.append("## Scan Passes")
    for entry in pass_log:
        report.append("- {}".format(entry))
    report.append("")

    report.append("## Summary")
    report.append("Draft connectivity only. Cached label confidence is not electrical verification.")
    report.append("- Components in circuit data: **{}**".format(len(known_components) if known_components else "N/A"))
    report.append("- Components with connections traced: **{}**".format(len(netted_designators)))
    report.append("- Final coverage: **{:.0f}%**".format(coverage))
    if json_saved:
        report.append("- Circuit JSON updated: `_circuits/{}.json`".format(_safe_filename(board_id.upper())))
    report.append("")

    if sanity_warnings:
        report.append("## Sanity Check Warnings")
        for w in sanity_warnings:
            report.append("- {}".format(w))
        report.append("")

    if still_missing:
        report.append("## Unresolved Components")
        for d in sorted(still_missing):
            report.append("- {}".format(d))
        report.append("")

    report.append("## SPICE Netlist")
    report.append("```spice")
    report.append(spice_text)
    report.append("```")

    return "\n".join(report)


# ---------------------------------------------------------------------------
# Board Photo Schematic Reconstruction (Both Sides, Multi-Angle, No Manual)
# ---------------------------------------------------------------------------

_MAX_BOARD_PHOTOS = 16
_TOP_FILENAME_TOKENS = frozenset({
    "top", "front", "comp", "component", "components", "parts",
    "silk", "silkscreen", "upper", "face",
})
_BOTTOM_FILENAME_TOKENS = frozenset({
    "bottom", "bot", "back", "rear", "solder", "copper",
    "trace", "traces", "underside", "under", "foil",
})
_OVERHEAD_FILENAME_TOKENS = frozenset({
    "overhead", "straight", "full", "overview", "main", "flat", "ortho",
})
_OBLIQUE_FILENAME_TOKENS = frozenset({
    "angle", "angled", "oblique", "side", "tilt", "tilted",
    "closeup", "close", "detail", "macro", "zoom", "edge",
})

_PHOTO_INVENTORY_PROMPT = """\
You are an expert electronics reverse-engineering technician constructing a \
schematic from photographs of a physical PCB alone (no service manual exists).

Examine ALL provided board photographs carefully — cross-referencing overhead, \
oblique/angled, close-up, and both-sides views — and produce a complete \
component inventory plus top-to-bottom geometric registration.

MULTI-ANGLE & BOTH-SIDES INSPECTION RULES:
1. **Cross-reference every angle**:
   - Use the primary overhead TOP photo to establish normalized board coordinates \
[x, y] (0.0=left/top, 1.0=right/bottom) and grid cell (A1..D4: columns A-D left \
to right, rows 1-4 top to bottom).
   - Use oblique/angled and close-up TOP photos to read markings hidden from \
straight above: side printing on tall electrolytic/film capacitors (uF & V), \
TO-92 / TO-220 / TO-126 transistor face markings, resistor color bands, trimmer \
markings, relay coil ratings, and connector pin labels.
   - Decode 4-band and 5-band resistor color codes from the RGB colors. Record \
the exact color bands observed in "markings_observed". If lighting/glare makes \
any band ambiguous (e.g. brown vs red vs orange), append "?" to the value!
   - Also inspect BOTTOM photos for underside SMD or through-hole components \
(e.g. slide switches, jacks, or pots mounted on the solder side), wire jumpers, \
bodge/rework wires, lifted traces, or copper labels. If photos show different \
repair stages (e.g. before/after recap), note changes in "damage_or_rework_notes".
   - If vertical daughterboards / COB modules are soldered to the board, include \
each module as a multi-pin component (type "module" or "ic") with its header pins.
   - Look closely for DIP IC pin-1 markers (semicircle end notch or molded circular \
dot on the package body) and note pin 1's position in "pinout_note". Always list \
explicit pin arrays (e.g. ["1","2",...,"16"]), NEVER summary strings like ["1-16"] or ["edge pins"].
   - If the board has NO silkscreen designators, assign systematic provisional \
designators (R1, R2, C1, Q1, D1, IC1, J1...) ordered left-to-right, top-to-bottom, \
and set "silkscreen_printed": false.
2. **Board-side geometric alignment (CRITICAL)**:
   - Compare physical landmarks visible from both sides (corner mounting holes, \
notches, multi-pin connectors, DIP IC footprints, large electrolytic pad pairs).
   - Determine the exact transform to map the RAW primary BOTTOM photo into the \
primary TOP photo's coordinate frame:
       step 1: rotate RAW bottom photo clockwise by "bottom_rotation_cw" (0, 90, 180, or 270)
       step 2: mirror along "recommended_flip_axis" ("horizontal" swaps left<->right; \
"vertical" swaps top<->bottom; "none" leaves unmirrored).
   - Note: flipping a physical PCB left-to-right like turning a book page requires \
"bottom_rotation_cw": 0 and "recommended_flip_axis": "horizontal".
3. **Layer & accuracy honesty**:
   - Estimate PCB construction ("single-sided", "double-sided", or \
"multi-layer-suspected" if you see dense vias ending with no visible surface \
traces or modern 4+ layer construction).
   - NEVER fabricate unreadable markings or part numbers. Append "?" (or use "?") \
and add an entry in "uncertainties" whenever a value, polarity, or pinout is \
obscured or ambiguous.

Respond with ONLY a SINGLE fenced ```json code block (no preamble or commentary). \
Keep JSON compact: put each component on one line, omit empty optional fields \
(only include "pinout_note" or "uncertainties" when non-empty; omit "silkscreen_printed" when true), \
and keep "markings_observed" concise (<10 words):
```json
{
  "board_summary": {
    "board_type": "Single-sided through-hole PCB",
    "layer_estimate": "single-sided",
    "multi_layer_warning": "",
    "circuit_function_hypothesis": "Short description of apparent circuit role",
    "silkscreen_present": true,
    "damage_or_rework_notes": []
  },
  "alignment": {
    "recommended_flip_axis": "horizontal",
    "bottom_rotation_cw": 0,
    "landmarks": ["Mounting hole top-left matches raw bottom top-right"],
    "photo_roles": [
      {"photo": "filename.jpg", "side": "top", "angle": "overhead"}
    ]
  },
  "components": [
    {"designator": "R1", "type": "resistor", "value": "4.7k", "markings_observed": "yel-vio-red-gold", "package": "axial", "side": "top", "position": [0.24, 0.31], "grid_cell": "A2", "pins": ["1", "2"], "confidence": "high"}
  ],
  "power_rails_and_connectors": [
    "J1: 3-pin header at A4 (red, white, blue wires)"
  ],
  "functional_blocks": [
    {"id": "power_supply", "name": "Power Supply", "description": "Filtering", "color": "red", "componentIDs": ["J1", "C1"]}
  ]
}
```
Valid component "type" values: resistor, potentiometer, capacitor, \
capacitor_electrolytic, inductor, diode, zener, led, transistor_npn, \
transistor_pnp, transistor, mosfet, ic, module, connector, fuse, switch, relay, \
transformer, crystal, jumper, test_point, component.
Valid block "color" values: red, blue, green, orange, purple, yellow, teal, slate."""


_PHOTO_TRACE_PROMPT = """\
You are an expert electronics reverse-engineering technician tracing copper PCB \
tracks across aligned component-side and solder-side photographs to produce a \
validated SPICE netlist.

COORDINATE SYSTEM (CRITICAL):
- Image 1 is a SIDE-BY-SIDE aligned comparison with matching A1–D4 grid cells: \
TOP (component side) on the LEFT, and ALIGNED BOTTOM (solder side, geometrically \
mirrored/rotated into the exact same coordinate frame + copper enhanced) on the RIGHT.
- A through-hole component at cell B2 (x=0.35, y=0.40) on the LEFT half has its \
solder pads at the **EXACT SAME cell B2 (x=0.35, y=0.40)** on the RIGHT half!
- Additional full-resolution enhanced and raw aligned bottom views follow so you \
can zoom into fine tracks and distinguish real copper from glare.

COMPONENT INVENTORY FROM PASS 1:
<<INVENTORY>>

STEP-BY-STEP COPPER-TRACING METHOD:
1. **Copper Islands FIRST (do NOT wait for silkscreen rail names!)**:
   - Scan the aligned bottom copper side and list every distinct continuous copper \
island/bus/track you can visibly follow.
   - Assign each continuous copper island a clean net name: use GND or VCC/VEE when \
electrolytic cap '-' / '+' stripes or connector/switch layout make polarity clear, \
otherwise use clean physical net names (`BUS1`, `n1`, `n2`, `n3`, ...).
   - **CRITICAL DISTINCTION**: A continuous visible copper track connecting Pad A to \
Pad B IS a **CONFIRMED** electrical net (NO `?` suffix!), even if the board has no \
silkscreen labels or you don't yet know its DC voltage!
2. **Map each Pass 1 component's solder pads onto those copper islands**:
   - Use ONLY the exact designators from the Pass 1 inventory above — NEVER invent \
new duplicate designators or range entries like "R1-R16".
   - Follow each visible copper track from pad to pad across the aligned bottom view \
(and through component-side bare wire jumpers JP1/JP2, which bridge their two end pads!).
   - All pads physically touching the SAME continuous copper island MUST share the \
EXACT SAME net name (e.g. `BUS1`, `n1`, `n2`, ...).
   - NEVER emit lazy disconnected placeholder nets like `R1 nR1_1? nR1_2?` for pads \
whose copper tracks are visibly clear! Actually trace the copper!
3. **Honest uncertainty (targeted, NOT blanket)**:
   - Append `?` ONLY to a specific pin whose copper trace is genuinely occluded (e.g., \
hidden under a metal slide switch can, vertical daughterboard edge, flux/glare, or \
suspected inner PCB layer), and log a specific pad-to-pad DMM check for it.
   - Each terminal of a 2-pin passive (R, C, L, D) must connect to DIFFERENT nets \
unless a literal solder bridge is visible.
   - SPICE values must have NO spaces and no space before `?` (e.g. 4.7k, 470u, \
2SC1815, AS-516, 1N4148, 10k?, UNK).
   - Pin orders: transistor `Q1 col base emit NPN`; pot `VR1 cw wiper ccw 10k`; \
electrolytic `C1 pos neg 470u`; diode `D1 anode cathode 1N4148`; \
multi-pin IC/module/switch/connector `X_IC1 p1 p2 ... PART` (pin 1..N in order).

OUTPUT FORMAT — return ONLY TWO concise fenced blocks (a ```spice block and a compact ```json block, no prose outside the blocks):

```spice
* SPICE Netlist: <<BOARD_NAME>>
R1 BUS1 n1 4.7k
C1 n1 BUS1 470u
Q1 VCC n1 n2 NPN
X_IC1 n2 n3 n4 BUS1 n5 n6 n7 VCC AS-516
.END
```

```json
{
  "trace_notes": [
    "BUS1: wide copper strip across B2-D2 joins SW1.1, IC1.8, and C5.-"
  ],
  "unresolved_regions": ["B3"],
  "continuity_checks": [
    {"from": "M1 pin 1", "to": "IC1 pin 12", "reason": "Pad obscured by vertical module edge"}
  ],
  "component_updates": [
    {"designator": "R1", "value": "220k", "markings_observed": "red-red-yel-gold"}
  ]
}
```"""


_PHOTO_QUADRANT_REFINE_PROMPT = """\
You are refining a PCB-photo schematic reconstruction using high-resolution \
aligned crops of the **<<QUAD_LABEL>>** quadrant (normalized bounds <<QUAD_BBOX>>, board cells <<QUAD_CELLS>>).

IMAGES PROVIDED:
- Image 1: Full-board side-by-side gridded overview (TOP left | ALIGNED BOTTOM right).
- Image 2: High-resolution side-by-side 3x3 sub-gridded crop of THIS QUADRANT (TOP left | ALIGNED BOTTOM COPPER right).
- Images 3-4: Clean full-resolution ungridded TOP crop and ALIGNED BOTTOM copper crop for fine color-band and solder-pad reading.

TARGET PASS-1 COMPONENTS TO RESOLVE IN THIS QUADRANT (use ONLY these exact designators — do NOT invent new designators):
<<TARGETS>>

ALREADY RESOLVED NETLIST LINES (reuse these EXACT net names when a trace visibly connects to them):
<<EXISTING_NETS>>

INSTRUCTIONS:
1. Read exact resistor color bands, film cap codes (e.g. 103J = 10nF, 104J = 100nF), \
electrolytic values, and diode/transistor markings from the high-res TOP crop, and \
report every clarified value in `component_updates` AND in the SPICE line!
2. Trace visible continuous copper tracks between pads on the high-res ALIGNED BOTTOM \
crop. Any visibly continuous copper join is a CONFIRMED net (NO `?` suffix!) — reuse \
existing global net names (`BUS1`, `GND`, `VCC`, `n1`...) wherever continuous copper joins them.
3. Only keep `?` on pins genuinely hidden under components, glare, or solder blobs.
4. SPICE values must have NO spaces (never write "SPST ?").

Respond with ONLY a ```spice block for refined target components (or NONE_FOUND) and \
a compact ```json block for component value updates and remaining continuity checks:
```spice
R12 n3 n4 10k
```
```json
{
  "component_updates": [],
  "continuity_checks": []
}
```"""


def _coerce_photo_list(value: list[str] | str | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return [str(item).strip() for item in value if str(item).strip()]


def _natural_filename_key(path: Path) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _classify_photo_side_by_name(path: Path) -> str:
    tokens = set(re.findall(r"[a-z]+", path.stem.lower()))
    has_top = bool(tokens & _TOP_FILENAME_TOKENS)
    has_bottom = bool(tokens & _BOTTOM_FILENAME_TOKENS)
    if has_top and not has_bottom:
        return "top"
    if has_bottom and not has_top:
        return "bottom"
    return "additional"


def _order_primary_first(paths: list[Path], *, auto_discovered: bool = False) -> list[Path]:
    """Place the best straight-on overhead shot first when auto-discovered or when index 0 is oblique."""
    if len(paths) <= 1:
        return list(paths)

    def _score(idx_path: tuple[int, Path]) -> tuple[int, int]:
        idx, path = idx_path
        tokens = set(re.findall(r"[a-z]+", path.stem.lower()))
        is_overhead = bool(tokens & _OVERHEAD_FILENAME_TOKENS)
        is_oblique = bool(tokens & _OBLIQUE_FILENAME_TOKENS)
        if is_overhead and not is_oblique:
            rank = 0
        elif not is_oblique:
            rank = 1
        else:
            rank = 2
        return (rank, idx)

    if not auto_discovered:
        first_tokens = set(re.findall(r"[a-z]+", paths[0].stem.lower()))
        if not (first_tokens & _OBLIQUE_FILENAME_TOKENS):
            return list(paths)

    ordered = [p for _, p in sorted(enumerate(paths), key=_score)]
    return ordered


def _resolve_board_photos(
    top_photos: list[str] | str | None,
    bottom_photos: list[str] | str | None,
    additional_photos: list[str] | str | None,
    photo_dir: str,
) -> tuple[list[Path], list[Path], list[Path], list[str], list[str]]:
    """Validate, discover, classify, deduplicate, and cap board photos.

    Returns ``(top, bottom, additional, omitted_names, errors)``.
    """
    errors: list[str] = []
    seen: set[Path] = set()
    top: list[Path] = []
    bottom: list[Path] = []
    additional: list[Path] = []

    def _add_explicit(raw_items: list[str], bucket: list[Path]):
        for raw in raw_items:
            p = Path(raw).expanduser().resolve()
            if not p.exists():
                errors.append("Photo not found: {}".format(raw))
                continue
            if not p.is_file():
                errors.append("Not a file: {}".format(raw))
                continue
            if p.suffix.lower() not in BOARD_PHOTO_EXTENSIONS:
                errors.append("Unsupported image format '{}': {}".format(p.suffix or "none", p.name))
                continue
            if p not in seen:
                seen.add(p)
                bucket.append(p)

    _add_explicit(_coerce_photo_list(top_photos), top)
    _add_explicit(_coerce_photo_list(bottom_photos), bottom)
    _add_explicit(_coerce_photo_list(additional_photos), additional)

    auto_discovered = False
    if photo_dir.strip():
        d = Path(photo_dir).expanduser().resolve()
        if not d.exists() or not d.is_dir():
            errors.append("photo_dir not found or not a directory: {}".format(photo_dir))
        else:
            auto_discovered = True
            discovered = sorted(
                (p for p in d.iterdir() if p.is_file() and p.suffix.lower() in BOARD_PHOTO_EXTENSIONS and not p.name.startswith(".")),
                key=_natural_filename_key,
            )
            for p in discovered:
                resolved = p.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                side = _classify_photo_side_by_name(resolved)
                if side == "top":
                    top.append(resolved)
                elif side == "bottom":
                    bottom.append(resolved)
                else:
                    additional.append(resolved)

    top = _order_primary_first(top, auto_discovered=auto_discovered and not top_photos)
    bottom = _order_primary_first(bottom, auto_discovered=auto_discovered and not bottom_photos)

    # Enforce total cap while preserving balanced coverage across sides
    omitted: list[str] = []
    total = len(top) + len(bottom) + len(additional)
    if total > _MAX_BOARD_PHOTOS:
        # Allocate fair base quotas, then fill leftover budget round-robin
        keep_top = top[:6]
        keep_bot = bottom[:6]
        keep_add = additional[:4]
        rem_top = top[6:]
        rem_bot = bottom[6:]
        rem_add = additional[4:]
        budget = _MAX_BOARD_PHOTOS - (len(keep_top) + len(keep_bot) + len(keep_add))
        for src, dst in ((rem_top, keep_top), (rem_bot, keep_bot), (rem_add, keep_add)):
            while budget > 0 and src:
                dst.append(src.pop(0))
                budget -= 1
        omitted = [p.name for p in rem_top + rem_bot + rem_add]
        top, bottom, additional = keep_top, keep_bot, keep_add

    return top, bottom, additional, omitted, errors


def _extract_json_block(text: str) -> dict | None:
    """Extract the first valid JSON object from a vision response (fenced or inline)."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    for block in fenced:
        candidate = block.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def _extract_spice_block(text: str) -> str:
    """Extract the SPICE netlist block from a vision response without mixing in JSON."""
    if not text:
        return ""
    fenced = re.findall(r"```(?:spice|cir|netlist)\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return "\n".join(fenced)
    # Strip any fenced JSON blocks before falling back to line-based SPICE parsing
    stripped = re.sub(r"```json\s*\n.*?```", "", text, flags=re.DOTALL | re.IGNORECASE)
    return stripped


def _photo_encoding_limits(num_images: int) -> tuple[int, int]:
    if num_images <= 4:
        return 1800, 1_800_000
    if num_images <= 8:
        return 1500, 1_100_000
    return 1250, 650_000


def _local_silkscreen_ocr_hints(top_loaded: list[tuple[Path, PILImage.Image]]) -> tuple[list[str], list[str]]:
    """Run fast offline OCR on up to 2 top-side photos to hint silkscreen designators & IC markings."""
    if not top_loaded or not ocr_engine.ocr_enabled() or not ocr_engine.active_ocr_backend():
        return [], []
    desigs: set[str] = set()
    semis: set[str] = set()
    for _path, img in top_loaded[:2]:
        try:
            preview = img.copy()
            if max(preview.size) > 1800:
                preview.thumbnail((1800, 1800), PILImage.Resampling.LANCZOS)
            words = ocr_engine.recognize_text(preview, technical=True, word_level=True)
            joined = " ".join(w.get("text", "") for w in words if float(w.get("confidence", 0.0)) >= 0.40)
            desigs.update(ocr_engine.extract_designators_from_text(joined, expand_ranges=False))
            semis.update(ocr_engine.extract_semiconductors(joined))
        except Exception:
            continue
    return sorted(desigs), sorted(semis)


def _encode_pil_for_mcp(image: PILImage.Image, max_bytes: int = 750_000) -> ImageContent:
    """Encode an in-memory PIL image (e.g. rendered schematic PNG) for MCP ImageContent."""
    img = image.convert("RGB")
    max_raw = int(max_bytes / 1.34)
    for max_dim in (2000, 1600, 1200):
        resized = img
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            resized = img.resize(
                (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                PILImage.Resampling.LANCZOS,
            )
        buf = BytesIO()
        resized.save(buf, format="PNG", optimize=True)
        if buf.tell() <= max_raw:
            return _make_image_content(base64.standard_b64encode(buf.getvalue()).decode("ascii"), "image/png")

    for max_dim, qual in ((1600, 86), (1200, 80), (900, 72)):
        resized = img
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            resized = img.resize(
                (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                PILImage.Resampling.LANCZOS,
            )
        buf = BytesIO()
        resized.save(buf, format="JPEG", quality=qual, optimize=True)
        if buf.tell() <= max_raw or max_dim == 900:
            return _make_image_content(base64.standard_b64encode(buf.getvalue()).decode("ascii"), "image/jpeg")
    raise RuntimeError("Failed to encode schematic image for MCP")


def _default_pins_for_type(comp_type: str, raw_pins: list | None) -> list[dict]:
    if raw_pins:
        result = []
        for p in raw_pins:
            pid = str(p.get("id", "") if isinstance(p, dict) else p).strip()
            if not pid:
                continue
            # Expand summary range strings like "1-16" or "1..8" into explicit pin IDs
            range_m = re.fullmatch(r"(\d+)\s*(?:-|\.\.|~|to)\s*(\d+)", pid, re.IGNORECASE)
            if range_m:
                start, end = int(range_m.group(1)), int(range_m.group(2))
                if 1 <= start < end <= 64:
                    for n in range(start, end + 1):
                        result.append({"id": str(n), "label": "", "netID": ""})
                    continue
            # Ignore non-pin descriptive placeholders like "edge pins" or "2 leads"
            if " " in pid and len(pid) > 5:
                continue
            result.append({"id": pid, "label": "", "netID": ""})
        if result:
            return result
    t = (comp_type or "").lower()
    if t in {"transistor", "transistor_npn", "transistor_pnp"}:
        return [{"id": "C", "label": "", "netID": ""}, {"id": "B", "label": "", "netID": ""}, {"id": "E", "label": "", "netID": ""}]
    if t == "mosfet":
        return [{"id": "D", "label": "", "netID": ""}, {"id": "G", "label": "", "netID": ""}, {"id": "S", "label": "", "netID": ""}]
    if t == "potentiometer":
        return [{"id": "1", "label": "", "netID": ""}, {"id": "W", "label": "", "netID": ""}, {"id": "3", "label": "", "netID": ""}]
    if t == "capacitor_electrolytic":
        return [{"id": "+", "label": "", "netID": ""}, {"id": "-", "label": "", "netID": ""}]
    if t in {"diode", "zener", "led"}:
        return [{"id": "A", "label": "", "netID": ""}, {"id": "K", "label": "", "netID": ""}]
    if t == "test_point":
        return [{"id": "1", "label": "", "netID": ""}]
    return [{"id": "1", "label": "", "netID": ""}, {"id": "2", "label": "", "netID": ""}]


_EXTERNAL_OR_RAIL_NET_RE = re.compile(
    r"^(?:[ADP]?GND\d*|GROUND|0|COM|CHASSIS|EARTH|V(?:CC|DD|EE|SS|IN|OUT|BAT|BUS|REG|REF)\w*|"
    r"[+-]\d+(?:\.\d+)?V\w*|[+-]B\d*|BUS\d*|PWR\w*|AC_?IN\d*|SPK\w*|SPEAKER\w*|SIG_?\w*|AUDIO\w*|IN\d*|OUT\d*)$",
    re.IGNORECASE,
)


def _demote_isolated_stub_nets(entries: list[dict]) -> tuple[list[dict], list[str]]:
    """Demote 'resolved' entries whose pins only reference single-pin per-component stub nets.

    Prevents disconnected placeholder nets like ``R5 n_r5a n_r5b 33k`` (where neither
    node connects to any other component pin) from falsely counting as traced connectivity.
    """
    pin_counts: dict[str, int] = defaultdict(int)
    for entry in entries:
        if not _resolved_designators([entry]):
            continue
        for node in entry["nodes"]:
            pin_counts[node.upper()] += 1

    cleaned: list[dict] = []
    warnings: list[str] = []
    demoted: list[str] = []
    for entry in entries:
        if not _resolved_designators([entry]):
            cleaned.append(entry)
            continue
        bare = _bare_designator(entry["designator"])
        nodes = entry["nodes"]
        # If EVERY pin on a resolved component is a singleton non-rail/non-external net,
        # no actual trace connection to any other component was established.
        all_isolated = bool(nodes) and all(
            pin_counts[n.upper()] == 1 and not _EXTERNAL_OR_RAIL_NET_RE.match(n)
            for n in nodes
        )
        if all_isolated:
            flagged = [n.rstrip("?") + "?" for n in nodes]
            cleaned.append(dict(entry, nodes=flagged, raw="{} {} {}".format(
                entry["designator"], " ".join(flagged), entry["value"],
            )))
            demoted.append(bare)
        else:
            cleaned.append(entry)

    if demoted:
        warnings.append(
            "Demoted {} component(s) with only isolated single-pin stub nets (no traced join to another component): {}".format(
                len(demoted), ", ".join(sorted(demoted)),
            )
        )
    return cleaned, warnings


def _build_photo_circuit_json(
    board_name: str,
    inventory: dict,
    resolved_entries: list[dict],
    unresolved_entries: list[dict],
    metadata: dict,
) -> dict:
    """Assemble _circuits/<BOARD_ID>.json compatible with 3D rendering and schematic rendering."""
    slug = _slugify_name(board_name) or "reconstructed-board"
    summary = inventory.get("board_summary", {}) if isinstance(inventory, dict) else {}

    # Build functional block map
    raw_blocks = inventory.get("functional_blocks", []) if isinstance(inventory, dict) else []
    comp_to_block: dict[str, str] = {}
    blocks_clean: list[dict] = []
    for idx, blk in enumerate(raw_blocks or []):
        if not isinstance(blk, dict):
            continue
        blk_id = _slugify_name(str(blk.get("id") or blk.get("name") or "block_{}".format(idx + 1))).replace("-", "_")
        cids = [_bare_designator(str(c)) for c in blk.get("componentIDs", []) if str(c).strip()]
        for cid in cids:
            comp_to_block.setdefault(cid, blk_id)
        blocks_clean.append({
            "id": blk_id,
            "name": str(blk.get("name") or blk_id),
            "description": str(blk.get("description") or ""),
            "color": str(blk.get("color") or "slate").lower(),
            "componentIDs": cids,
        })

    # Normalize inventoried components
    components_by_id: dict[str, dict] = {}
    raw_comps = inventory.get("components", []) if isinstance(inventory, dict) else []
    for raw in raw_comps or []:
        if not isinstance(raw, dict):
            continue
        desig = _bare_designator(str(raw.get("designator", "")))
        if not desig:
            continue
        ctype = str(raw.get("type") or "component").strip().lower()
        pos_raw = raw.get("position")
        board_pos = None
        pos_3d = [0.0, 0.0, 0.0]
        side = str(raw.get("side") or "top").strip().lower()
        if isinstance(pos_raw, (list, tuple)) and len(pos_raw) >= 2:
            try:
                bx = max(0.0, min(1.0, float(pos_raw[0])))
                by = max(0.0, min(1.0, float(pos_raw[1])))
                board_pos = [round(bx, 4), round(by, 4)]
                pos_3d = [round(bx * 2.0 - 1.0, 3), round(1.0 - by * 2.0, 3), -0.05 if side == "bottom" else 0.0]
            except (TypeError, ValueError):
                pass
        comp_obj = {
            "designator": desig,
            "id": desig,
            "type": ctype,
            "value": str(raw.get("value") or "").strip(),
            "description": str(raw.get("pinout_note") or raw.get("package") or "").strip(),
            "functionalBlock": comp_to_block.get(desig, ""),
            "position": pos_3d,
            "boardPosition": board_pos,
            "gridCell": str(raw.get("grid_cell") or "").strip().upper(),
            "package": str(raw.get("package") or "").strip(),
            "side": side,
            "silkscreenPrinted": bool(raw.get("silkscreen_printed", True)),
            "markingsObserved": str(raw.get("markings_observed") or "").strip(),
            "sourcePhotos": list(raw.get("source_photos") or []),
            "confidence": str(raw.get("confidence") or "medium").strip().lower(),
            "uncertainties": list(raw.get("uncertainties") or []),
            "pins": _default_pins_for_type(ctype, raw.get("pins")),
        }
        components_by_id[desig] = comp_obj

    base_circuit = {
        "id": slug.replace("-", "_"),
        "name": board_name.strip(),
        "description": str(summary.get("circuit_function_hypothesis") or "Reconstructed from PCB board photographs"),
        "components": list(components_by_id.values()),
        "functionalBlocks": blocks_clean,
        "nets": [],
    }

    # Backfill missing/uncertain component values from any specific SPICE value read in Pass 2/3
    generic_models = {
        "NPN", "PNP", "D", "DIODE", "CONN", "SW", "SWITCH", "SLIDESW",
        "RELAY", "IC", "MODULE", "TP", "JUMPER", "SPEAKER", "SPST", "SPDT", "UNK", "UNKNOWN", "0",
    }
    spice_vals = {
        _bare_designator(e["designator"]): e["value"]
        for e in (resolved_entries + unresolved_entries)
        if e.get("value") and "?" not in e["value"] and e["value"].upper() not in generic_models
    }
    for comp in base_circuit["components"]:
        cur_val = str(comp.get("value") or "").strip()
        sv = spice_vals.get(comp["designator"].upper())
        if sv and (not cur_val or "?" in cur_val or cur_val.upper() == "UNK"):
            comp["value"] = sv

    # Apply ONLY resolved SPICE entries to saved circuit connectivity (same safety invariant as generate_netlist)
    if resolved_entries:
        circuit = _spice_to_circuit_json(resolved_entries, base_circuit)
    else:
        circuit = base_circuit

    # Ensure every component discovered only in SPICE still has an 'id' and 'position'
    for comp in circuit.get("components", []):
        comp.setdefault("id", comp["designator"])
        comp.setdefault("position", [0.0, 0.0, 0.0])
        comp.setdefault("functionalBlock", comp_to_block.get(comp["designator"].upper(), ""))

    circuit["photoReconstruction"] = dict(
        metadata,
        unresolvedEntries=[entry["raw"] for entry in unresolved_entries],
    )
    return circuit


def _format_inventory_for_trace(inventory: dict) -> str:
    """Format Pass 1 component inventory concisely for Pass 2 copper trace tracing."""
    comps = inventory.get("components", []) if isinstance(inventory, dict) else []
    lines = []
    if comps:
        lines.append("COMPONENTS ({}):".format(len(comps)))
        for c in comps:
            if not isinstance(c, dict):
                continue
            desig = _bare_designator(str(c.get("designator", "")))
            if not desig:
                continue
            ctype = c.get("type", "component")
            val = c.get("value", "?")
            cell = c.get("grid_cell", "?")
            pos = c.get("position")
            pos_str = "({:.2f},{:.2f})".format(float(pos[0]), float(pos[1])) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else ""
            pins = ",".join(str(p) for p in (c.get("pins") or []))
            side = c.get("side", "top")
            note = " | {}".format(c["pinout_note"]) if c.get("pinout_note") else ""
            lines.append("  {} [{} @ {} {} side={}]: {} val={} pins=[{}]{}".format(
                desig, c.get("package", ""), cell, pos_str, side, ctype, val, pins, note,
            ))
    rails = inventory.get("power_rails_and_connectors", []) if isinstance(inventory, dict) else []
    if rails:
        lines.append("\nVISIBLE CONNECTORS & RAILS:")
        for r in rails:
            lines.append("  - {}".format(r))
    return "\n".join(lines) if lines else "(No pre-inventoried components — inventory and trace directly from the photos.)"


def _promote_classified_extras(
    top_loaded: list[tuple[Path, PILImage.Image]],
    bottom_loaded: list[tuple[Path, PILImage.Image]],
    extra_loaded: list[tuple[Path, PILImage.Image]],
    photo_roles: list | None,
) -> tuple[int, int]:
    """Promote Pass 1 vision-classified additional photos into top_loaded / bottom_loaded.

    Enables zero-renaming workflows (e.g. raw IMG_4021.HEIC camera rolls in photo_dir)
    where Pass 1 determines which photos are top vs bottom and overhead vs oblique.
    """
    if not extra_loaded or not photo_roles:
        return 0, 0

    role_by_name: dict[str, dict] = {}
    for entry in photo_roles:
        if isinstance(entry, dict) and entry.get("photo"):
            name = Path(str(entry["photo"]).strip()).name.lower()
            role_by_name[name] = entry

    promoted_top: list[tuple[int, Path, PILImage.Image]] = []
    promoted_bot: list[tuple[int, Path, PILImage.Image]] = []
    remaining: list[tuple[Path, PILImage.Image]] = []

    for p, img in extra_loaded:
        role = role_by_name.get(p.name.lower())
        if not role:
            remaining.append((p, img))
            continue
        side = str(role.get("side") or "").strip().lower()
        angle = str(role.get("angle") or "").strip().lower()
        prio = 0 if "overhead" in angle or "straight" in angle or "flat" in angle else 1
        if side in {"top", "component", "front"}:
            promoted_top.append((prio, p, img))
        elif side in {"bottom", "solder", "copper", "back"}:
            promoted_bot.append((prio, p, img))
        else:
            remaining.append((p, img))

    promoted_top.sort(key=lambda item: item[0])
    promoted_bot.sort(key=lambda item: item[0])

    if not top_loaded and promoted_top:
        top_loaded.extend((p, img) for _, p, img in promoted_top)
    else:
        for _, p, img in promoted_top:
            top_loaded.append((p, img))

    if not bottom_loaded and promoted_bot:
        bottom_loaded.extend((p, img) for _, p, img in promoted_bot)
    else:
        for _, p, img in promoted_bot:
            bottom_loaded.append((p, img))

    extra_loaded[:] = remaining
    return len(promoted_top), len(promoted_bot)


def _apply_component_updates(inventory: dict, updates: list | None) -> int:
    """Merge component value/marking clarifications from Pass 2 or Pass 3 into inventory."""
    if not updates or not isinstance(inventory, dict):
        return 0
    comps = inventory.setdefault("components", [])
    by_id = {_bare_designator(str(c.get("designator", ""))): c for c in comps if isinstance(c, dict)}
    applied = 0
    for upd in updates:
        if not isinstance(upd, dict):
            continue
        desig = _bare_designator(str(upd.get("designator", "")))
        # Reject range summaries like "R1-R16" or malformed multi-word notes
        if not desig or " " in desig or re.fullmatch(r"[A-Z]+\d+-[A-Z]*\d+", desig):
            continue
        target = by_id.get(desig)
        new_val = str(upd.get("value") or "").strip()
        if target is None:
            # Don't create phantom components for "UNK" summary entries
            if new_val.upper() in {"", "?", "UNK", "UNKNOWN"}:
                continue
            new_comp = dict(upd, designator=desig)
            comps.append(new_comp)
            by_id[desig] = new_comp
            applied += 1
            continue
        old_val = str(target.get("value") or "").strip()
        # Only overwrite if new value is genuinely informative (not UNK/?)
        if new_val and new_val.upper() not in {"UNK", "UNKNOWN"} and (
            not old_val or "?" in old_val or ("?" not in new_val and old_val.upper() == "UNK")
        ):
            target["value"] = new_val
            if "?" not in new_val and target.get("confidence") == "low":
                target["confidence"] = "medium"
            applied += 1
        if upd.get("markings_observed"):
            prev = str(target.get("markings_observed") or "").strip()
            extra = str(upd["markings_observed"]).strip()
            if extra and extra not in prev:
                target["markings_observed"] = "{}; {}".format(prev, extra) if prev else extra
        if upd.get("pinout_note"):
            target["pinout_note"] = str(upd["pinout_note"]).strip()
    return applied


@mcp.tool()
def construct_schematic_from_photos(
    board_name: str,
    top_photos: list[str] | None = None,
    bottom_photos: list[str] | None = None,
    additional_photos: list[str] | None = None,
    photo_dir: str = "",
    flip_axis: str = "auto",
    board_notes: str = "",
    manual_name: str = "",
    detail_crops: bool = True,
    render_schematic: bool = True,
    save_output: bool = True,
    model: str = "",
) -> list:
    """Construct a schematic, BOM, SPICE netlist, and circuit JSON from PCB board photos alone.

    Reverse-engineers a circuit without any service manual by combining both sides
    (component top + solder/copper bottom) across multiple camera angles (overhead,
    oblique/angled views for tall capacitor/transistor markings, close-ups, and
    raking-light/backlit copper shots).

    Pipeline:
      1. EXIF-aware full-RGB photo loading (JPG/PNG/WebP/TIFF/HEIC) + local silkscreen OCR hints.
      2. Pass 1 (Multi-Angle Inventory & Alignment): Reads component values, resistor color
         bands, polarity/pinouts, normalized board coordinates, functional blocks, layer
         estimate, and top-to-bottom mirror/rotation alignment across all angles.
      3. Pass 2 (Aligned Copper Trace Tracing): Mirrors/rotates and Lab-CLAHE enhances the
         solder side into the exact A1-D4 coordinate frame of the top photo, then traces
         copper tracks, vias, jumpers, ground pours, and power rails into a SPICE netlist.
      4. Pass 3 (Aligned High-Res 2x2 Quadrant Crops, when detail_crops=True): Zooms into
         unresolved components/traces with prompt-cached overviews and bounded calls.
      5. Electrical sanity validation + DMM continuity verification checklist + deterministic
         SVG/PNG schematic rendering + persisted _circuits/<BOARD_ID>.json.

    Requires ANTHROPIC_API_KEY environment variable.

    Args:
        board_name: Name or ID for the board (e.g. 'Marantz P800', 'Phono Preamp Rev B').
        top_photos: Paths to component-side (top) photos (overhead first, then angled/close-ups).
        bottom_photos: Paths to solder/copper-side (bottom) photos (overhead first, then angled/raking/close-ups).
        additional_photos: Optional extra unsorted/edge/oblique photos (auto-classified by vision).
        photo_dir: Optional directory path containing board photos (auto-classifies top/bottom by filename).
        flip_axis: How bottom photos mirror onto top: 'auto' (default, vision-verified),
                   'horizontal' (left-to-right page flip), 'vertical' (top-to-bottom), or 'none'.
        board_notes: Optional technician hints (supply voltage, wire colors, known IC, damaged parts).
        manual_name: Optional existing manual directory name to save outputs under _circuits/.
                     If omitted, saves to Schematics/_reconstructed/<board-slug>/.
        detail_crops: Run high-resolution aligned 2x2 quadrant refinement crops for uncertain
                      values or traces (default True).
        render_schematic: Render a clean vector SVG + raster PNG schematic diagram and return
                          the PNG inline (default True).
        save_output: Save circuit JSON, SPICE .cir, SVG/PNG schematic, alignment comparison image,
                     and markdown report to disk (default True).
        model: Optional Anthropic model override (e.g. 'claude-opus-5-5'). Defaults to
               SCHEMATIC_ANALYSIS_MODEL (claude-sonnet-5-5).
    """
    if not board_name or not board_name.strip():
        return [TextContent(type="text", text="Error: board_name cannot be empty.")]

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return [TextContent(
            type="text",
            text="Error: ANTHROPIC_API_KEY not set. Required for board-photo schematic reconstruction.",
        )]

    try:
        requested_flip = normalize_flip_axis(flip_axis)
    except ValueError as exc:
        return [TextContent(type="text", text="Error: {}".format(exc))]

    top_paths, bottom_paths, extra_paths, omitted_names, path_errors = _resolve_board_photos(
        top_photos, bottom_photos, additional_photos, photo_dir,
    )
    if path_errors:
        return [TextContent(type="text", text="Error resolving board photos:\n- " + "\n- ".join(path_errors))]

    all_paths = top_paths + bottom_paths + extra_paths
    if not all_paths:
        return [TextContent(
            type="text",
            text="Error: No board photos provided. Pass top_photos and bottom_photos (and/or photo_dir).",
        )]

    def _progress(msg: str):
        print(msg, file=sys.stderr, flush=True)

    chosen_model = model.strip() or ANALYSIS_MODEL
    pass_log: list[str] = []
    warnings_banner: list[str] = []

    if not top_paths and not extra_paths:
        warnings_banner.append(
            "Only bottom (solder-side) photos were provided — component values, color bands, and polarity cannot be verified without top-side photos."
        )
    if not bottom_paths and not extra_paths:
        warnings_banner.append(
            "Only top (component-side) photos were provided — underside copper traces cannot be traced reliably without bottom/solder-side photos."
        )
    if omitted_names:
        pass_log.append("Photo cap ({}) applied; omitted {} extra file(s): {}".format(
            _MAX_BOARD_PHOTOS, len(omitted_names), ", ".join(omitted_names),
        ))

    # --- Step 0: Load photos in full RGB with EXIF orientation + hashes ---
    _progress("Step 1/5: Loading {} board photo(s) in RGB...".format(len(all_paths)))
    top_loaded: list[tuple[Path, PILImage.Image]] = []
    bottom_loaded: list[tuple[Path, PILImage.Image]] = []
    extra_loaded: list[tuple[Path, PILImage.Image]] = []
    photo_records: list[dict] = []

    try:
        for side_label, bucket_paths, bucket_out in (
            ("top", top_paths, top_loaded),
            ("bottom", bottom_paths, bottom_loaded),
            ("additional", extra_paths, extra_loaded),
        ):
            for p in bucket_paths:
                img = load_board_photo(p)
                bucket_out.append((p, img))
                photo_records.append({
                    "file": p.name,
                    "path": str(p),
                    "side": side_label,
                    "size": [img.width, img.height],
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                })
    except Exception as exc:
        return [TextContent(type="text", text="Error loading board photo: {}".format(exc))]

    # Local offline silkscreen OCR hints (zero API cost)
    ocr_desigs, ocr_semis = _local_silkscreen_ocr_hints(top_loaded)
    if ocr_desigs or ocr_semis:
        pass_log.append("Local silkscreen OCR hints: {} designator(s), {} semiconductor marking(s).".format(
            len(ocr_desigs), len(ocr_semis),
        ))

    client = anthropic.Anthropic(api_key=api_key, max_retries=3)

    # --- Step 1 (Pass 1): Multi-angle component inventory & board geometry alignment ---
    _progress("Step 2/5: Pass 1 — multi-angle component inventory & alignment ({})...".format(chosen_model))
    pass1_imgs_raw: list[tuple[str, PILImage.Image]] = []
    for idx, (p, img) in enumerate(top_loaded, 1):
        role = "primary overhead TOP (component side) — coordinate reference" if idx == 1 else "TOP (component side) angle/detail #{}".format(idx)
        pass1_imgs_raw.append(("Image {}: {} [{}]".format(len(pass1_imgs_raw) + 1, p.name, role), img))

    if bottom_loaded:
        primary_bot_path, primary_bot_img = bottom_loaded[0]
        if requested_flip == "auto":
            # Send raw bottom + horizontally-mirrored copper-enhanced preview so vision can verify flip/rotation
            pass1_imgs_raw.append((
                "Image {}: {} [RAW unmirrored primary BOTTOM (solder side) — use to verify bottom_rotation_cw & recommended_flip_axis]".format(
                    len(pass1_imgs_raw) + 1, primary_bot_path.name,
                ),
                primary_bot_img,
            ))
            preview_mirrored = align_bottom_photo(primary_bot_img, flip_axis="horizontal", rotation_cw=0, enhance_copper=True)
            pass1_imgs_raw.append((
                "Image {}: {} [PREVIEW: horizontally mirrored + copper-enhanced primary BOTTOM]".format(
                    len(pass1_imgs_raw) + 1, primary_bot_path.name,
                ),
                preview_mirrored,
            ))
        else:
            aligned_preview = align_bottom_photo(primary_bot_img, flip_axis=requested_flip, rotation_cw=0, enhance_copper=True)
            pass1_imgs_raw.append((
                "Image {}: {} [PRIMARY BOTTOM aligned with flip_axis='{}' + copper-enhanced]".format(
                    len(pass1_imgs_raw) + 1, primary_bot_path.name, requested_flip,
                ),
                aligned_preview,
            ))
        # Include up to 2 extra bottom photos in Pass 1 if they may show underside SMDs / labels
        for idx, (p, img) in enumerate(bottom_loaded[1:3], 2):
            pass1_imgs_raw.append((
                "Image {}: {} [BOTTOM angle/detail #{}]".format(len(pass1_imgs_raw) + 1, p.name, idx),
                img,
            ))

    for idx, (p, img) in enumerate(extra_loaded, 1):
        pass1_imgs_raw.append((
            "Image {}: {} [ADDITIONAL unsorted angle/edge view #{}]".format(len(pass1_imgs_raw) + 1, p.name, idx),
            img,
        ))

    p1_max_px, p1_max_bytes = _photo_encoding_limits(len(pass1_imgs_raw))
    pass1_encoded = []
    pass1_notes = []
    for desc, pil_img in pass1_imgs_raw:
        b64, mime, _, _ = encode_board_photo_for_vision(pil_img, max_px=p1_max_px, max_bytes=p1_max_bytes)
        pass1_encoded.append((b64, mime))
        pass1_notes.append("- " + desc)

    pass1_prompt_parts = [_PHOTO_INVENTORY_PROMPT]
    pass1_prompt_parts.append("\nBOARD NAME: {}".format(board_name.strip()))
    pass1_prompt_parts.append("\nIMAGES PROVIDED:\n" + "\n".join(pass1_notes))
    if requested_flip != "auto":
        pass1_prompt_parts.append(
            "\nUSER-SPECIFIED ALIGNMENT: flip_axis='{}' (keep recommended_flip_axis='{}' unless clearly contradicted).".format(
                requested_flip, requested_flip,
            )
        )
    if board_notes.strip():
        pass1_prompt_parts.append("\nTECHNICIAN NOTES (context only — verify visually):\n" + board_notes.strip())
    if ocr_desigs or ocr_semis:
        pass1_prompt_parts.append(
            "\nLOCAL SILKSCREEN OCR HINTS (may contain noise — confirm visually):\n"
            "Designators: {}\nSemiconductors: {}".format(
                ", ".join(ocr_desigs) if ocr_desigs else "none",
                ", ".join(ocr_semis) if ocr_semis else "none",
            )
        )

    try:
        pass1_text = _vision_call(
            client, pass1_encoded, "\n".join(pass1_prompt_parts), max_tokens=16384, model=chosen_model,
        )
    except Exception as exc:
        return [TextContent(type="text", text="Vision API error during Pass 1 (component inventory): {}".format(exc))]

    inventory = _extract_json_block(pass1_text) or {}
    if not inventory:
        pass_log.append("Pass 1 warning: response was not structured JSON; proceeding with direct trace extraction.")
    else:
        pass_log.append("Pass 1 (inventory & alignment, {}): identified {} component(s), {} functional block(s) across {} view(s).".format(
            chosen_model,
            len(inventory.get("components", [])),
            len(inventory.get("functional_blocks", [])),
            len(pass1_encoded),
        ))

    # Determine confirmed alignment transform for bottom photos
    align_info = inventory.get("alignment", {}) if isinstance(inventory, dict) else {}

    # Promote unsorted camera-roll photos (e.g. IMG_4021.HEIC from photo_dir) classified by Pass 1
    p_top, p_bot = _promote_classified_extras(
        top_loaded, bottom_loaded, extra_loaded, align_info.get("photo_roles"),
    )
    if p_top or p_bot:
        pass_log.append("Auto-classified additional photos from Pass 1: {} top, {} bottom.".format(p_top, p_bot))
        top_set = {str(p) for p, _ in top_loaded}
        bot_set = {str(p) for p, _ in bottom_loaded}
        for rec in photo_records:
            if rec["path"] in top_set:
                rec["side"] = "top"
            elif rec["path"] in bot_set:
                rec["side"] = "bottom"
    if not bottom_loaded and not any("Only top" in w for w in warnings_banner):
        warnings_banner.append(
            "No bottom (solder-side) photos were identified — underside copper traces cannot be verified without bottom/solder-side photos."
        )
    if not top_loaded and not any("Only bottom" in w for w in warnings_banner):
        warnings_banner.append(
            "No top (component-side) photos were identified — component values, color bands, and polarity cannot be verified without top-side photos."
        )

    if requested_flip == "auto":
        rec_axis = str(align_info.get("recommended_flip_axis") or "horizontal").strip().lower()
        try:
            resolved_flip = normalize_flip_axis(rec_axis)
            if resolved_flip == "auto":
                resolved_flip = "horizontal"
        except ValueError:
            resolved_flip = "horizontal"
    else:
        resolved_flip = requested_flip

    try:
        rot_raw = int(align_info.get("bottom_rotation_cw", 0))
        bottom_rotation_cw = rot_raw % 360 if rot_raw % 90 == 0 else 0
    except (TypeError, ValueError):
        bottom_rotation_cw = 0

    pass_log.append("Bottom-to-top alignment: flip_axis='{}', bottom_rotation_cw={}°.".format(
        resolved_flip, bottom_rotation_cw,
    ))

    board_summary = inventory.get("board_summary", {}) if isinstance(inventory, dict) else {}
    layer_estimate = str(board_summary.get("layer_estimate") or "unknown").strip().lower()
    multi_layer_warning = str(board_summary.get("multi_layer_warning") or "").strip()
    if "multi" in layer_estimate and not multi_layer_warning:
        multi_layer_warning = (
            "Board appears to be multi-layer (3+ layers). Internal copper planes and buried traces "
            "cannot be observed from surface photographs — verify all power, ground, and via nets with a DMM."
        )

    # --- Prepare aligned top & bottom reference images ---
    primary_top_img = top_loaded[0][1] if top_loaded else (extra_loaded[0][1] if extra_loaded else None)
    primary_bottom_aligned: PILImage.Image | None = None
    primary_bottom_raw_aligned: PILImage.Image | None = None
    gridded_top: PILImage.Image | None = None
    gridded_bottom: PILImage.Image | None = None

    flip_desc = "{}{}".format(
        resolved_flip,
        " + {}° CW".format(bottom_rotation_cw) if bottom_rotation_cw else "",
    )

    if primary_top_img is not None:
        gridded_top = add_coordinate_grid(primary_top_img, header="TOP — COMPONENT SIDE ({})".format(board_name.strip()))

    if bottom_loaded:
        primary_bottom_aligned = align_bottom_photo(
            bottom_loaded[0][1],
            flip_axis=resolved_flip,
            rotation_cw=bottom_rotation_cw,
            enhance_copper=True,
        )
        primary_bottom_raw_aligned = align_bottom_photo(
            bottom_loaded[0][1],
            flip_axis=resolved_flip,
            rotation_cw=bottom_rotation_cw,
            enhance_copper=False,
        )
        gridded_bottom = add_coordinate_grid(
            primary_bottom_aligned,
            header="BOTTOM — ALIGNED SOLDER SIDE ({}, copper enhanced)".format(flip_desc),
        )

    # --- Step 2 (Pass 2): Aligned Both-Sides Copper Trace Tracing ---
    _progress("Step 3/5: Pass 2 — tracing copper connections across aligned top & bottom views...")
    side_by_side_overview: PILImage.Image | None = None
    if primary_top_img is not None and primary_bottom_aligned is not None:
        side_by_side_overview = create_alignment_comparison(
            primary_top_img, primary_bottom_aligned, flip_note=flip_desc, max_height=1200,
        )

    pass2_imgs_raw: list[tuple[str, PILImage.Image]] = []
    if side_by_side_overview is not None:
        pass2_imgs_raw.append((
            "Image 1: SIDE-BY-SIDE aligned comparison — TOP (left) and ALIGNED BOTTOM copper-enhanced (right) with matching A1-D4 grids.",
            side_by_side_overview,
        ))
    elif gridded_top is not None:
        pass2_imgs_raw.append(("Image 1: TOP (component side) with A1-D4 alignment grid.", gridded_top))
    if gridded_bottom is not None:
        pass2_imgs_raw.append((
            "Image {}: Full-resolution ALIGNED BOTTOM (solder side, {}, copper-enhanced) with A1-D4 grid.".format(
                len(pass2_imgs_raw) + 1, flip_desc,
            ),
            gridded_bottom,
        ))
    if primary_bottom_raw_aligned is not None:
        pass2_imgs_raw.append((
            "Image {}: ALIGNED BOTTOM raw (unenhanced, same alignment) to distinguish true copper from glare.".format(
                len(pass2_imgs_raw) + 1,
            ),
            primary_bottom_raw_aligned,
        ))
    for idx, (p, img) in enumerate(bottom_loaded[1:], 2):
        aligned_extra = align_bottom_photo(img, flip_axis=resolved_flip, rotation_cw=bottom_rotation_cw, enhance_copper=True)
        pass2_imgs_raw.append((
            "Image {}: {} [additional BOTTOM angle/raking/close-up #{}, aligned & copper-enhanced]".format(
                len(pass2_imgs_raw) + 1, p.name, idx,
            ),
            aligned_extra,
        ))
    # Include up to 2 extra top angles/closeups if helpful for top-side traces on double-sided boards
    if "single" not in layer_estimate:
        for idx, (p, img) in enumerate(top_loaded[1:3], 2):
            pass2_imgs_raw.append((
                "Image {}: {} [additional TOP angle/close-up #{} for top-side copper traces]".format(
                    len(pass2_imgs_raw) + 1, p.name, idx,
                ),
                img,
            ))

    p2_max_px, p2_max_bytes = _photo_encoding_limits(len(pass2_imgs_raw))
    pass2_encoded = []
    pass2_notes = []
    for desc, pil_img in pass2_imgs_raw:
        b64, mime, _, _ = encode_board_photo_for_vision(pil_img, max_px=p2_max_px, max_bytes=p2_max_bytes)
        pass2_encoded.append((b64, mime))
        pass2_notes.append("- " + desc)

    inventory_text = _format_inventory_for_trace(inventory)
    pass2_prompt = (
        _PHOTO_TRACE_PROMPT
        .replace("<<INVENTORY>>", inventory_text)
        .replace("<<BOARD_NAME>>", board_name.strip())
    )
    pass2_prompt += "\n\nIMAGES PROVIDED:\n" + "\n".join(pass2_notes)
    if board_notes.strip():
        pass2_prompt += "\n\nTECHNICIAN NOTES:\n" + board_notes.strip()

    all_entries: list[dict] = []
    trace_notes: list[str] = []
    continuity_checks: list[dict] = []
    unresolved_regions: list[str] = []

    try:
        pass2_text = _vision_call(
            client, pass2_encoded, pass2_prompt, max_tokens=16384, model=chosen_model,
        )
        spice_raw = _extract_spice_block(pass2_text)
        entries_p2, _ = _parse_spice_lines(spice_raw)
        all_entries = _merge_spice_entries(all_entries, entries_p2)

        trace_json = _extract_json_block(pass2_text) or {}
        trace_notes.extend(str(n) for n in (trace_json.get("trace_notes") or []) if str(n).strip())
        unresolved_regions.extend(str(r).strip().upper() for r in (trace_json.get("unresolved_regions") or []) if str(r).strip())
        for chk in trace_json.get("continuity_checks") or []:
            if isinstance(chk, dict):
                continuity_checks.append(chk)
            elif str(chk).strip():
                continuity_checks.append({"from": str(chk).strip(), "to": "", "reason": "Verify continuity"})
        _apply_component_updates(inventory, trace_json.get("component_updates"))
    except Exception as exc:
        pass_log.append("Pass 2 warning: {}".format(exc))

    inventoried_ids = {
        _bare_designator(str(c.get("designator", "")))
        for c in (inventory.get("components") or [])
        if isinstance(c, dict) and str(c.get("designator", "")).strip()
    }
    known_ids = inventoried_ids | {_bare_designator(e["designator"]) for e in all_entries}
    resolved_ids = _resolved_designators(all_entries)
    uncertain_val_ids = {
        _bare_designator(str(c.get("designator", "")))
        for c in (inventory.get("components") or [])
        if isinstance(c, dict) and ("?" in str(c.get("value") or "") or not str(c.get("value") or "").strip())
    }
    needs_refinement = (known_ids - resolved_ids) | uncertain_val_ids
    coverage = _compute_coverage(known_ids, resolved_ids) if known_ids else 0.0
    pass_log.append("Pass 2 (aligned copper trace, {}): netted {}/{} components ({:.0f}%), {} uncertain value(s).".format(
        chosen_model, len(known_ids & resolved_ids), len(known_ids), coverage, len(uncertain_val_ids),
    ))

    # --- Step 3 (Pass 3): High-Resolution Aligned 2x2 Quadrant Refinement ---
    refine_calls = 0
    refine_budget = min(4, _hard_call_budget()) if _hard_call_budget() > 0 else 0
    if (
        detail_crops
        and refine_budget > 0
        and primary_top_img is not None
        and (needs_refinement or unresolved_regions or coverage < COVERAGE_TARGET)
    ):
        _progress("Step 4/5: Pass 3 — high-res aligned quadrant refinement ({} targets)...".format(len(needs_refinement)))
        quads = crop_aligned_quadrants(primary_top_img, primary_bottom_aligned, grid=(2, 2), overlap=0.14)

        # Build rich component descriptor map so Pass 3 maps targets accurately to Pass 1 designators
        comp_pos_map: dict[str, tuple[float, float]] = {}
        comp_cell_map: dict[str, str] = {}
        comp_desc_map: dict[str, str] = {}
        for c in inventory.get("components") or []:
            if not isinstance(c, dict):
                continue
            d = _bare_designator(str(c.get("designator", "")))
            pos = c.get("position")
            pos_str = ""
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                try:
                    fx, fy = float(pos[0]), float(pos[1])
                    comp_pos_map[d] = (fx, fy)
                    pos_str = "({:.2f},{:.2f})".format(fx, fy)
                except (TypeError, ValueError):
                    pass
            cell = str(c.get("grid_cell") or "").strip().upper()
            if cell:
                comp_cell_map[d] = cell
            comp_desc_map[d] = "{} [{} @ {} {}]: {} val={} markings='{}'".format(
                d,
                c.get("package", ""),
                cell or "?",
                pos_str,
                c.get("type", "component"),
                c.get("value", "?") or "?",
                c.get("markings_observed", ""),
            )

        scored_quads: list[tuple[int, list[str], dict]] = []
        for q in quads:
            x0, y0, x1, y1 = q["bbox"]
            q_cells = set(q["cells"])
            q_targets: list[str] = []
            for desig in sorted(needs_refinement):
                pos = comp_pos_map.get(desig)
                cell = comp_cell_map.get(desig, "")
                if pos is not None:
                    if x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1:
                        q_targets.append(desig)
                elif cell and cell in q_cells:
                    q_targets.append(desig)
                elif not pos and not cell:
                    q_targets.append(desig)
            region_hits = sum(1 for reg in unresolved_regions if reg in q_cells)
            score = len(q_targets) * 2 + region_hits
            if score > 0:
                scored_quads.append((score, q_targets, q))

        # Encode prompt-cached side-by-side overview once for all Pass 3 calls
        cached_overviews: list[tuple] = []
        if side_by_side_overview is not None:
            ov_b64, ov_mime, _, _ = encode_board_photo_for_vision(side_by_side_overview, max_px=1600, max_bytes=1_200_000)
            cached_overviews.append((ov_b64, ov_mime, True))
        else:
            if gridded_top is not None:
                ot_b64, ot_mime, _, _ = encode_board_photo_for_vision(gridded_top, max_px=1400, max_bytes=1_000_000)
                cached_overviews.append((ot_b64, ot_mime, True))
            if gridded_bottom is not None:
                ob_b64, ob_mime, _, _ = encode_board_photo_for_vision(gridded_bottom, max_px=1400, max_bytes=1_000_000)
                cached_overviews.append((ob_b64, ob_mime, True))

        newly_resolved: set[str] = set()
        values_updated = 0
        for _score, q_targets, q in sorted(scored_quads, key=lambda item: -item[0]):
            if refine_calls >= refine_budget:
                break
            active_targets = [
                d for d in q_targets
                if d not in resolved_ids or d in uncertain_val_ids
            ]
            if not active_targets and not (set(unresolved_regions) & set(q["cells"])):
                continue

            refine_calls += 1
            quad_images: list[tuple] = list(cached_overviews)
            if q["bottom"] is not None:
                q_comp = create_quadrant_comparison(q["top"], q["bottom"], label=q["label"])
                qc_b64, qc_mime, _, _ = encode_board_photo_for_vision(q_comp, max_px=1800, max_bytes=1_400_000)
                quad_images.append((qc_b64, qc_mime))
            qt_b64, qt_mime, _, _ = encode_board_photo_for_vision(q["top"], max_px=1600, max_bytes=1_200_000)
            quad_images.append((qt_b64, qt_mime))
            if q["bottom"] is not None:
                qb_b64, qb_mime, _, _ = encode_board_photo_for_vision(q["bottom"], max_px=1600, max_bytes=1_200_000)
                quad_images.append((qb_b64, qb_mime))

            existing_resolved_lines = "\n".join(
                entry["raw"] for entry in all_entries if _resolved_designators([entry])
            ) or "(none yet)"
            target_desc = "\n".join(
                "- {}".format(comp_desc_map.get(d, d)) for d in active_targets
            ) if active_targets else "- Review occluded traces in cells {}".format(", ".join(q["cells"]))

            q_prompt = (
                _PHOTO_QUADRANT_REFINE_PROMPT
                .replace("<<QUAD_LABEL>>", q["label"])
                .replace("<<QUAD_BBOX>>", str(q["bbox"]))
                .replace("<<QUAD_CELLS>>", ", ".join(q["cells"]))
                .replace("<<TARGETS>>", target_desc)
                .replace("<<EXISTING_NETS>>", existing_resolved_lines)
            )
            try:
                q_text = _vision_call(
                    client, quad_images, q_prompt, max_tokens=8192, model=chosen_model,
                )
            except Exception as exc:
                pass_log.append("Pass 3 ({} quadrant): {}".format(q["label"], exc))
                continue

            q_spice = _extract_spice_block(q_text)
            q_entries, _ = _parse_spice_lines(q_spice)
            for entry in q_entries:
                bare = _bare_designator(entry["designator"])
                if bare not in resolved_ids:
                    all_entries = _merge_spice_entries(all_entries, [entry])
                    if _resolved_designators([entry]):
                        resolved_ids.add(bare)
                        newly_resolved.add(bare)

            q_json = _extract_json_block(q_text) or {}
            values_updated += _apply_component_updates(inventory, q_json.get("component_updates"))
            uncertain_val_ids = {
                _bare_designator(str(c.get("designator", "")))
                for c in (inventory.get("components") or [])
                if isinstance(c, dict) and ("?" in str(c.get("value") or "") or not str(c.get("value") or "").strip())
            }
            for chk in q_json.get("continuity_checks") or []:
                if isinstance(chk, dict):
                    continuity_checks.append(chk)
                elif str(chk).strip():
                    continuity_checks.append({"from": str(chk).strip(), "to": "", "reason": "Verify continuity"})

        pass_log.append(
            "Pass 3 (high-res aligned 2x2 quadrants, {}/{} calls): +{} newly netted ({}), {} value update(s).".format(
                refine_calls, refine_budget, len(newly_resolved),
                ", ".join(sorted(newly_resolved)) if newly_resolved else "none",
                values_updated,
            )
        )
    elif detail_crops:
        pass_log.append("Pass 3 (quadrant refinement): skipped (no unresolved targets or budget=0).")

    # --- Step 4: Electrical & PCB Sanity Validation ---
    all_entries, sanity_warnings = _validate_spice_entries(all_entries)
    all_entries, stub_warnings = _demote_isolated_stub_nets(all_entries)
    sanity_warnings.extend(stub_warnings)
    resolved_entries = [e for e in all_entries if _resolved_designators([e])]
    unresolved_entries = [e for e in all_entries if not _resolved_designators([e])]
    resolved_ids = _resolved_designators(all_entries)
    known_ids = inventoried_ids | {_bare_designator(e["designator"]) for e in all_entries}
    still_unresolved = sorted(known_ids - resolved_ids)
    coverage = _compute_coverage(known_ids, resolved_ids) if known_ids else 0.0

    # Auto-add concise, actionable DMM verification items for remaining uncertain values/traces
    seen_checks: set[str] = set()
    deduped_checks: list[dict] = []
    for chk in continuity_checks:
        key = "{}|{}|{}".format(chk.get("from", ""), chk.get("to", ""), chk.get("reason", "")).lower().strip()
        if key and key not in seen_checks:
            seen_checks.add(key)
            deduped_checks.append(chk)

    uncertain_val_desigs = sorted({
        _bare_designator(str(c.get("designator", "")))
        for c in (inventory.get("components") or [])
        if isinstance(c, dict) and (not str(c.get("value") or "").strip() or "?" in str(c.get("value") or ""))
    })
    if uncertain_val_desigs:
        deduped_checks.append({
            "from": "Component values to measure ({})".format(len(uncertain_val_desigs)),
            "to": ", ".join(uncertain_val_desigs),
            "reason": "Markings or color bands were obscured/ambiguous — confirm with DMM or closer macro shot",
        })

    uncertain_trace_desigs = sorted({
        _bare_designator(entry["designator"])
        for entry in unresolved_entries
        if any("?" in n for n in entry["nodes"])
    })
    if uncertain_trace_desigs:
        deduped_checks.append({
            "from": "Unverified copper traces ({})".format(len(uncertain_trace_desigs)),
            "to": ", ".join(uncertain_trace_desigs),
            "reason": "One or more pins remained uncertain (?) — beep continuity to neighboring pads/rails",
        })

    # --- Step 5: Assemble Circuit JSON, SPICE, Visual Schematic & Save ---
    _progress("Step 5/5: Building circuit JSON, SPICE netlist, and schematic diagram...")
    board_slug = _slugify_name(board_name) or "reconstructed-board"
    board_id_safe = _safe_filename(board_name.strip().upper())

    recon_meta = {
        "version": 1,
        "updatedAt": datetime.now().astimezone().isoformat(),
        "model": chosen_model,
        "flipAxis": resolved_flip,
        "bottomRotationCW": bottom_rotation_cw,
        "layerEstimate": layer_estimate,
        "multiLayerWarning": multi_layer_warning,
        "photos": photo_records,
        "alignmentLandmarks": list(align_info.get("landmarks") or []),
        "traceNotes": trace_notes,
        "continuityChecks": deduped_checks,
        "sanityWarnings": sanity_warnings,
    }
    circuit_json = _build_photo_circuit_json(
        board_name, inventory, resolved_entries, unresolved_entries, recon_meta,
    )

    # Build SPICE text
    spice_lines = [
        "* SPICE Netlist: {} (reconstructed from PCB photographs)".format(board_name.strip()),
        "* Source photos: {} top, {} bottom, {} additional | Alignment: {}".format(
            len(top_loaded), len(bottom_loaded), len(extra_loaded), flip_desc,
        ),
        "* DRAFT: verify component values, transistor pinouts, and copper traces with a DMM before use.",
        "*",
    ]
    for entry in all_entries:
        spice_lines.append(entry["raw"] if _resolved_designators([entry]) else "* UNRESOLVED: " + entry["raw"])
    spice_lines.append(".END")
    spice_text = "\n".join(spice_lines)

    # Render deterministic SVG + PNG schematic diagram
    svg_text = ""
    schematic_img: PILImage.Image | None = None
    if render_schematic:
        try:
            subtitle = "DRAFT FROM PCB PHOTOS ({}T/{}B/{}E) | {} | {}/{} NETTED | VERIFY WITH DMM".format(
                len(top_loaded), len(bottom_loaded), len(extra_loaded),
                layer_estimate.upper(), len(known_ids & resolved_ids), len(known_ids),
            )
            svg_text = render_schematic_svg(
                circuit_json, unresolved_entries=unresolved_entries, subtitle=subtitle,
            )
            schematic_img = rasterize_schematic_svg(svg_text)
        except Exception as exc:
            pass_log.append("Schematic rendering warning: {}".format(exc))

    # Persist artifacts to disk
    saved_files: list[str] = []
    if save_output:
        try:
            target_manual = _find_manual_dir(manual_name) if manual_name.strip() else None
            if target_manual is not None:
                out_dir = target_manual / "_circuits"
                out_dir.mkdir(parents=True, exist_ok=True)
                json_path = _save_circuit_json(target_manual, board_id_safe, circuit_json)
                file_prefix = board_id_safe
            else:
                if manual_name.strip():
                    pass_log.append("Manual '{}' not found; saved artifacts under _reconstructed/{}/ instead.".format(
                        manual_name.strip(), board_slug,
                    ))
                out_dir = MANUALS_DIR / "_reconstructed" / board_slug
                out_dir.mkdir(parents=True, exist_ok=True)
                json_path = _save_circuit_json(out_dir, board_id_safe, circuit_json)
                file_prefix = board_slug

            saved_files.append(str(json_path))

            cir_path = out_dir / "{}-netlist.cir".format(file_prefix)
            cir_path.write_text(spice_text + "\n", encoding="utf-8")
            saved_files.append(str(cir_path))

            if svg_text:
                svg_path = out_dir / "{}-schematic.svg".format(file_prefix)
                svg_path.write_text(svg_text, encoding="utf-8")
                saved_files.append(str(svg_path))

            if schematic_img is not None:
                png_path = out_dir / "{}-schematic.png".format(file_prefix)
                schematic_img.save(png_path, format="PNG", optimize=True)
                saved_files.append(str(png_path))

            if primary_top_img is not None and primary_bottom_aligned is not None:
                align_img = create_alignment_comparison(
                    primary_top_img, primary_bottom_aligned, flip_note=flip_desc,
                )
                align_path = out_dir / "{}-alignment.png".format(file_prefix)
                align_img.save(align_path, format="PNG", optimize=True)
                saved_files.append(str(align_path))
        except Exception as exc:
            pass_log.append("Could not save one or more output artifacts: {}".format(exc))

    # --- Build comprehensive Markdown report ---
    report: list[str] = [
        "# Reconstructed Schematic: {}".format(board_name.strip()),
        "",
        "Photos analyzed: **{}** ({} top, {} bottom, {} additional) | Model: `{}` | Alignment: `{}` | Layer estimate: `{}`".format(
            len(all_paths), len(top_loaded), len(bottom_loaded), len(extra_loaded),
            chosen_model, flip_desc, layer_estimate,
        ),
        "",
        "> **DRAFT RECONSTRUCTION FROM BOARD PHOTOS ALONE**: Verify uncertain values (`?`), semiconductor pinouts, and obscured copper traces with a multimeter before powering or modifying the circuit.",
    ]

    for warn in warnings_banner:
        report.append("> **WARNING**: {}".format(warn))
    if multi_layer_warning:
        report.append("> **MULTI-LAYER WARNING**: {}".format(multi_layer_warning))
    report.append("")

    if board_summary.get("circuit_function_hypothesis"):
        report.append("## Circuit Overview")
        report.append(str(board_summary["circuit_function_hypothesis"]))
        if board_summary.get("board_type"):
            report.append("- Board type: {}".format(board_summary["board_type"]))
        if board_summary.get("silkscreen_present") is False:
            report.append("- Silkscreen: **None printed** — provisional designators were assigned left-to-right, top-to-bottom.")
        for note in board_summary.get("damage_or_rework_notes") or []:
            report.append("- Visual observation: {}".format(note))
        report.append("")

    report.append("## Reconstruction Passes")
    for entry in pass_log:
        report.append("- {}".format(entry))
    if align_info.get("landmarks"):
        report.append("- Alignment landmarks: {}".format("; ".join(str(x) for x in align_info["landmarks"][:5])))
    report.append("")

    report.append("## Summary")
    report.append("- Components identified: **{}**".format(len(circuit_json.get("components", []))))
    report.append("- Components with resolved connections: **{}** ({:.0f}% coverage)".format(
        len(known_ids & resolved_ids), coverage,
    ))
    report.append("- Resolved nets: **{}**".format(len(circuit_json.get("nets", []))))
    report.append("- Unresolved / uncertain components: **{}**".format(len(still_unresolved)))
    report.append("")

    blocks_list = circuit_json.get("functionalBlocks", [])
    if blocks_list:
        report.append("## Functional Blocks")
        for blk in blocks_list:
            cids = ", ".join(blk.get("componentIDs", []))
            desc = " — {}".format(blk["description"]) if blk.get("description") else ""
            report.append("- **{}** ({}){}".format(blk.get("name") or blk.get("id"), cids or "none", desc))
        report.append("")

    # Component BOM table
    comps_list = circuit_json.get("components", [])
    if comps_list:
        report.append("## Component Inventory (BOM)")
        report.append("| Designator | Type | Value | Grid | Package | Markings / Notes | Conf. |")
        report.append("| --- | --- | --- | --- | --- | --- | --- |")
        for c in comps_list:
            markings = c.get("markingsObserved") or c.get("description") or ""
            report.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                c["designator"],
                c.get("type", ""),
                c.get("value", "?") or "?",
                c.get("gridCell", ""),
                c.get("package", ""),
                markings.replace("|", "/")[:80],
                c.get("confidence", ""),
            ))
        report.append("")

    if trace_notes:
        report.append("## Traced Copper Paths & Power Rails")
        for tn in trace_notes:
            report.append("- {}".format(tn))
        report.append("")

    if sanity_warnings:
        report.append("## Electrical Sanity Warnings")
        for w in sanity_warnings:
            report.append("- {}".format(w))
        report.append("")

    if deduped_checks:
        report.append("## DMM Continuity & Verification Checklist")
        for chk in deduped_checks:
            frm = chk.get("from", "?")
            to = chk.get("to", "")
            reason = chk.get("reason", "")
            if to:
                report.append("- **{} ↔ {}**: {}".format(frm, to, reason))
            else:
                report.append("- **{}**: {}".format(frm, reason))
        report.append("")

    report.append("## SPICE Netlist")
    report.append("```spice")
    report.append(spice_text)
    report.append("```")
    report.append("")

    if saved_files:
        # Save the markdown report alongside the other artifacts
        try:
            report_path = out_dir / "{}-report.md".format(file_prefix)
            saved_files.append(str(report_path))
            report.append("## Saved Artifacts")
            for sf in saved_files:
                report.append("- `{}`".format(sf))
            report_text = "\n".join(report)
            report_path.write_text(report_text + "\n", encoding="utf-8")
        except Exception:
            report.append("## Saved Artifacts")
            for sf in saved_files:
                report.append("- `{}`".format(sf))
            report_text = "\n".join(report)
    else:
        report_text = "\n".join(report)

    result: list = [TextContent(type="text", text=report_text)]
    if render_schematic and schematic_img is not None:
        try:
            result.append(_encode_pil_for_mcp(schematic_img))
        except Exception:
            pass
    return result


# ---------------------------------------------------------------------------
# Web & Internet Archive Manual Search
# ---------------------------------------------------------------------------

def _rank_manual_url(url: str) -> int:
    """Rank search results: direct PDFs and trusted audio archives first."""
    low = url.lower()
    score = 0
    if low.endswith(".pdf") or ".pdf?" in low:
        score += 30
    for idx, dom in enumerate(_TRUSTED_MANUAL_DOMAINS):
        if dom in low:
            score += 20 - min(idx, 10)
            break
    if "service" in low or "manual" in low or "schematic" in low:
        score += 5
    return score


@mcp.tool()
async def search_service_manual(brand: str, model: str) -> str:
    """Search the web and Internet Archive for a service manual PDF given a brand and model.

    Prioritizes direct PDF links and trusted vintage audio archives (ElektroTanya,
    HiFiEngine, ManualsLib, Archive.org, AudioServiceManuals).

    Args:
        brand: Equipment brand/manufacturer (e.g. Pioneer, Marantz, Sony, Technics).
        model: Model number (e.g. SX-750, 2270, SL-1200MK2).
    """
    query = "{} {} service manual PDF filetype:pdf".format(brand, model)
    alt_query = "{} {} service manual schematic".format(brand, model)

    results: list[tuple[str, str]] = []

    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers=_SEARCH_HEADERS) as client:
        # 1. DuckDuckGo HTML search
        for q in [query, alt_query]:
            try:
                resp = await client.get("https://html.duckduckgo.com/html/", params={"q": q})
                if resp.status_code == 200:
                    links = re.findall(
                        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.+?)</a>',
                        resp.text,
                    )
                    for url, title in links[:10]:
                        actual = re.search(r"uddg=([^&]+)", url)
                        if actual:
                            url = unquote(actual.group(1))
                        title = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
                        if title and url and url.startswith("http"):
                            results.append((title, url))
            except Exception:
                pass

        # 2. Internet Archive structured JSON API (reliable, zero-CAPTCHA fallback)
        try:
            ia_q = '("{}" AND "{}" AND (manual OR schematic OR service))'.format(
                brand.replace('"', ""), model.replace('"', ""),
            )
            resp = await client.get(
                "https://archive.org/advancedsearch.php",
                params={"q": ia_q, "fl[]": ["identifier", "title"], "rows": "6", "output": "json"},
            )
            if resp.status_code == 200:
                docs = resp.json().get("response", {}).get("docs", [])
                for doc in docs:
                    ident = doc.get("identifier")
                    title = doc.get("title") or ident
                    if ident:
                        results.append(("[Archive.org] {}".format(title), "https://archive.org/details/{}".format(ident)))
        except Exception:
            pass

    if not results:
        return (
            "No results found. Try searching manually for:\n"
            '  "{} {} service manual PDF"\n'
            "Recommended archives: elektrotanya.com, hifiengine.com, manualslib.com, archive.org".format(brand, model)
        )

    seen = set()
    unique = []
    for title, url in results:
        if url not in seen:
            seen.add(url)
            unique.append((title, url))

    unique.sort(key=lambda item: -_rank_manual_url(item[1]))

    lines = [
        "Search results for {} {} service manual:".format(brand, model),
        "",
    ]
    for i, (title, url) in enumerate(unique[:12], 1):
        tag = " [PDF]" if url.lower().endswith(".pdf") else ""
        lines.append("{}. {}{}".format(i, title, tag))
        lines.append("   {}".format(url))
        lines.append("")

    lines.append(
        "Use download_service_manual(url=..., brand='{}', model='{}') for direct PDF links, "
        "then extract_manual(pdf_path=...) to convert.".format(brand, model)
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mouser Electronics API Tools & /mouser-order Prompt
# ---------------------------------------------------------------------------

def _fmt_money(amount: float | None, currency: str = "USD") -> str:
    if amount is None:
        return "—"
    prefix = "$" if currency.upper() == "USD" else "{} ".format(currency.upper())
    if amount < 1.0:
        return "{}{:.4f}".format(prefix, amount).rstrip("0").rstrip(".")
    return "{}{:.2f}".format(prefix, amount)


@mcp.tool()
def mouser_search(
    query: str,
    search_type: str = "auto",
    manufacturer: str = "",
    in_stock_only: bool = True,
    quantity: int = 1,
    max_results: int = 10,
) -> str:
    """Search Mouser Electronics API for live stock, pricing, MOQ, lifecycle, and datasheets.

    Supports both part-number lookup (single or pipe-separated list of up to 10 Mouser PNs
    or Manufacturer Part Numbers like 'KSC1815YTA|RC4558P') and keyword search (e.g.
    'Nichicon UPW 470uF 35V radial').

    Requires MOUSER_API_KEY (or MOUSER_SEARCH_API_KEY) environment variable.

    Args:
        query: Part number(s) or free-text component search query.
        search_type: 'auto' (default, detects part number vs keyword), 'part_number', or 'keyword'.
        manufacturer: Optional manufacturer preference/filter (e.g. 'Nichicon', 'onsemi', 'Vishay').
        in_stock_only: Filter keyword searches to in-stock parts (default True).
        quantity: Desired quantity for computing unit price breaks and MOQ warnings (default 1).
        max_results: Maximum parts to show in the table (1-50, default 10).
    """
    q = (query or "").strip()
    if not q:
        return "Error: query cannot be empty."

    mode = (search_type or "auto").strip().lower()
    if mode not in {"auto", "part_number", "keyword"}:
        return "Error: search_type must be 'auto', 'part_number', or 'keyword'."

    qty = max(1, int(quantity))
    limit = max(1, min(50, int(max_results)))
    mfr = (manufacturer or "").strip()

    try:
        use_pn = mode == "part_number" or (mode == "auto" and mouser_client.looks_like_part_number(q))
        if use_pn:
            tokens = [tok.strip() for tok in re.split(r"[|,]+", q) if tok.strip()]
            res = mouser_client.search_by_part_number(tokens, exact=False)
            # If auto-detected part number yielded zero hits, fall back to keyword search
            if mode == "auto" and not res["parts"] and not res["errors"]:
                kw = "{} {}".format(mfr, q).strip() if mfr else q
                res = mouser_client.search_by_keyword(kw, records=limit, in_stock_only=in_stock_only)
                use_pn = False
        else:
            kw = q
            if mfr and mfr.lower() not in q.lower():
                kw = "{} {}".format(mfr, q)
            res = mouser_client.search_by_keyword(kw, records=max(limit, 15), in_stock_only=in_stock_only)
            if not res["parts"] and in_stock_only and not res["errors"]:
                res = mouser_client.search_by_keyword(kw, records=max(limit, 15), in_stock_only=False)
    except (ValueError, PermissionError, RuntimeError) as exc:
        return str(exc)

    raw_parts = res.get("parts") or []
    errors = res.get("errors") or []

    if not raw_parts:
        msg = "No Mouser parts found for `{}`.".format(q)
        if errors:
            msg += "\n\nMouser API notes:\n- " + "\n- ".join(errors)
        return msg

    normalized = [mouser_client.normalize_part(p, qty=qty) for p in raw_parts]
    if mfr:
        mfr_low = mfr.lower()
        mfr_hits = [p for p in normalized if mfr_low in p["manufacturer"].lower()]
        if mfr_hits:
            normalized = mfr_hits + [p for p in normalized if p not in mfr_hits]

    # Sort best repair candidates to the top (in-stock, active, MOQ fits qty, lowest price)
    if not use_pn:
        q_up = q.upper()
        mfr_low = mfr.lower()
        normalized.sort(
            key=lambda p: (
                1 if (mfr_low and mfr_low in p["manufacturer"].lower()) else 0,
                1 if p["stock"] >= qty else (0 if p["stock"] > 0 else -1),
                1 if p["min_qty"] <= qty else 0,
                0 if any(t in p["lifecycle"].lower() for t in ("obsolete", "end of life", "discontinued")) else 1,
                -(p["unit_price"] if p["unit_price"] is not None else 999999.0),
                p["stock"],
            ),
            reverse=True,
        )

    shown = normalized[:limit]
    lines = [
        "# Mouser Search: `{}` ({} shown of {} total)".format(q, len(shown), res.get("total", len(normalized))),
        "Search mode: `{}` | Target qty: **{}**{}".format(
            "part_number" if use_pn else "keyword",
            qty,
            " | Manufacturer hint: `{}`".format(mfr) if mfr else "",
        ),
        "",
        "| Mouser PN | MPN | Manufacturer | Stock | Min/Mult | Unit @ {} | Lifecycle | Description |".format(qty),
        "| --- | --- | --- | ---: | :---: | ---: | --- | --- |",
    ]
    for p in shown:
        price_cell = _fmt_money(p["unit_price"], p["currency"])
        desc_short = p["description"].replace("|", "/")[:68]
        lines.append("| `{}` | `{}` | {} | {:,} | {}/{} | {} | {} | {} |".format(
            p["mouser_part_number"] or "N/A",
            p["manufacturer_part_number"] or "—",
            p["manufacturer"].replace("|", "/"),
            p["stock"],
            p["min_qty"],
            p["mult_qty"],
            price_cell,
            p["lifecycle"],
            desc_short,
        ))

    # Price-break savings, warnings, and product/datasheet links
    notes = []
    for p in shown:
        tag = p["mouser_part_number"] or p["manufacturer_part_number"]
        extras = []
        if p["price_tip"]:
            extras.append("Price break: {}".format(p["price_tip"]))
        if p["warnings"]:
            extras.append("Warnings: {}".format("; ".join(p["warnings"])))
        if p["datasheet_url"]:
            extras.append("[Datasheet]({})".format(p["datasheet_url"]))
        if p["product_url"]:
            extras.append("[Mouser]({})".format(p["product_url"]))
        if extras:
            notes.append("- `{}`: {}".format(tag, " | ".join(extras)))

    if notes:
        lines.append("")
        lines.append("## Details & Links")
        lines.extend(notes)

    if errors:
        lines.append("")
        lines.append("## Mouser API Warnings")
        for err in errors:
            lines.append("- {}".format(err))

    return "\n".join(lines)


def _match_part_from_batch(
    batch_parts: list[dict], part_number: str, qty: int, manufacturer: str = "",
) -> dict | None:
    """Find the best matching part for ``part_number`` from a batched Mouser Search API response."""
    pn_up = part_number.strip().upper()
    if not pn_up or not batch_parts:
        return None
    exact_matches = []
    partial_matches = []
    for raw in batch_parts:
        mpn = str(raw.get("MouserPartNumber") or "").strip().upper()
        mfg = str(raw.get("ManufacturerPartNumber") or "").strip().upper()
        if pn_up in (mpn, mfg):
            exact_matches.append(mouser_client.normalize_part(raw, qty=qty))
        elif (mpn and (pn_up in mpn or mpn.endswith(pn_up))) or (mfg and (pn_up in mfg or mfg in pn_up)):
            partial_matches.append(mouser_client.normalize_part(raw, qty=qty))

    candidates = exact_matches or partial_matches
    if not candidates:
        return None
    return mouser_client.pick_best_part(candidates, query=part_number, qty=qty, manufacturer=manufacturer)


def _default_bom_csv_path(job_name: str) -> Path:
    base_dir = MANUALS_DIR.parent if MANUALS_DIR.name.lower() == "schematics" and MANUALS_DIR.parent.exists() else MANUALS_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    clean_job = _sanitize_name(job_name.strip()) if job_name.strip() else "Mouser Order"
    if not clean_job.lower().endswith("mouser bom"):
        filename = "{} Mouser BOM.csv".format(clean_job)
    else:
        filename = "{}.csv".format(clean_job)
    return base_dir / filename


@mcp.tool()
def mouser_order(
    items: list[dict] | None = None,
    bom_csv_path: str = "",
    action: str = "quote",
    cart_key: str = "",
    job_name: str = "",
    in_stock_only: bool = True,
    save_csv: bool = False,
    output_path: str = "",
) -> str:
    """Verify a parts list via the Mouser API, build an import-ready BOM CSV, or load a Mouser Cart.

    Designed to power the `/mouser-order` repair parts ordering workflow. Never submits a
    paid checkout order automatically — strictly generates verified quotes, Mouser BOM Tool
    CSVs, and pre-checkout Mouser shopping carts for human review.

    Requires MOUSER_API_KEY (or MOUSER_SEARCH_API_KEY) for action='quote', and
    MOUSER_ORDER_API_KEY (or a Cart-enabled MOUSER_API_KEY) for action='cart'/'get_cart'.

    Args:
        items: List of parts to verify/order. Each dict supports:
               - part_number: Mouser PN or Manufacturer Part Number (e.g. 'KSC1815YTA' or '512-KSC1815YTA')
               - keyword: Optional search query when part_number isn't known (e.g. 'Nichicon UPW 470uF 35V')
               - quantity: Desired quantity (int, default 1)
               - customer_part_number (or designator): Optional reference note (e.g. 'SE-A5 Q401')
               - manufacturer: Optional manufacturer preference (e.g. 'Nichicon', 'onsemi')
        bom_csv_path: Optional path to an existing Mouser BOM CSV file to re-verify or add to cart.
        action: 'quote' (default — verify stock/pricing + generate BOM CSV),
                'cart' (verify parts + insert into Mouser Cart via Cart API),
                or 'get_cart' (inspect an existing Mouser Cart by cart_key).
        cart_key: Optional Mouser CartKey GUID (omit on action='cart' to create a new cart).
        job_name: Optional job/equipment name (e.g. 'Job 205 Pioneer SX-750') for headers & CSV filename.
        in_stock_only: Prefer in-stock active parts for keyword lookups (default True).
        save_csv: Write the verified Mouser BOM CSV to disk (default False; always True if output_path set).
        output_path: Optional explicit filesystem path for saving the BOM CSV.
    """
    act = (action or "quote").strip().lower()
    if act not in {"quote", "cart", "get_cart"}:
        return "Error: Invalid action '{}'. Expected 'quote', 'cart', or 'get_cart'.".format(action)

    # --- Action: get_cart ---
    if act == "get_cart":
        try:
            cart = mouser_client.get_cart(cart_key)
        except (ValueError, PermissionError, RuntimeError) as exc:
            return str(exc)
        out = [
            "# Mouser Cart: `{}`".format(cart["cart_key"]),
            "",
        ]
        cart_items = cart.get("items") or []
        if cart_items:
            out.append("| Mouser PN | MPN | Customer PN | Qty | Unit Price | Extended |")
            out.append("| --- | --- | --- | ---: | ---: | ---: |")
            for ci in cart_items:
                out.append("| `{}` | `{}` | {} | {} | {} | {} |".format(
                    ci.get("MouserPartNumber", "—"),
                    ci.get("MfrPartNumber") or ci.get("ManufacturerPartNumber") or "—",
                    str(ci.get("CustomerPartNumber") or "").replace("|", "/"),
                    ci.get("Quantity", "—"),
                    ci.get("UnitPrice", "—"),
                    ci.get("ExtendedPrice", "—"),
                ))
        else:
            out.append("Cart is empty.")
        if cart.get("merchandise_total") is not None:
            out.append("")
            out.append("- **Merchandise Total**: {} {}".format(cart["merchandise_total"], cart["currency"]))
        if cart.get("errors"):
            out.append("")
            out.append("## Mouser Cart Messages")
            for err in cart["errors"]:
                out.append("- {}".format(err))
        return "\n".join(out)

    # --- Collect line items from items list and/or bom_csv_path ---
    requested_items: list[dict] = []
    if bom_csv_path.strip():
        try:
            requested_items.extend(mouser_client.parse_bom_csv(bom_csv_path))
        except Exception as exc:
            return "Error reading BOM CSV: {}".format(exc)

    for raw_item in items or []:
        if not isinstance(raw_item, dict):
            continue
        pn = str(
            raw_item.get("part_number")
            or raw_item.get("mouser_part_number")
            or raw_item.get("mpn")
            or ""
        ).strip()
        kw = str(raw_item.get("keyword") or raw_item.get("query") or raw_item.get("description") or "").strip()
        cpn = str(
            raw_item.get("customer_part_number")
            or raw_item.get("designator")
            or raw_item.get("reference")
            or raw_item.get("ref")
            or ""
        ).strip()
        mfr = str(raw_item.get("manufacturer") or raw_item.get("mfg") or "").strip()
        qty = max(1, mouser_client.parse_int(raw_item.get("quantity") or raw_item.get("qty"), default=1))
        if not pn and not kw:
            continue
        requested_items.append({
            "part_number": pn,
            "keyword": kw,
            "quantity": qty,
            "customer_part_number": cpn,
            "manufacturer": mfr,
        })

    if not requested_items:
        return (
            "Error: No items provided. Pass `items=[{\"part_number\": \"KSC1815YTA\", \"quantity\": 4, "
            "\"customer_part_number\": \"Q401\"}]` and/or `bom_csv_path`."
        )

    # --- Step 1: Batch-verify all part numbers via Mouser Search API ---
    api_warnings: list[str] = []
    unique_pns = list(dict.fromkeys(
        it["part_number"] for it in requested_items if it.get("part_number")
    ))
    batch_parts: list[dict] = []
    if unique_pns:
        try:
            pn_res = mouser_client.search_by_part_number(unique_pns, exact=False)
            batch_parts = pn_res.get("parts") or []
            api_warnings.extend(pn_res.get("errors") or [])
        except (ValueError, PermissionError, RuntimeError) as exc:
            return str(exc)

    # --- Step 2: Resolve every requested line item ---
    resolved_lines: list[dict] = []
    for it in requested_items:
        pn = it.get("part_number", "")
        kw = it.get("keyword", "")
        qty = max(1, int(it.get("quantity", 1)))
        cpn = it.get("customer_part_number", "")
        mfr = it.get("manufacturer", "")

        matched = _match_part_from_batch(batch_parts, pn, qty=qty, manufacturer=mfr) if pn else None
        source = "part_number" if matched else ""

        # Keyword search for keyword-only items or unmatched part numbers
        if matched is None and (kw or pn):
            search_kw = kw or pn
            if mfr and mfr.lower() not in search_kw.lower():
                search_kw = "{} {}".format(mfr, search_kw)
            try:
                kw_res = mouser_client.search_by_keyword(search_kw, records=10, in_stock_only=in_stock_only)
                kw_parts = kw_res.get("parts") or []
                api_warnings.extend(kw_res.get("errors") or [])
                if not kw_parts and in_stock_only:
                    kw_res = mouser_client.search_by_keyword(search_kw, records=10, in_stock_only=False)
                    kw_parts = kw_res.get("parts") or []
                    api_warnings.extend(kw_res.get("errors") or [])
                norm_kw = [mouser_client.normalize_part(p, qty=qty) for p in kw_parts]
                matched = mouser_client.pick_best_part(norm_kw, query=pn or kw, qty=qty, manufacturer=mfr)
                source = "keyword" if matched else "unmatched"
            except (ValueError, PermissionError, RuntimeError) as exc:
                return str(exc)

        resolved_lines.append({
            "query": pn or kw,
            "customer_part_number": cpn,
            "requested_qty": qty,
            "part": matched,
            "source": source or "unmatched",
        })

    # --- Step 3: Compute totals, warnings, and BOM CSV ---
    matched_count = sum(1 for ln in resolved_lines if ln["part"] is not None)
    unmatched_lines = [ln for ln in resolved_lines if ln["part"] is None]
    currency = "USD"
    subtotal = 0.0
    priced_lines = 0
    line_alerts: list[str] = []
    price_break_tips: list[str] = []

    for ln in resolved_lines:
        part = ln["part"]
        ref_label = ln["customer_part_number"] or ln["query"]
        if part is None:
            line_alerts.append("**{}** (`{}`): No matching Mouser part found — search manually or refine specs.".format(
                ref_label, ln["query"],
            ))
            continue
        currency = part["currency"] or currency
        if part["extended_price"] is not None:
            subtotal += part["extended_price"]
            priced_lines += 1
        if part["warnings"]:
            line_alerts.append("**{}** (`{}`): {}".format(
                ref_label, part["mouser_part_number"], "; ".join(part["warnings"]),
            ))
        if part["price_tip"]:
            price_break_tips.append("**{}** (`{}`): {}".format(
                ref_label, part["mouser_part_number"], part["price_tip"],
            ))

    bom_csv = mouser_client.build_mouser_bom_csv(resolved_lines)

    saved_csv_path = ""
    if save_csv or output_path.strip():
        try:
            dest = Path(output_path).expanduser().resolve() if output_path.strip() else _default_bom_csv_path(job_name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(bom_csv, encoding="utf-8")
            saved_csv_path = str(dest)
        except OSError as exc:
            api_warnings.append("Could not save BOM CSV: {}".format(exc))

    # --- Step 4 (optional): Push verified items into Mouser Cart via Cart API ---
    cart_section: list[str] = []
    if act == "cart":
        orderable = [
            {
                "MouserPartNumber": ln["part"]["mouser_part_number"],
                "Quantity": ln["part"]["order_qty"],
                "CustomerPartNumber": ln["customer_part_number"],
            }
            for ln in resolved_lines
            if ln["part"] and ln["part"].get("mouser_part_number") and ln["part"]["mouser_part_number"].upper() != "N/A"
        ]
        if not orderable:
            cart_section.append("## Mouser Cart")
            cart_section.append("Skipped Cart API call: no resolved Mouser part numbers to insert.")
        else:
            try:
                cart_res = mouser_client.insert_cart_items(orderable, cart_key=cart_key)
                cart_section.append("## Mouser Cart Updated")
                cart_section.append("- **CartKey**: `{}` (pass this as `cart_key` to append more items or check with `action='get_cart'`)".format(
                    cart_res["cart_key"] or "(not returned)",
                ))
                cart_section.append("- **Items submitted**: {}".format(len(orderable)))
                if cart_res.get("merchandise_total") is not None:
                    cart_section.append("- **Mouser Cart Merchandise Total**: {} {}".format(
                        cart_res["merchandise_total"], cart_res["currency"],
                    ))
                cart_section.append("- **Checkout**: Review and place your order in My Mouser — this tool never auto-submits payment.")
                if cart_res.get("errors"):
                    cart_section.append("- **Cart API messages**: " + "; ".join(cart_res["errors"]))
            except (ValueError, PermissionError, RuntimeError) as exc:
                cart_section.append("## Mouser Cart (API Call Not Completed)")
                cart_section.append("> {}".format(exc))
                cart_section.append(
                    "Your quote and Mouser BOM CSV below are ready — you can upload the CSV directly at "
                    "https://www.mouser.com/bomtool/ or add a Mouser Order/Cart API key (`MOUSER_ORDER_API_KEY`)."
                )

    # --- Build Markdown Report ---
    title = "# Mouser Order: {}".format(job_name.strip()) if job_name.strip() else "# Mouser Order Quote"
    report: list[str] = [
        title,
        "",
        "Verified via live Mouser API: **{}/{}** line item(s) matched | Estimated merchandise subtotal: **{}** ({} priced item(s))".format(
            matched_count, len(resolved_lines), _fmt_money(subtotal, currency), priced_lines,
        ),
        "",
        "| Ref / Customer PN | Mouser PN | MPN | Mfr | Qty | Stock | Unit | Extended | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for ln in resolved_lines:
        part = ln["part"]
        ref = (ln["customer_part_number"] or ln["query"]).replace("|", "/")
        if part is None:
            report.append("| {} | — | — | — | {} | — | — | — | **NOT FOUND** (`{}`) |".format(
                ref, ln["requested_qty"], ln["query"].replace("|", "/"),
            ))
            continue
        qty_str = (
            "{} (req {})".format(part["order_qty"], ln["requested_qty"])
            if part["order_qty"] != ln["requested_qty"]
            else str(part["order_qty"])
        )
        status = "OK" if not part["warnings"] else "; ".join(part["warnings"])
        report.append("| {} | `{}` | `{}` | {} | {} | {:,} | {} | {} | {} |".format(
            ref,
            part["mouser_part_number"],
            part["manufacturer_part_number"],
            part["manufacturer"].replace("|", "/"),
            qty_str,
            part["stock"],
            _fmt_money(part["unit_price"], part["currency"]),
            _fmt_money(part["extended_price"], part["currency"]),
            status.replace("|", "/"),
        ))

    if cart_section:
        report.append("")
        report.extend(cart_section)

    if line_alerts:
        report.append("")
        report.append("## Stock, Lifecycle & MOQ Alerts")
        for alert in line_alerts:
            report.append("- {}".format(alert))

    if price_break_tips:
        report.append("")
        report.append("## Price-Break Savings Tips")
        for tip in price_break_tips:
            report.append("- {}".format(tip))

    if api_warnings:
        report.append("")
        report.append("## API Notes")
        for w in api_warnings:
            report.append("- {}".format(w))

    if matched_count > 0:
        report.append("")
        report.append("## Mouser BOM Tool CSV")
        if saved_csv_path:
            report.append("Saved to: `{}`".format(saved_csv_path))
            report.append("")
        report.append("```csv")
        report.append(bom_csv.rstrip("\n"))
        report.append("```")

    return "\n".join(report)


@mcp.prompt(
    name="mouser-order",
    title="Mouser Order",
    description="Build a live-verified Mouser parts order (pricing, stock, BOM CSV, and optional Mouser Cart) using the Mouser API.",
)
def mouser_order_prompt(request: str = "") -> str:
    """Slash-command prompt (/mouser-order) for audio repair parts sourcing & ordering via Mouser API."""
    user_req = request.strip() or "(use the parts discussed in this conversation or ask me for the job/parts list)"
    return (
        "Run the Benchmark Audio Repair `/mouser-order` workflow using the `mouser_search` and `mouser_order` tools.\n\n"
        "Request: {req}\n\n"
        "Workflow:\n"
        "1. If a service manual or board assembly is referenced, pull exact original values/ratings via "
        "`get_parts_list`, `search_manual`, or `locate_component` first.\n"
        "2. For any obsolete vintage components (e.g. 2SA/2SC transistors, legacy electrolytics, fusible resistors), "
        "propose proven modern active replacements (e.g. onsemi KSA/KSC, Nichicon UPW/UKL/UHE or Panasonic FC/FM, "
        "WIMA/Kemet film, Vishay NFR25 fusible) and call `mouser_search` to confirm live stock, active lifecycle, "
        "package/lead style, and repair-friendly MOQ (avoid full-reel MOQ 2500 parts).\n"
        "3. Call `mouser_order(items=..., action='quote', job_name=..., save_csv=...)` to verify every line item's "
        "live stock, Min/Mult order quantity, unit & extended pricing, price-break savings tips, and generate the "
        "Mouser BOM Tool CSV (`Mouser Part Number,Manufacturer Part Number,Manufacturer,Customer Part Number,Description,Quantity`).\n"
        "4. Only call `mouser_order(..., action='cart')` if the user asks to push the verified items into a Mouser Cart "
        "(and never submit payment automatically).\n"
        "5. Highlight any out-of-stock, NRND/obsolete, high-MOQ, or price-break-cheaper-at-higher-qty items clearly."
    ).format(req=user_req)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
