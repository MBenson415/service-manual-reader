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
import ocr_engine
from schematic_imaging import (
    detect_content_bbox,
    encode_image_for_vision,
    map_bbox_from_rotated,
    map_bbox_to_rotated,
    preprocess_image,
    preprocessing_enabled,
    rotate_image_cw,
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
    return re.sub(r"^[QX]_", "", spice_name.upper())


def _parse_spice_lines(text: str) -> tuple[list[dict], set[str]]:
    """Parse SPICE netlist text from vision output (2-pin, 3-pin, and multi-pin ICs/connectors)."""
    entries = []
    netted = set()

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("*") or line.startswith(".") or "NONE_FOUND" in line:
            continue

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
# Entry point
# ---------------------------------------------------------------------------

def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
