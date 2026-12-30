# Service Manual Reader

Converts PDF service manuals into structured markdown + PNG schematics optimized for Claude. Three ways to use it:

1. **Claude Desktop (MCP)** — Claude can search for, extract, and read manuals directly
2. **Finder right-click** — Right-click any PDF → "Extract for Claude"
3. **CLI** — `python3 convert.py manual.pdf`

## Quick Install

```bash
./install.sh
```

This installs everything: Quick Action, MCP server, and dependencies. Restart Claude Desktop after.

## What It Does

Given a service manual PDF, the converter produces:

- **Structured markdown** per section (specs, schematics, adjustments, reconstructed parts-list tables)
- **Adaptive high-resolution PNG schematics** up to 300 DPI (preserving native scan sharpness while capping oversized PDF pages)
- **Offline local OCR** (Apple Vision on macOS Neural Engine, Tesseract 5 CLI fallback) with 2-column table reconstruction, multi-angle schematic label detection, and automatic orientation detection
- **Assembly & semiconductor cross-references** in `_index.md` plus a machine-readable `_manifest.json`
- **Positioned `.text.json` word sidecars** for instant component lookup and zero-API-cost schematic cropping

```
/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics/sx-750-service-manual/
├── _index.md                                    # TOC + metadata + cross-reference
├── 02-specifications.md                         # Specs section
├── 07-circuit-descriptions.md                   # With embedded schematic PNG
├── 12-adjustments.md                            # Bias, tracking procedures
├── 19-parts-location.md                         # Board layout diagrams
├── 37-power-amplifier-assembly-awh-046.md       # Schematic with board tag
├── 38-parts-lists-of-power-amplifier-assembly-awh-046.md
├── power-amplifier-assembly-awh-046-schematic-p057.png
├── power-amplifier-assembly-awh-046-schematic-p058.png
└── ...
```

## Claude Desktop (MCP)

After install, Claude Desktop has these tools:

- **search_service_manual** — Search web + Internet Archive for a service manual PDF
- **download_service_manual** — Download a direct PDF URL into `<Brand Model>` in Schematics
- **extract_manual** — Convert a PDF into markdown, high-res PNGs, local OCR, and `_manifest.json`
- **list_manuals** / **list_downloads** — Browse extracted manuals (with page/board/OCR counts), flag older extractions that need re-extracting, and list PDFs still awaiting extraction
- **read_index** / **read_section** / **get_parts_list** — Read TOC, sections, and extracted parts tables
- **search_manual** — Full-text + designator + semiconductor search across markdown and OCR sidecars
- **get_schematic** — View schematics by board ID or `ALL` (supports `enhance`, `auto_rotate`, and `region` zoom)
- **locate_component** — Pinpoint a designator via OCR/PDF sidecars and return high-res upright crops directly (zero API cost). Also returns every line of manual text that mentions it, so test points (which never appear in parts lists) come back with their expected values from adjustment and troubleshooting tables
- **ic_pinout** — Look up an IC by designator (`IC201`) or part number (`AN6680`): maps one to the other through the parts list and returns schematic crops (pin connections) plus reference voltage/waveform table crops (zero API cost)
- **analyze_schematic** / **cross_check_schematic** / **generate_netlist** — Vision-powered analysis, label coverage verification, and validated SPICE netlists
- **construct_schematic_from_photos** — Reverse-engineer a schematic, BOM, validated SPICE netlist, SVG/PNG schematic diagram, and `_circuits/<BOARD_ID>.json` from both-sides multi-angle PCB photos alone (no service manual required)
- **mouser_search** / **mouser_order** (and `/mouser-order` prompt) — Search Mouser Electronics API for live stock, pricing, MOQ, lifecycle, and datasheets; verify a parts list or BOM CSV, export a Mouser BOM Tool CSV, and optionally populate a pre-checkout Mouser Cart

## CLI Usage

```bash
python3 convert.py "SX-750 Service Manual.pdf"
python3 convert.py manual.pdf --output-dir "/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics"
```

## Manual Setup (if not using install.sh)

**Dependencies:**
```bash
pip3 install -r requirements.txt
```

**MCP server** (requires [uv](https://astral.sh/uv)):
```bash
cd mcp-server && uv sync
```

Then add to `~/Library/Application Support/Claude/claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "service-manual-reader": {
      "command": "/path/to/uv",
      "args": ["--directory", "/path/to/service-manual-reader/mcp-server", "run", "main.py"]
    }
  }
}
```

## Reading Difficult Scans

- Adaptive scan classification automatically applies the right cleanup per scan type: illumination normalization + bleed-through suppression for flatbed grayscale scans, isolated-speckle removal for 1-bit scans (preserving solder dots), horizontal+vertical deskew, and zero distortion on clean digital renders. Original PNGs are never overwritten; analysis and hard retries include original views for comparison.
- Local offline OCR (`ocr_engine.py`, Apple Vision on macOS with Tesseract 5 CLI fallback) detects sideways 90° schematics, runs overlapping multi-angle tile OCR on dense schematics, reconstructs 2-column parts-list Markdown tables, and indexes semiconductor part numbers into `_index.md` and `_manifest.json`.
- Vision passes prefer lossless grayscale PNG under budget (eliminating JPEG ringing around tiny designators), auto-rotate sideways schematics upright, use ephemeral prompt caching on repeated overview pages, run component-centered OCR-guided crops before overlapping 2×2/3×3 grids, and escalate unresolved targets to a bounded stronger-model pass.
- Extraction keeps schematic images on text-bearing pages, detects invisible PDF OCR layers (`render_mode=3`) accurately, and writes positioned PDF/OCR words in adjacent `.text.json` files. Re-extract older manuals to enable local OCR and `_manifest.json`; `list_manuals` lists which ones need it. Re-extracting moves files the new run did not produce (old section `.md` files, images, sidecars) into `_superseded/` inside the manual folder, replaced on each run, so stale sections stop showing up in search results or colliding with new section numbers. `_circuits/` and files you added by hand are left alone.
- `cross_check_schematic` saves per-designator `confirmed`, `uncertain`, or `missing` readings in `_circuits/<BOARD_ID>.json`, with image/crop evidence and source hashes. Unchanged sources reuse those readings; `refresh=true` forces a new check.
- `generate_netlist` supports 2-pin, 3-pin, and multi-pin ICs/connectors, validates against impossible self-shorts and dangling internal nets, and keeps uncertain connections commented out and excluded from saved connectivity.
- `construct_schematic_from_photos` takes component-side (`top_photos`), solder-side (`bottom_photos`), and optional oblique/close-up photos (`additional_photos` or auto-classified `photo_dir`, including iPhone HEIC), mirrors and Lab-CLAHE copper-enhances the solder side into a matching `A1–D4` coordinate grid, runs a 3-pass vision pipeline (multi-angle BOM & alignment → aligned copper trace tracing → prompt-cached high-res 2×2 quadrant refinement), validates electrical sanity, outputs a DMM continuity verification checklist, renders a clean SVG + PNG schematic diagram, and saves `_circuits/<BOARD_ID>.json` under `Schematics/_reconstructed/<board-slug>/` (or an existing `manual_name`'s `_circuits/`).

Set these environment variables in the MCP server's `env` configuration or CLI environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SCHEMATIC_PREPROCESS` | `1` | Set to `0` to disable scan cleanup. |
| `SCHEMATIC_OCR` | `auto` | Local OCR backend: `auto` (Apple Vision on macOS, else Tesseract), `vision`, `tesseract`, or `0`/`off`. |
| `SCHEMATIC_VISION_MODEL` | `claude-haiku-5-5` | Fast base vision model for section detection and initial tile triage. |
| `SCHEMATIC_HARD_MODEL` | `claude-sonnet-5-5` | Stronger model for unresolved crop retries. |
| `SCHEMATIC_ANALYSIS_MODEL` | `SCHEMATIC_HARD_MODEL` (`claude-sonnet-5-5`) | Model used by `analyze_schematic` and by the first full-page tracing pass of `generate_netlist` (`analyze_schematic` can also be overridden per call via `model="claude-opus-5-5"`). |
| `SCHEMATIC_MAX_HARD_CALLS` | `4` | Maximum hard-model calls per cross-check/netlist invocation; `0` disables escalation, maximum `20`. |
| `SERVICE_MANUAL_DIR` | `.../Benchmark Audio Repair/Schematics` | Optional override for the shared Schematics storage directory. |
| `MOUSER_API_KEY` | *(unset)* | Mouser API key for `mouser_search` and `mouser_order` (used for both Search and Cart unless split keys are set). |
| `MOUSER_SEARCH_API_KEY` | *(falls back to `MOUSER_API_KEY`)* | Dedicated Mouser Search API key (if you manage Search and Order/Cart keys separately). |
| `MOUSER_ORDER_API_KEY` | *(falls back to `MOUSER_CART_API_KEY` / `MOUSER_API_KEY`)* | Dedicated Mouser Order/Cart API key required for `mouser_order(..., action="cart")` and `action="get_cart"`. |

Vision requests use your Anthropic account and incur API charges. Tests mock those requests and do not spend API credits. The hard-call cap does not limit base-model calls. Restart the MCP client after changing configuration.

Downloads and extracted manuals now share `/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics`. PDFs retain their `<Brand Model>` folders; extracted assets go under `<manual-name>`. Existing files in older locations are not moved automatically. `--output-dir` still overrides CLI extraction storage.

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 ~/.venvs/service-manual-reader/bin/python -m unittest test_vision -v
```
