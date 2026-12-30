# Service Manual Reader — MCP Server Integration Guide

## Overview

A local MCP (Model Context Protocol) server that extracts electronics service manual PDFs into structured data, analyzes schematic images via Claude vision, and generates SPICE netlists with full circuit connectivity. Designed to be consumed by desktop applications over stdio JSON-RPC.

## Transport

- **Protocol:** MCP over stdio (JSON-RPC 2.0 with `Content-Length` framing)
- **Launch command:**
  ```
  ~/.local/bin/uv --directory /path/to/service-manual-reader/mcp-server run main.py
  ```
- **Environment:** Requires `ANTHROPIC_API_KEY` for vision-based tools (`analyze_schematic`, `cross_check_schematic`, `generate_netlist`, `construct_schematic_from_photos`), and `MOUSER_API_KEY` (or separate `MOUSER_SEARCH_API_KEY` + `MOUSER_ORDER_API_KEY`) for Mouser ordering tools (`mouser_search`, `mouser_order`)

### Swift Integration

```swift
let process = Process()
process.executableURL = URL(fileURLWithPath: "\(HOME)/.local/bin/uv")
process.arguments = ["--directory", "/path/to/mcp-server", "run", "main.py"]
process.environment = ["ANTHROPIC_API_KEY": apiKey]

let stdin = Pipe()
let stdout = Pipe()
process.standardInput = stdin
process.standardOutput = stdout
process.launch()

// Send:  "Content-Length: N\r\n\r\n{JSON-RPC request}"
// Read:  "Content-Length: N\r\n\r\n{JSON-RPC response}"
```

## Tools

### Manual Management

| Tool | Parameters | Returns |
|------|-----------|---------|
| `extract_manual` | `pdf_path: String, run_ocr: Bool = true, vision_sections: Bool = false` | Status message. Extracts PDF → `Schematics/<name>/` with high-res PNGs, OCR text/tables, `.text.json` sidecars, `_index.md`, and `_manifest.json` |
| `list_manuals` | — | Current extractions (page/board/OCR counts), older extractions flagged for re-extract, PDFs awaiting extraction, and download folders already extracted |
| `search_service_manual` | `brand: String, model: String` | Ranked web + Internet Archive search results with download links |
| `download_service_manual` | `url: String, brand: String = "", model: String = "", filename: String = "", folder_name: String = ""` | Downloads PDF to `Schematics/<Brand Model>/` and returns path for `extract_manual` |
| `list_downloads` | — | Lists downloaded PDFs under the Schematics directory (with subfolder paths) |

### Reading & Local Inspection (no Anthropic API key required)

| Tool | Parameters | Returns |
|------|-----------|---------|
| `read_index` | `manual_name: String` | Full `_index.md` — TOC, metadata, board assemblies, semiconductor cross-reference |
| `read_section` | `manual_name: String, section: String, text_only: Bool = false` | Markdown text + upright-rotated images (as base64 `ImageContent`) |
| `search_manual` | `manual_name: String, query: String, max_results: Int = 20` | Full-text + designator + semiconductor search across markdown and `.text.json` sidecars |
| `get_parts_list` | `manual_name: String, board_id: String = ""` | Extracted parts list tables for a board assembly (or entire manual) |
| `get_schematic` | `manual_name: String, board_id: String, page: Int = 0, enhance: Bool = false, auto_rotate: Bool = true, region: String = ""` | Schematic/parts list images for a board (or `'ALL'`). Supports on-the-fly cleanup, upright rotation, and region zooming (`'top-left'`, `'center'`, `'x0,y0,x1,y1'`) |
| `locate_component` | `manual_name: String, designator: String, board_id: String = "", padding: Float = 0.14, enhance: Bool = true, auto_rotate: Bool = true, max_crops: Int = 3` | Matching parts-list rows, manual text lines mentioning the designator (test-point values), and high-res cleaned upright zoomed crops centered on the component from `.text.json` sidecars |
| `ic_pinout` | `manual_name: String, ic: String, max_crops: Int = 4` | Designator ↔ part-number mapping from the parts list, text mentions, and crops of the IC on the schematic plus its reference voltage/waveform table |

### Vision Analysis (requires ANTHROPIC_API_KEY)

| Tool | Parameters | Returns |
|------|-----------|---------|
| `analyze_schematic` | `manual_name: String, board_id: String, page: Int, end_page: Int = 0, detail_crops: Bool = true, model: String = ""` | Parts-list-grounded circuit analysis using `SCHEMATIC_ANALYSIS_MODEL` (default `claude-sonnet-5-5`, overridable per call e.g. `claude-opus-5-5`), with 2×2 high-res quadrant crops and optional multi-page foldout spread support (`end_page`) |
| `cross_check_schematic` | `manual_name: String, board_id: String, parts_list_page: Int = 0, refresh: Bool = false` | Label coverage report, overlapping crops, bounded stronger-model retries, and persisted source-validated readings |
| `generate_netlist` | `manual_name: String, board_id: String, save_json: Bool = true` | SPICE netlist + updates `_circuits/<board_id>.json` with traced connectivity |
| `construct_schematic_from_photos` | `board_name: String, top_photos: [String]? = null, bottom_photos: [String]? = null, additional_photos: [String]? = null, photo_dir: String = "", flip_axis: String = "auto", board_notes: String = "", manual_name: String = "", detail_crops: Bool = true, render_schematic: Bool = true, save_output: Bool = true, model: String = ""` | Reconstructs a schematic from both-sides multi-angle PCB photos alone (JPG/PNG/WebP/TIFF/HEIC). Returns markdown report (BOM, traced copper paths, sanity warnings, DMM continuity checklist, SPICE netlist) + inline rendered schematic PNG, and writes `_circuits/<BOARD_ID>.json`, `.cir`, `.svg`, `.png`, and top/bottom alignment comparison image |

### Mouser Parts Sourcing & Ordering (requires MOUSER_API_KEY)

| Tool / Prompt | Parameters | Returns |
|------|-----------|---------|
| `mouser_search` | `query: String, search_type: String = "auto", manufacturer: String = "", in_stock_only: Bool = true, quantity: Int = 1, max_results: Int = 10` | Live Mouser Search API v1 results (part number batch or keyword): Mouser PN, MPN, stock, Min/Mult, unit price @ qty, bulk price-break tips, lifecycle, and datasheet/product links |
| `mouser_order` | `items: [Object]? = null, bom_csv_path: String = "", action: String = "quote", cart_key: String = "", job_name: String = "", in_stock_only: Bool = true, save_csv: Bool = false, output_path: String = ""` | Verifies parts or an existing BOM CSV against Mouser API, computes subtotal & MOQ/lifecycle/stock alerts, generates/saves a Mouser BOM Tool CSV, and (with `action="cart"` / `"get_cart"`) creates/appends/reads a pre-checkout Mouser Cart. Never submits paid checkout automatically |
| Prompt `mouser-order` | `request: String = ""` | MCP prompt (`/mouser-order` slash command) guiding Claude through service-manual lookup → `mouser_search` → `mouser_order` |

## Data Model — `_circuits/<board_id>.json`

An optional `schematicReadings` object stores per-designator `status` (`confirmed`, `uncertain`, `missing`), evidence (image filename, normalized original-image crop bounds, source, and vision model when applicable), source hashes, and processing settings. `confirmed` means read without an uncertainty marker, not technician-verified. These readings do not certify connectivity. Existing component metadata is preserved when saving readings; netlist generation excludes unresolved connections from saved nets.

When constructed from PCB photographs via `construct_schematic_from_photos`, an optional `photoReconstruction` object records source photo paths/SHA-256 hashes, bottom-to-top alignment (`flipAxis`, `bottomRotationCW`), layer estimate, alignment landmarks, traced copper notes, sanity warnings, DMM continuity checks, and excluded unresolved SPICE lines. Standalone photo reconstructions default to `Schematics/_reconstructed/<board-slug>/_circuits/<BOARD_ID>.json`.

PDF extraction also writes `.text.json` sidecars alongside page images. These contain positioned words and distinguish visible text from hidden OCR. Old extractions remain readable without sidecars; re-extract them for text-assisted vision.

Vision models, preprocessing, and hard-call budgets are configurable through the `SCHEMATIC_*` environment variables documented in [readme.md](readme.md#reading-difficult-scans).

This is the primary data file for 3D assembly rendering. Located at:
```
/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics/<manual-name>/_circuits/<BOARD_ID>.json
```

### Schema

```json
{
  "id": "marantz_2250_p800",
  "name": "Marantz 2250 P800 Power Supply",
  "description": "Power supply circuit for Marantz 2250 receiver",

  "components": [
    {
      "designator": "HB01",
      "id": "HB01",
      "type": "transistor_npn",
      "value": "",
      "description": "Power transistor",
      "functionalBlock": "power_stage",
      "position": [-0.4, 0.3, 0],
      "pins": [
        { "id": "B", "label": "", "netID": "n1" },
        { "id": "C", "label": "", "netID": "VCC" },
        { "id": "E", "label": "", "netID": "n2" }
      ]
    }
  ],

  "functionalBlocks": [
    {
      "id": "power_stage",
      "name": "Power Transistors",
      "description": "Main power amplification stage",
      "color": "red",
      "componentIDs": ["HB01", "HB02", "HB03", "HB04", "HB05", "HB06", "HB07"]
    }
  ],

  "nets": [
    {
      "id": "VCC",
      "connectedPins": [
        { "componentID": "HB01", "pinID": "C" },
        { "componentID": "C807", "pinID": "+" },
        { "componentID": "C810", "pinID": "1" }
      ]
    }
  ]
}
```

### Field Reference

**Component:**
| Field | Type | Description |
|-------|------|-------------|
| `designator` | String | Reference designator (R807, C807, HB01, J801) |
| `type` | String | `resistor`, `capacitor`, `capacitor_electrolytic`, `transistor_npn`, `transistor_pnp`, `connector`, `diode`, `inductor` |
| `value` | String | Component value ("820Ω", "470µF", "2200µF", "0.1µF", or empty) |
| `description` | String | Functional description ("Base resistor", "Filter capacitor") |
| `functionalBlock` | String | ID of the parent functional block |
| `position` | [Float, Float, Float] | 3D position hint (x, y, z) — normalized coordinates |
| `pins` | [Pin] | Ordered pin list. Pin order matters for SPICE mapping. |

**Pin:**
| Field | Type | Description |
|-------|------|-------------|
| `id` | String | Pin identifier. Transistors: `B`, `C`, `E`. Passives: `1`, `2`. Electrolytic: `+`, `-`. |
| `netID` | String | Net this pin connects to (matches a `nets[].id`) |

**Functional Block:**
| Field | Type | Description |
|-------|------|-------------|
| `id` | String | Block identifier (e.g. `power_stage`, `bias_circuit`) |
| `name` | String | Human-readable name ("Power Transistors", "Bias Network") |
| `description` | String | What this block does in the circuit |
| `color` | String | Suggested render color (red, green, blue, orange, purple, yellow) |
| `componentIDs` | [String] | Designators of components in this block |

**Net:**
| Field | Type | Description |
|-------|------|-------------|
| `id` | String | Net name. Named: `VCC`, `VEE`, `GND`, signal names. Anonymous: `n1`, `n2`, `n_B01`, `n_drive01` |
| `connectedPins` | [ConnectedPin] | All component pins on this net |

## Typical Workflow for 3D Assembly

1. **`list_manuals`** → get available manual names
2. **`read_index(manual_name)`** → get board assembly IDs (`P800`, `P700`, `PE11`, etc.)
3. **`generate_netlist(manual_name, board_id)`** → traces schematic, produces SPICE netlist, writes `_circuits/<board_id>.json`
4. **Read `_circuits/<board_id>.json` directly from disk** → parse components, positions, functional blocks, and net connectivity for 3D rendering

### Rendering Hints

- **`position`** values are normalized ~[-1, 1] and represent approximate schematic layout. Use as initial 3D placement seeds.
- **`functionalBlock` + `color`** group related components visually. Use block colors for grouping or highlighting in the 3D scene.
- **`nets`** define electrical connectivity — render as wires/traces between the connected pins.
- **Pin order** in `pins` array maps directly to SPICE node order:
  - Transistors: `[collector, base, emitter]`
  - 2-terminal: `[pin1, pin2]`
  - Electrolytic: `[+, -]`

## Available Boards (Marantz 2250)

| Board ID | Name | Components |
|----------|------|------------|
| `P800` | Power Supply | 25 (7 transistors, 7 bias resistors, 4 caps, 7 connectors) |
| `P700` | Main Amplifier | Amplifier stages with feedback network |
| `PE11` | Pre-Tone Amplifier | Cascaded amplifier stages |
| `PHO1` | Filter | RIAA equalization network |
| `PC01` | Dolby FM Assembly | Dolby noise reduction |
| `MODEL 2528` | Mechanical | U.S. market model |
