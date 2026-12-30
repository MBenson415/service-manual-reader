"""Deterministic SVG and PNG schematic renderer for reconstructed PCB circuits.

Renders circuit JSON (compatible with ``_circuits/<BOARD_ID>.json``) plus optional
unresolved SPICE entries into a clean, readable electronic schematic with standard
IEEE/IEC symbols, functional block grouping, power/ground rail flags, local
orthogonal wires, net badges, and amber dashed styling for uncertain connections.
"""

from __future__ import annotations

import html
import math
import re
from collections import defaultdict

import pymupdf
from PIL import Image


_GND_NET_RE = re.compile(
    r"^(?:[ADP]?GND\d*|GROUND|0|COM|COMMON|CHASSIS|EARTH|SGND)$",
    re.IGNORECASE,
)
_POS_RAIL_RE = re.compile(
    r"^(?:\+\d+(?:\.\d+)?V\w*|V(?:CC|DD|PP|BAT|BUS|REG|REF)\w*|\+B\d*|B\+|AC_?IN\d*|PWR\w*)$",
    re.IGNORECASE,
)
_NEG_RAIL_RE = re.compile(
    r"^(?:-\d+(?:\.\d+)?V\w*|V(?:EE|SS)\w*|-B\d*|B-)$",
    re.IGNORECASE,
)

_BLOCK_PALETTES = {
    "red": ("#FEF2F2", "#DC2626", "#991B1B"),
    "blue": ("#EFF6FF", "#2563EB", "#1E40AF"),
    "green": ("#F0FDF4", "#16A34A", "#166534"),
    "orange": ("#FFF7ED", "#EA580C", "#9A3412"),
    "purple": ("#FAF5FF", "#9333EA", "#6B21A8"),
    "yellow": ("#FEFCE8", "#CA8A04", "#854D0E"),
    "teal": ("#F0FDFA", "#0D9488", "#115E59"),
    "slate": ("#F8FAFC", "#475569", "#1E293B"),
}

_NET_BADGE_COLORS = (
    ("#E0F2FE", "#0369A1"),
    ("#ECFDF5", "#047857"),
    ("#F3E8FF", "#7E22CE"),
    ("#FCE7F3", "#BE185D"),
    ("#EEF2FF", "#4338CA"),
    ("#ECFCCB", "#4D7C0F"),
    ("#CFFAFE", "#0E7490"),
    ("#F1F5F9", "#334155"),
)


def _esc(text: str) -> str:
    return html.escape(str(text or ""), quote=True)


def _classify_net(net_name: str) -> str:
    """Return 'empty', 'uncertain', 'gnd', 'pos_rail', 'neg_rail', or 'signal'."""
    name = (net_name or "").strip()
    if not name:
        return "empty"
    if "?" in name:
        return "uncertain"
    if _GND_NET_RE.match(name):
        return "gnd"
    if _NEG_RAIL_RE.match(name):
        return "neg_rail"
    if _POS_RAIL_RE.match(name):
        return "pos_rail"
    return "signal"


def _net_color(net_name: str) -> tuple[str, str]:
    idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(net_name)) % len(_NET_BADGE_COLORS)
    return _NET_BADGE_COLORS[idx]


def _normalize_comp_type(comp_type: str, designator: str, pin_count: int) -> str:
    t = (comp_type or "").strip().lower()
    if t in {
        "resistor", "potentiometer", "capacitor", "capacitor_electrolytic",
        "inductor", "diode", "zener", "led", "transistor_npn", "transistor_pnp",
        "transistor", "mosfet", "ic", "module", "connector", "fuse", "switch", "relay",
        "transformer", "crystal", "jumper", "test_point",
    }:
        return t
    if "module" in t or "daughter" in t or "cob" in t:
        return "module"
    prefix_m = re.match(r"^[A-Z]+", (designator or "").upper())
    prefix = prefix_m.group() if prefix_m else ""
    if prefix == "R":
        return "resistor"
    if prefix in {"VR", "RV", "POT"}:
        return "potentiometer"
    if prefix == "C":
        return "capacitor"
    if prefix == "L":
        return "inductor"
    if prefix == "ZD":
        return "zener"
    if prefix == "LED":
        return "led"
    if prefix in {"D", "CR"}:
        return "diode"
    if prefix in {"Q", "TR"} and pin_count <= 3:
        return "transistor"
    if prefix in {"IC", "U"} or pin_count > 3:
        return "ic" if prefix in {"IC", "U"} else "connector"
    if prefix in {"J", "CN", "P", "CON"}:
        return "connector"
    if prefix == "F":
        return "fuse"
    if prefix in {"S", "SW"}:
        return "switch"
    if prefix in {"RY", "RL", "K"}:
        return "relay"
    if prefix == "T":
        return "transformer"
    if prefix in {"X", "Y"}:
        return "crystal"
    if prefix in {"JP", "W"}:
        return "jumper"
    if prefix == "TP":
        return "test_point"
    return "component"


def _bare_desig(name: str) -> str:
    return re.sub(r"^[QX]_", "", (name or "").strip().upper())


def _natural_sort_key(comp: dict) -> tuple:
    pos = comp.get("boardPosition")
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        try:
            # Quantize y into horizontal bands so left-to-right order feels natural
            return (0, round(float(pos[1]) * 4.0), float(pos[0]), comp.get("designator", ""))
        except (TypeError, ValueError):
            pass
    desig = comp.get("designator", "")
    m = re.match(r"^([A-Z]+)(\d+)(.*)$", desig.upper())
    if m:
        return (1, m.group(1), int(m.group(2)), m.group(3))
    return (2, desig, 0, "")


def _merge_display_components(
    circuit_data: dict, unresolved_entries: list[dict] | None,
) -> list[dict]:
    """Combine resolved circuit components with unresolved SPICE pins for visual display."""
    by_desig: dict[str, dict] = {}
    order: list[str] = []

    for raw in circuit_data.get("components", []):
        desig = _bare_desig(raw.get("designator", ""))
        if not desig:
            continue
        pins = []
        for pin in raw.get("pins", []):
            net = str(pin.get("netID", "") or "").strip()
            pins.append({
                "id": str(pin.get("id", "")),
                "netID": net,
                "uncertain": "?" in net,
            })
        comp = {
            "designator": desig,
            "type": _normalize_comp_type(raw.get("type", ""), desig, len(pins)),
            "value": str(raw.get("value", "") or ""),
            "description": str(raw.get("description", "") or ""),
            "functionalBlock": str(raw.get("functionalBlock", "") or ""),
            "boardPosition": raw.get("boardPosition"),
            "pins": pins,
            "uncertain_value": "?" in str(raw.get("value", "") or ""),
        }
        by_desig[desig] = comp
        order.append(desig)

    for entry in unresolved_entries or []:
        desig = _bare_desig(entry.get("designator", ""))
        if not desig:
            continue
        nodes = [str(n) for n in entry.get("nodes", [])]
        val = str(entry.get("value", "") or "")
        if desig not in by_desig:
            ctype = _normalize_comp_type("", desig, len(nodes))
            if ctype in {"transistor", "transistor_npn", "transistor_pnp"} and len(nodes) == 3:
                pin_ids = ["C", "B", "E"]
            elif ctype == "potentiometer" and len(nodes) == 3:
                pin_ids = ["1", "W", "3"]
            else:
                pin_ids = [str(i + 1) for i in range(len(nodes))]
            by_desig[desig] = {
                "designator": desig,
                "type": ctype,
                "value": val,
                "description": "",
                "functionalBlock": "",
                "boardPosition": None,
                "pins": [
                    {"id": pid, "netID": net, "uncertain": "?" in net or "?" in val}
                    for pid, net in zip(pin_ids, nodes)
                ],
                "uncertain_value": "?" in val,
            }
            order.append(desig)
        else:
            comp = by_desig[desig]
            if not comp["value"] and val:
                comp["value"] = val
                comp["uncertain_value"] = "?" in val
            # Map SPICE nodes onto pins only where resolved netID is still empty
            pins = comp["pins"]
            if len(nodes) == 3 and {p["id"].upper() for p in pins} == {"C", "B", "E"}:
                ordered_ids = ["C", "B", "E"]
                pin_lookup = {p["id"].upper(): p for p in pins}
                for pid, net in zip(ordered_ids, nodes):
                    p = pin_lookup[pid]
                    if not p["netID"]:
                        p["netID"] = net if "?" in net else net + "?"
                        p["uncertain"] = True
            else:
                for i, net in enumerate(nodes):
                    if i < len(pins):
                        if not pins[i]["netID"]:
                            pins[i]["netID"] = net if "?" in net else net + "?"
                            pins[i]["uncertain"] = True
                    else:
                        pins.append({
                            "id": str(i + 1),
                            "netID": net if "?" in net else net + "?",
                            "uncertain": True,
                        })

    return [by_desig[d] for d in order]


def _cell_size(comp: dict) -> tuple[int, int]:
    ctype = comp["type"]
    n_pins = max(len(comp["pins"]), 2)
    max_net_len = max((min(14, len(p.get("netID", ""))) for p in comp["pins"]), default=4)
    extra_w = max(0, (max_net_len - 8) * 10)
    if ctype in {"ic", "module", "connector", "relay", "transformer"} or n_pins > 3:
        side_pins = max(2, math.ceil(n_pins / 2)) if ctype != "connector" else n_pins
        h = max(168, 76 + side_pins * 26)
        w = (376 if ctype != "connector" else 300) + extra_w
        return w, h
    if ctype in {"transistor", "transistor_npn", "transistor_pnp", "mosfet", "potentiometer"}:
        return 290 + extra_w, 156
    return 280 + extra_w, 136


def _draw_pin_termination(
    parts: list[str],
    px: float,
    py: float,
    direction: str,
    net_name: str,
    *,
    uncertain: bool = False,
    suppress_badge: bool = False,
    inline_rails: bool = False,
) -> tuple[float, float]:
    """Draw a pin lead stub plus GND/power-rail symbol or signal net flag.

    When ``inline_rails=True`` (used on tightly-spaced multi-pin IC/connector rows),
    GND and power rails render as compact horizontal colored badges so they never
    collide vertically with neighboring pins.
    Returns the outer wire endpoint ``(ex, ey)`` for optional direct wire routing.
    """
    kind = _classify_net(net_name)
    if uncertain and kind != "empty":
        kind = "uncertain"

    dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[direction]
    stub_len = 26 if (kind in {"signal", "uncertain", "empty"} or inline_rails) else 20
    ex = px + dx * stub_len
    ey = py + dy * stub_len

    stroke = "#D97706" if kind == "uncertain" else "#1E293B"
    dash = ' stroke-dasharray="4,3"' if kind == "uncertain" else ""
    parts.append(
        '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="{}" stroke-width="1.8"{}/>'.format(
            px, py, ex, ey, stroke, dash,
        )
    )

    if kind == "empty":
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="2.6" fill="none" stroke="#94A3B8" stroke-width="1.4"/>'.format(ex, ey)
        )
        return ex, ey

    if kind == "gnd" and not inline_rails:
        # Route a small vertical drop into a 3-bar ground rake symbol
        gx = ex
        gy = ey + (14 if direction != "up" else -14)
        if direction in ("left", "right"):
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                    ex, ey, gx, gy,
                )
            )
            ey_g = gy
        else:
            ey_g = ey
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.0"/>'.format(
                gx - 10, ey_g, gx + 10, ey_g,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                gx - 6.5, ey_g + 4.5, gx + 6.5, ey_g + 4.5,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.6"/>'.format(
                gx - 3, ey_g + 9, gx + 3, ey_g + 9,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="9.5" font-weight="600" fill="#334155">{}</text>'.format(
                gx, ey_g + 19, _esc(net_name),
            )
        )
        return ex, ey

    if kind in {"pos_rail", "neg_rail"} and not inline_rails:
        is_pos = kind == "pos_rail"
        color = "#B91C1C" if is_pos else "#1D4ED8"
        ry = ey - 14 if is_pos else ey + 14
        if direction in ("left", "right"):
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="{}" stroke-width="1.8"/>'.format(
                    ex, ey, ex, ry, color,
                )
            )
        else:
            ry = ey
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="{}" stroke-width="2.4"/>'.format(
                ex - 9, ry, ex + 9, ry, color,
            )
        )
        ty = ry - 5 if is_pos else ry + 12
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="10" font-weight="700" fill="{}">{}</text>'.format(ex, ty, color, _esc(net_name))
        )
        return ex, ey

    if suppress_badge:
        return ex, ey

    # Signal, uncertain, or compact inline power/GND net flag pill
    label = net_name[:14] if len(net_name) <= 14 else net_name[:13] + "…"
    pill_w = max(30, len(label) * 6.5 + 12)
    pill_h = 16
    if direction == "left":
        bx = ex - pill_w
        by = ey - pill_h / 2
    elif direction == "right":
        bx = ex
        by = ey - pill_h / 2
    elif direction == "up":
        bx = ex - pill_w / 2
        by = ey - pill_h
    else:
        bx = ex - pill_w / 2
        by = ey

    if kind == "uncertain":
        bg, fg, border = "#FEF3C7", "#B45309", "#D97706"
        p_dash = ' stroke-dasharray="3,2"'
    elif kind == "gnd":
        bg, fg, border = "#E2E8F0", "#0F172A", "#334155"
        p_dash = ""
    elif kind == "pos_rail":
        bg, fg, border = "#FEE2E2", "#B91C1C", "#DC2626"
        p_dash = ""
    elif kind == "neg_rail":
        bg, fg, border = "#DBEAFE", "#1D4ED8", "#2563EB"
        p_dash = ""
    else:
        bg, fg = _net_color(net_name)
        border = fg
        p_dash = ""

    parts.append(
        '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" rx="4" '
        'fill="{}" stroke="{}" stroke-width="1.2"{}/>'.format(bx, by, pill_w, pill_h, bg, border, p_dash)
    )
    parts.append(
        '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" dominant-baseline="central" '
        'font-family="Menlo, Monaco, monospace" font-size="9.5" font-weight="700" fill="{}">{}</text>'.format(
            bx + pill_w / 2, by + pill_h / 2, fg, _esc(label),
        )
    )
    return ex, ey


def _draw_component_symbol(
    parts: list[str],
    comp: dict,
    cx: float,
    cy: float,
    cell_w: float,
    cell_h: float,
    direct_pin_keys: set[tuple[str, str]],
) -> dict[str, tuple[float, float, str]]:
    """Draw a component symbol and its pin terminations; return pin endpoints map."""
    ctype = comp["type"]
    desig = comp["designator"]
    val = comp["value"]
    pins = comp["pins"]
    val_color = "#B45309" if comp.get("uncertain_value") else "#475569"
    endpoints: dict[str, tuple[float, float, str]] = {}

    def _pin_at(idx: int, fallback_id: str) -> dict:
        if idx < len(pins):
            return pins[idx]
        return {"id": fallback_id, "netID": "", "uncertain": False}

    def _emit_pin(px: float, py: float, direction: str, pin: dict, *, inline_rails: bool = False):
        key = (desig, pin["id"])
        suppress = key in direct_pin_keys
        ex, ey = _draw_pin_termination(
            parts, px, py, direction, pin.get("netID", ""),
            uncertain=bool(pin.get("uncertain")),
            suppress_badge=suppress,
            inline_rails=inline_rails,
        )
        endpoints[pin["id"]] = (ex, ey, direction)

    # --- Multi-pin IC / Module / Relay / Transformer ---
    if ctype in {"ic", "module", "relay", "transformer"} or (ctype != "connector" and len(pins) > 3):
        n_pins = max(len(pins), 4)
        left_n = math.ceil(n_pins / 2)
        right_n = n_pins - left_n
        box_w = 136
        row_step = 24
        box_h = max(72, max(left_n, right_n) * row_step + 24)
        x0 = cx - box_w / 2
        y0 = cy - box_h / 2

        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" rx="4" '
            'fill="#FFFFFF" stroke="#0F172A" stroke-width="2"/>'.format(x0, y0, box_w, box_h)
        )
        if ctype == "ic":
            parts.append(
                '<path d="M {:.1f} {:.1f} A 8 8 0 0 0 {:.1f} {:.1f}" fill="none" stroke="#0F172A" stroke-width="1.6"/>'.format(
                    cx - 8, y0, cx + 8, y0,
                )
            )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="12" font-weight="700" fill="#0F172A">{}</text>'.format(cx, cy - 4, _esc(desig))
        )
        if val:
            short_val = val[:15] if len(val) <= 15 else val[:14] + "…"
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                'font-size="10" fill="{}">{}</text>'.format(cx, cy + 12, val_color, _esc(short_val))
            )

        for i in range(left_n):
            pin = _pin_at(i, str(i + 1))
            py = y0 + 20 + i * row_step
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="start" dominant-baseline="central" '
                'font-family="Menlo, monospace" font-size="9" fill="#64748B">{}</text>'.format(
                    x0 + 6, py, _esc(pin["id"]),
                )
            )
            _emit_pin(x0, py, "left", pin, inline_rails=True)

        for j in range(right_n):
            idx = left_n + j
            pin = _pin_at(idx, str(idx + 1))
            py = y0 + 20 + j * row_step
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="end" dominant-baseline="central" '
                'font-family="Menlo, monospace" font-size="9" fill="#64748B">{}</text>'.format(
                    x0 + box_w - 6, py, _esc(pin["id"]),
                )
            )
            _emit_pin(x0 + box_w, py, "right", pin, inline_rails=True)
        return endpoints

    # --- Connector / Header ---
    if ctype == "connector":
        n_pins = max(len(pins), 2)
        box_w = 78
        row_step = 24
        box_h = max(56, n_pins * row_step + 18)
        x0 = cx - box_w / 2 - 20
        y0 = cy - box_h / 2
        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" rx="3" '
            'fill="#F8FAFC" stroke="#0F172A" stroke-width="2"/>'.format(x0, y0, box_w, box_h)
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11.5" font-weight="700" fill="#0F172A">{}</text>'.format(x0 + box_w / 2, y0 - 8, _esc(desig))
        )
        if val:
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                'font-size="10" fill="{}">{}</text>'.format(x0 + box_w / 2, y0 + box_h + 14, val_color, _esc(val[:20]))
            )
        for i in range(n_pins):
            pin = _pin_at(i, str(i + 1))
            py = y0 + 18 + i * row_step
            parts.append(
                '<circle cx="{:.1f}" cy="{:.1f}" r="4" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(
                    x0 + box_w - 14, py,
                )
            )
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="start" dominant-baseline="central" '
                'font-family="Menlo, monospace" font-size="9.5" fill="#475569">{}</text>'.format(
                    x0 + 8, py, _esc(pin["id"]),
                )
            )
            _emit_pin(x0 + box_w, py, "right", pin, inline_rails=True)
        return endpoints

    # --- Transistor (NPN / PNP / generic BJT) ---
    if ctype in {"transistor", "transistor_npn", "transistor_pnp"}:
        # Locate B, C, E pins cleanly by id or fallback order [C, B, E]
        by_id = {p["id"].upper(): p for p in pins}
        p_c = by_id.get("C", _pin_at(0, "C"))
        p_b = by_id.get("B", _pin_at(1, "B"))
        p_e = by_id.get("E", _pin_at(2, "E"))

        # Circle + vertical base bar + C/E angled legs
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="24" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(cx, cy)
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.6"/>'.format(
                cx - 8, cy - 13, cx - 8, cy + 13,
            )
        )
        # Base lead to left edge of circle
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 24, cy, cx - 8, cy,
            )
        )
        # Collector leg up-right
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 8, cy - 6, cx + 14, cy - 18,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx + 14, cy - 18, cx + 26, cy - 18,
            )
        )
        # Emitter leg down-right
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 8, cy + 6, cx + 14, cy + 18,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx + 14, cy + 18, cx + 26, cy + 18,
            )
        )
        # Emitter arrow (outward for NPN, inward for PNP)
        if ctype == "transistor_pnp":
            parts.append(
                '<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" fill="#0F172A"/>'.format(
                    cx - 4, cy + 8, cx + 5, cy + 9, cx + 2, cy + 15,
                )
            )
        else:
            parts.append(
                '<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" fill="#0F172A"/>'.format(
                    cx + 11, cy + 16, cx + 2, cy + 15, cx + 5, cy + 9,
                )
            )

        # Pin markers B, C, E
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" font-family="Menlo, monospace" font-size="8.5" fill="#64748B">B</text>'.format(
                cx - 34, cy - 5,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" font-family="Menlo, monospace" font-size="8.5" fill="#64748B">C</text>'.format(
                cx + 16, cy - 23,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" font-family="Menlo, monospace" font-size="8.5" fill="#64748B">E</text>'.format(
                cx + 16, cy + 31,
            )
        )

        # Designator & value
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11.5" font-weight="700" fill="#0F172A">{}</text>'.format(cx, cy - 32, _esc(desig))
        )
        if val:
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                'font-size="10" fill="{}">{}</text>'.format(cx, cy + 42, val_color, _esc(val[:20]))
            )

        _emit_pin(cx - 24, cy, "left", p_b)
        _emit_pin(cx + 26, cy - 18, "right", p_c)
        _emit_pin(cx + 26, cy + 18, "right", p_e)
        return endpoints

    # --- MOSFET ---
    if ctype == "mosfet":
        by_id = {p["id"].upper(): p for p in pins}
        p_d = by_id.get("D", _pin_at(0, "D"))
        p_g = by_id.get("G", _pin_at(1, "G"))
        p_s = by_id.get("S", _pin_at(2, "S"))
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="24" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(cx, cy)
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.2"/>'.format(
                cx - 10, cy - 12, cx - 10, cy + 12,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.2"/>'.format(
                cx - 4, cy - 13, cx - 4, cy + 13,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 24, cy, cx - 10, cy,
            )
        )
        parts.append(
            '<polyline points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" fill="none" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 4, cy - 10, cx + 14, cy - 10, cx + 26, cy - 18,
            )
        )
        parts.append(
            '<polyline points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" fill="none" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 4, cy + 10, cx + 14, cy + 10, cx + 26, cy + 18,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11.5" font-weight="700" fill="#0F172A">{}</text>'.format(cx, cy - 32, _esc(desig))
        )
        if val:
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                'font-size="10" fill="{}">{}</text>'.format(cx, cy + 42, val_color, _esc(val[:20]))
            )
        _emit_pin(cx - 24, cy, "left", p_g)
        _emit_pin(cx + 26, cy - 18, "right", p_d)
        _emit_pin(cx + 26, cy + 18, "right", p_s)
        return endpoints

    # --- Potentiometer / Trimmer ---
    if ctype == "potentiometer":
        p1 = _pin_at(0, "1")
        pw = _pin_at(1, "W")
        p3 = _pin_at(2, "3")
        pts = [
            (cx - 28, cy), (cx - 22, cy - 8), (cx - 14, cy + 8),
            (cx - 6, cy - 8), (cx + 2, cy + 8), (cx + 10, cy - 8),
            (cx + 18, cy + 8), (cx + 24, cy), (cx + 28, cy),
        ]
        poly = " ".join("{:.1f},{:.1f}".format(x, y) for x, y in pts)
        parts.append('<polyline points="{}" fill="none" stroke="#0F172A" stroke-width="2"/>'.format(poly))
        # Wiper arrow from below
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx, cy + 22, cx, cy + 8,
            )
        )
        parts.append(
            '<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" fill="#0F172A"/>'.format(
                cx, cy + 6, cx - 4.5, cy + 13, cx + 4.5, cy + 13,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11.5" font-weight="700" fill="#0F172A">{}</text>'.format(cx, cy - 18, _esc(desig))
        )
        if val:
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                'font-size="10" fill="{}">{}</text>'.format(cx, cy - 32, val_color, _esc(val[:18]))
            )
        _emit_pin(cx - 28, cy, "left", p1)
        _emit_pin(cx, cy + 22, "down", pw)
        _emit_pin(cx + 28, cy, "right", p3)
        return endpoints

    # --- Test Point (1-pin) ---
    if ctype == "test_point" or len(pins) == 1:
        p1 = _pin_at(0, "1")
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="7" fill="#FEF9C3" stroke="#0F172A" stroke-width="2"/>'.format(cx, cy)
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11" font-weight="700" fill="#0F172A">{}</text>'.format(cx, cy - 14, _esc(desig))
        )
        _emit_pin(cx + 7, cy, "right", p1)
        return endpoints

    # --- Standard 2-Terminal Components ---
    p1 = _pin_at(0, "1")
    p2 = _pin_at(1, "2")
    left_x, right_x = cx - 28, cx + 28

    if ctype == "resistor":
        pts = [
            (left_x, cy), (cx - 22, cy - 8), (cx - 14, cy + 8),
            (cx - 6, cy - 8), (cx + 2, cy + 8), (cx + 10, cy - 8),
            (cx + 18, cy + 8), (cx + 24, cy), (right_x, cy),
        ]
        parts.append(
            '<polyline points="{}" fill="none" stroke="#0F172A" stroke-width="2"/>'.format(
                " ".join("{:.1f},{:.1f}".format(x, y) for x, y in pts)
            )
        )
    elif ctype == "capacitor":
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, cx - 5, cy,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.4"/>'.format(
                cx - 5, cy - 14, cx - 5, cy + 14,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.4"/>'.format(
                cx + 5, cy - 14, cx + 5, cy + 14,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 5, cy, right_x, cy,
            )
        )
    elif ctype == "capacitor_electrolytic":
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, cx - 5, cy,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.4"/>'.format(
                cx - 5, cy - 14, cx - 5, cy + 14,
            )
        )
        parts.append(
            '<path d="M {:.1f} {:.1f} Q {:.1f} {:.1f} {:.1f} {:.1f}" fill="none" stroke="#0F172A" stroke-width="2.4"/>'.format(
                cx + 7, cy - 14, cx + 1, cy, cx + 7, cy + 14,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 4, cy, right_x, cy,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" font-family="Helvetica, Arial, sans-serif" '
            'font-size="11" font-weight="700" fill="#B91C1C">+</text>'.format(cx - 17, cy - 6)
        )
    elif ctype == "inductor":
        parts.append(
            '<path d="M {:.1f} {:.1f} A 7 7 0 0 1 {:.1f} {:.1f} A 7 7 0 0 1 {:.1f} {:.1f} '
            'A 7 7 0 0 1 {:.1f} {:.1f} A 7 7 0 0 1 {:.1f} {:.1f}" '
            'fill="none" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, left_x + 14, cy, left_x + 28, cy, left_x + 42, cy, right_x, cy,
            )
        )
    elif ctype in {"diode", "zener", "led"}:
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, cx - 10, cy,
            )
        )
        parts.append(
            '<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" '
            'fill="#FFFFFF" stroke="#0F172A" stroke-width="2"/>'.format(
                cx - 10, cy - 11, cx - 10, cy + 11, cx + 10, cy,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.4"/>'.format(
                cx + 10, cy - 11, cx + 10, cy + 11,
            )
        )
        if ctype == "zener":
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                    cx + 10, cy - 11, cx + 15, cy - 15,
                )
            )
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                    cx + 10, cy + 11, cx + 5, cy + 15,
                )
            )
        elif ctype == "led":
            for ox in (-3, 5):
                parts.append(
                    '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#DC2626" stroke-width="1.5"/>'.format(
                        cx + ox, cy - 13, cx + ox + 7, cy - 22,
                    )
                )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 10, cy, right_x, cy,
            )
        )
    elif ctype == "fuse":
        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="44" height="16" rx="3" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(
                cx - 22, cy - 8,
            )
        )
        parts.append(
            '<path d="M {:.1f} {:.1f} Q {:.1f} {:.1f} {:.1f} {:.1f} T {:.1f} {:.1f}" '
            'fill="none" stroke="#0F172A" stroke-width="1.8"/>'.format(
                left_x, cy, cx - 10, cy - 10, cx, cy, right_x, cy,
            )
        )
    elif ctype == "switch":
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, cx - 14, cy,
            )
        )
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="3" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(cx - 14, cy)
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx - 11, cy - 2, cx + 12, cy - 13,
            )
        )
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="3" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>'.format(cx + 14, cy)
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 17, cy, right_x, cy,
            )
        )
    elif ctype == "jumper":
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2.2"/>'.format(
                left_x, cy, right_x, cy,
            )
        )
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="3.5" fill="#0F172A"/>'.format(cx - 14, cy)
        )
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="3.5" fill="#0F172A"/>'.format(cx + 14, cy)
        )
    elif ctype == "crystal":
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy, cx - 10, cy,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx - 10, cy - 12, cx - 10, cy + 12,
            )
        )
        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="10" height="22" fill="#FFFFFF" stroke="#0F172A" stroke-width="2"/>'.format(
                cx - 5, cy - 11,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 10, cy - 12, cx + 10, cy + 12,
            )
        )
        parts.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#0F172A" stroke-width="2"/>'.format(
                cx + 10, cy, right_x, cy,
            )
        )
    else:
        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="56" height="24" rx="4" fill="#FFFFFF" stroke="#0F172A" stroke-width="2"/>'.format(
                left_x, cy - 12,
            )
        )

    # Labels above and below 2-terminal symbol
    label_y_top = cy - 22 if ctype != "led" else cy - 26
    parts.append(
        '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
        'font-size="11.5" font-weight="700" fill="#0F172A">{}</text>'.format(cx, label_y_top, _esc(desig))
    )
    if val:
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            'font-size="10" fill="{}">{}</text>'.format(cx, cy + 28, val_color, _esc(val[:22]))
        )

    _emit_pin(left_x, cy, "left", p1)
    _emit_pin(right_x, cy, "right", p2)
    return endpoints


def render_schematic_svg(
    circuit_data: dict,
    *,
    unresolved_entries: list[dict] | None = None,
    subtitle: str = "",
) -> str:
    """Render a reconstructed circuit into a standalone, valid SVG schematic string."""
    board_name = str(circuit_data.get("name") or "Reconstructed Schematic")
    components = _merge_display_components(circuit_data, unresolved_entries)

    # Build functional block groups
    raw_blocks = circuit_data.get("functionalBlocks", []) or []
    comp_by_id = {c["designator"]: c for c in components}
    assigned: set[str] = set()
    groups: list[dict] = []

    for blk in raw_blocks:
        members = []
        for cid in blk.get("componentIDs", []):
            bare = _bare_desig(cid)
            if bare in comp_by_id and bare not in assigned:
                members.append(comp_by_id[bare])
                assigned.add(bare)
        if not members:
            blk_id = str(blk.get("id", "")).strip()
            if blk_id:
                for c in components:
                    if c["designator"] not in assigned and c.get("functionalBlock") == blk_id:
                        members.append(c)
                        assigned.add(c["designator"])
        if members:
            members.sort(key=_natural_sort_key)
            groups.append({
                "name": str(blk.get("name") or blk.get("id") or "Circuit Block"),
                "description": str(blk.get("description") or ""),
                "color": str(blk.get("color") or "slate").lower(),
                "components": members,
            })

    leftover = [c for c in components if c["designator"] not in assigned]
    if leftover:
        leftover.sort(key=_natural_sort_key)
        groups.append({
            "name": "Main Circuit" if not groups else "Other Components",
            "description": "",
            "color": "slate",
            "components": leftover,
        })

    if not groups:
        groups.append({"name": "No Components Detected", "description": "", "color": "slate", "components": []})

    # Layout each block into an airy grid
    margin = 36
    header_h = 64
    footer_h = 68
    block_pad_x = 24
    block_pad_top = 40
    block_pad_bottom = 22
    block_gap = 24
    max_cols_per_block = 4

    block_layouts = []
    max_block_w = 920

    for grp in groups:
        comps = grp["components"]
        n = len(comps)
        cols = min(max_cols_per_block, max(1, math.ceil(math.sqrt(n * 1.4)))) if n else 1
        rows = math.ceil(n / cols) if n else 1

        col_widths = [0] * cols
        row_heights = [0] * rows
        sizes = [_cell_size(c) for c in comps]
        for idx, (cw, ch) in enumerate(sizes):
            r, c_i = divmod(idx, cols)
            col_widths[c_i] = max(col_widths[c_i], cw)
            row_heights[r] = max(row_heights[r], ch)

        inner_w = sum(col_widths) if col_widths else 320
        inner_h = sum(row_heights) if row_heights else 110
        bw = max(360, inner_w + block_pad_x * 2)
        bh = inner_h + block_pad_top + block_pad_bottom
        max_block_w = max(max_block_w, bw)

        block_layouts.append({
            "group": grp,
            "cols": cols,
            "rows": rows,
            "col_widths": col_widths,
            "row_heights": row_heights,
            "width": bw,
            "height": bh,
        })

    # Pack blocks into horizontal rows up to target width
    target_row_w = max(1240, max_block_w)
    packed_rows: list[list[dict]] = []
    cur_row: list[dict] = []
    cur_w = 0
    for bl in block_layouts:
        add_w = bl["width"] + (block_gap if cur_row else 0)
        if cur_row and cur_w + add_w > target_row_w:
            packed_rows.append(cur_row)
            cur_row = [bl]
            cur_w = bl["width"]
        else:
            cur_row.append(bl)
            cur_w += add_w
    if cur_row:
        packed_rows.append(cur_row)

    canvas_w = max(
        1040,
        max(
            (sum(b["width"] for b in row) + block_gap * max(0, len(row) - 1) + margin * 2 for row in packed_rows),
            default=1040,
        ),
    )

    # Assign absolute (x, y) positions for blocks and component cells
    y_cursor = margin + header_h
    placed_comps: list[dict] = []
    placed_blocks: list[dict] = []

    for row in packed_rows:
        row_h = max(b["height"] for b in row)
        x_cursor = margin
        for bl in row:
            bx, by = x_cursor, y_cursor
            placed_blocks.append({"x": bx, "y": by, "w": bl["width"], "h": row_h, "group": bl["group"]})
            grp = bl["group"]
            for idx, comp in enumerate(grp["components"]):
                r, c_i = divmod(idx, bl["cols"])
                cell_x = bx + block_pad_x + sum(bl["col_widths"][:c_i])
                cell_y = by + block_pad_top + sum(bl["row_heights"][:r])
                cw = bl["col_widths"][c_i]
                ch = bl["row_heights"][r]
                placed_comps.append({
                    "comp": comp,
                    "block_id": id(bl),
                    "row": r,
                    "col": c_i,
                    "cx": cell_x + cw / 2,
                    "cy": cell_y + ch / 2,
                    "cw": cw,
                    "ch": ch,
                })
            x_cursor += bl["width"] + block_gap
        y_cursor += row_h + block_gap

    canvas_h = y_cursor + footer_h + margin

    # Identify clean adjacent 2-pin local signal nets eligible for direct orthogonal wire drawing
    net_to_pins: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for pc in placed_comps:
        comp = pc["comp"]
        for pin in comp["pins"]:
            net = pin.get("netID", "")
            if _classify_net(net) == "signal" and not pin.get("uncertain"):
                net_to_pins[net].append((pc, pin))

    direct_pairs: list[tuple[str, dict, dict, dict, dict]] = []
    direct_pin_keys: set[tuple[str, str]] = set()
    for net, items in sorted(net_to_pins.items()):
        if len(items) != 2:
            continue
        (pc1, p1), (pc2, p2) = items
        if pc1["block_id"] != pc2["block_id"]:
            continue
        # Only directly wire horizontally adjacent right->left neighbors on the same row
        if pc1["row"] == pc2["row"] and abs(pc1["col"] - pc2["col"]) == 1:
            left_pc, left_p, right_pc, right_p = (
                (pc1, p1, pc2, p2) if pc1["col"] < pc2["col"] else (pc2, p2, pc1, p1)
            )
            # Only wire if the left component's pin is pin index 1+ (right side) and right's is pin 0 (left side)
            if (
                left_pc["comp"]["type"] in {"resistor", "capacitor", "capacitor_electrolytic", "inductor", "diode", "zener", "led", "fuse", "switch", "jumper", "crystal"}
                and right_pc["comp"]["type"] in {"resistor", "capacitor", "capacitor_electrolytic", "inductor", "diode", "zener", "led", "fuse", "switch", "jumper", "crystal"}
                and len(left_pc["comp"]["pins"]) >= 2
                and len(right_pc["comp"]["pins"]) >= 2
                and left_p["id"] == left_pc["comp"]["pins"][1]["id"]
                and right_p["id"] == right_pc["comp"]["pins"][0]["id"]
            ):
                direct_pairs.append((net, left_pc, left_p, right_pc, right_p))
                direct_pin_keys.add((left_pc["comp"]["designator"], left_p["id"]))
                direct_pin_keys.add((right_pc["comp"]["designator"], right_p["id"]))

    # --- Assemble SVG ---
    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'.format(
            w=int(math.ceil(canvas_w)), h=int(math.ceil(canvas_h)),
        ),
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<rect x="12" y="12" width="{}" height="{}" rx="6" fill="none" stroke="#CBD5E1" stroke-width="1.5"/>'.format(
            int(math.ceil(canvas_w)) - 24, int(math.ceil(canvas_h)) - 24,
        ),
    ]

    # Top header banner
    parts.append(
        '<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#0F172A"/>'.format(
            x=margin, y=margin - 12, w=int(canvas_w - margin * 2), h=56,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="18" '
        'font-weight="700" fill="#F8FAFC">{title}</text>'.format(
            x=margin + 16, y=margin + 12, title=_esc(board_name),
        )
    )
    resolved_nets = len(circuit_data.get("nets", []))
    sub_text = subtitle or "DRAFT SCHEMATIC RECONSTRUCTED FROM PCB PHOTOS — {} components, {} traced nets — VERIFY BEFORE USE".format(
        len(components), resolved_nets,
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="11" '
        'fill="#FCD34D">{sub}</text>'.format(
            x=margin + 16, y=margin + 32, sub=_esc(sub_text),
        )
    )

    # Functional block containers
    for pb in placed_blocks:
        grp = pb["group"]
        bg, border, title_fg = _BLOCK_PALETTES.get(grp["color"], _BLOCK_PALETTES["slate"])
        parts.append(
            '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" rx="8" '
            'fill="{}" stroke="{}" stroke-width="1.2" stroke-dasharray="6,4"/>'.format(
                pb["x"], pb["y"], pb["w"], pb["h"], bg, border,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" font-family="Helvetica, Arial, sans-serif" '
            'font-size="12" font-weight="700" fill="{}">{}</text>'.format(
                pb["x"] + 14, pb["y"] + 22, title_fg, _esc(grp["name"].upper()),
            )
        )

    # Draw components and record pin endpoints
    all_endpoints: dict[tuple[str, str], tuple[float, float, str]] = {}
    for pc in placed_comps:
        eps = _draw_component_symbol(
            parts, pc["comp"], pc["cx"], pc["cy"], pc["cw"], pc["ch"], direct_pin_keys,
        )
        desig = pc["comp"]["designator"]
        for pid, coord in eps.items():
            all_endpoints[(desig, pid)] = coord

    # Draw direct orthogonal wires for adjacent 2-pin signal nets
    for net, left_pc, left_p, right_pc, right_p in direct_pairs:
        ep1 = all_endpoints.get((left_pc["comp"]["designator"], left_p["id"]))
        ep2 = all_endpoints.get((right_pc["comp"]["designator"], right_p["id"]))
        if not ep1 or not ep2:
            continue
        x1, y1, _ = ep1
        x2, y2, _ = ep2
        mid_x = (x1 + x2) / 2
        parts.append(
            '<polyline points="{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}" '
            'fill="none" stroke="#0369A1" stroke-width="2"/>'.format(
                x1, y1, mid_x, y1, mid_x, y2, x2, y2,
            )
        )
        parts.append(
            '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" font-family="Menlo, monospace" '
            'font-size="9" font-weight="600" fill="#0369A1">{}</text>'.format(
                mid_x, min(y1, y2) - 6, _esc(net),
            )
        )

    # Bottom Legend & Title Block
    ly = y_cursor + 10
    parts.append(
        '<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>'.format(
            x=margin, y=ly, w=int(canvas_w - margin * 2), h=52,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700" fill="#0F172A">LEGEND:</text>'.format(
            x=margin + 14, y=ly + 20,
        )
    )
    parts.append(
        '<line x1="{x}" y1="{y}" x2="{x2}" y2="{y}" stroke="#1E293B" stroke-width="2"/>'.format(
            x=margin + 78, x2=margin + 106, y=ly + 16,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#334155">Traced copper connection</text>'.format(
            x=margin + 112, y=ly + 20,
        )
    )
    parts.append(
        '<line x1="{x}" y1="{y}" x2="{x2}" y2="{y}" stroke="#D97706" stroke-width="2" stroke-dasharray="4,3"/>'.format(
            x=margin + 262, x2=margin + 290, y=ly + 16,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#B45309">Uncertain (?) — verify with DMM continuity</text>'.format(
            x=margin + 296, y=ly + 20,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#B91C1C" font-weight="700">+Rail</text>'.format(
            x=margin + 540, y=ly + 20,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#1D4ED8" font-weight="700">-Rail</text>'.format(
            x=margin + 576, y=ly + 20,
        )
    )
    parts.append(
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">'
        'Matching colored net badges connect electrically across the sheet.</text>'.format(
            x=margin + 14, y=ly + 39,
        )
    )

    parts.append("</svg>")
    return "\n".join(parts)


def rasterize_schematic_svg(
    svg_text: str,
    *,
    dpi: int = 150,
    max_px: int = 2400,
) -> Image.Image:
    """Rasterize an SVG schematic string into an RGB PIL Image using PyMuPDF."""
    svg_bytes = svg_text.encode("utf-8")
    with pymupdf.open(stream=svg_bytes, filetype="svg") as doc:
        page = doc[0]
        scale = dpi / 72.0
        longest = max(page.rect.width, page.rect.height) * scale
        if longest > max_px and longest > 0:
            scale *= max_px / longest
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
