"""Mouser Electronics REST API v1 client, part ranker, pricing calculator, and BOM CSV helpers.

Uses Mouser's official Search API v1 (``/api/v1/search/partnumber``, ``/api/v1/search/keyword``)
and Cart API v1 (``/api/v1/cart/items/insert``, ``/api/v1/cart``). Never submits paid orders
automatically — builds verified quotes, Mouser BOM Tool CSVs, and pre-checkout carts only.

API key lookup order:
  - Search API: ``MOUSER_SEARCH_API_KEY`` -> ``MOUSER_API_KEY``
  - Cart API:   ``MOUSER_ORDER_API_KEY`` -> ``MOUSER_CART_API_KEY`` -> ``MOUSER_API_KEY``
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
from pathlib import Path
from typing import Any

try:
    import httpx2 as httpx
except ImportError:
    import httpx  # type: ignore

MOUSER_API_BASE = "https://api.mouser.com/api/v1"
_MAX_PART_BATCH = 10  # Mouser Search API accepts up to 10 pipe-delimited part numbers per call
_REQUEST_TIMEOUT = 25.0

_MOUSER_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "service-manual-reader-mcp/0.2",
}

_BOM_CSV_COLUMNS = [
    "Mouser Part Number",
    "Manufacturer Part Number",
    "Manufacturer",
    "Customer Part Number",
    "Description",
    "Quantity",
]

# Heuristic to distinguish a part number query from a free-text keyword search
_PART_NUMBER_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./+-]{2,39}$")


def sanitize_mouser_error(message: str) -> str:
    """Redact any Mouser apiKey query parameter from error messages."""
    return re.sub(r"(apiKey=)[^&\s'\"<>]+", r"\1REDACTED", str(message), flags=re.IGNORECASE)


def get_mouser_search_key() -> str:
    """Return the configured Mouser Search API key (MOUSER_SEARCH_API_KEY or MOUSER_API_KEY)."""
    return (
        os.environ.get("MOUSER_SEARCH_API_KEY", "").strip()
        or os.environ.get("MOUSER_API_KEY", "").strip()
    )


def get_mouser_order_key() -> str:
    """Return the configured Mouser Cart/Order API key."""
    return (
        os.environ.get("MOUSER_ORDER_API_KEY", "").strip()
        or os.environ.get("MOUSER_CART_API_KEY", "").strip()
        or os.environ.get("MOUSER_API_KEY", "").strip()
    )


def missing_key_help(kind: str = "search") -> str:
    """Return clear setup instructions when a Mouser API key is not configured."""
    if kind == "cart":
        env_var = "MOUSER_ORDER_API_KEY"
        extra = (
            "Note: Mouser issues separate keys for Search API vs Order/Cart API.\n"
            "If you only have a Search API key, run mouser_order with action='quote' "
            "to get verified Mouser part numbers, live pricing/stock, and an import-ready BOM CSV."
        )
    else:
        env_var = "MOUSER_API_KEY (or MOUSER_SEARCH_API_KEY)"
        extra = (
            "If you have both a Mouser Search key and Order/Cart key, set "
            "MOUSER_SEARCH_API_KEY and MOUSER_ORDER_API_KEY separately."
        )
    return (
        "Error: Mouser API key not configured. Set {env_var}.\n\n"
        "Where to store it:\n"
        "1. **Claude Desktop** (recommended): add it to `env` under `mcpServers.service-manual-reader` in:\n"
        "   `~/Library/Application Support/Claude/claude_desktop_config.json`\n"
        "   then restart Claude Desktop.\n"
        "2. **Terminal / Claude Code**: add `export MOUSER_API_KEY=\"<your-key>\"` to `~/.zshrc` "
        "and run `source ~/.zshrc`.\n\n"
        "{extra}"
    ).format(env_var=env_var, extra=extra)


def looks_like_part_number(query: str) -> bool:
    """Return True if query looks like one or more Mouser/manufacturer part numbers."""
    q = (query or "").strip()
    if not q:
        return False
    # Pipe-separated list of part numbers
    parts = [tok.strip() for tok in re.split(r"[|,]+", q) if tok.strip()]
    if not parts or len(parts) > 10:
        return False
    for tok in parts:
        if " " in tok:
            return False
        if not _PART_NUMBER_TOKEN_RE.match(tok):
            return False
        # Must contain at least one digit (avoids plain words like "resistor" or "nichicon")
        if not any(ch.isdigit() for ch in tok):
            return False
    return True


def parse_int(value: Any, default: int = 0) -> int:
    """Parse numeric stock / MOQ / multiple fields from Mouser strings or ints."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value or "").strip()
    if not text:
        return default
    m = re.search(r"(\d[\d,]*)", text)
    if not m:
        return default
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return default


def parse_price(price_text: Any) -> float | None:
    """Parse a Mouser formatted price string like '$0.58' or '$1,234.50' into a float."""
    if isinstance(price_text, (int, float)) and not isinstance(price_text, bool):
        return float(price_text)
    text = str(price_text or "").strip()
    if not text:
        return None
    cleaned = re.sub(r"[^0-9.,]", "", text)
    if not cleaned:
        return None
    # Handle European decimal comma if no dot is present (e.g. "0,58")
    if "," in cleaned and "." not in cleaned and len(cleaned.split(",")[-1]) <= 3:
        cleaned = cleaned.replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def unit_price_for_qty(
    price_breaks: list[dict] | None, qty: int,
) -> tuple[float | None, str, str]:
    """Compute (unit_price, currency, price_break_tip) for the requested quantity.

    Also flags when the next price break yields a lower total line cost or big unit discount.
    """
    if not price_breaks:
        return None, "USD", ""

    parsed: list[tuple[int, float, str]] = []
    for pb in price_breaks:
        if not isinstance(pb, dict):
            continue
        pb_qty = parse_int(pb.get("Quantity") or pb.get("Min"), default=0)
        pb_price = parse_price(pb.get("Price"))
        pb_curr = str(pb.get("Currency") or "USD").strip() or "USD"
        if pb_qty > 0 and pb_price is not None:
            parsed.append((pb_qty, pb_price, pb_curr))

    if not parsed:
        return None, "USD", ""

    parsed.sort(key=lambda item: item[0])
    chosen_qty, chosen_price, currency = parsed[0]
    next_break = None
    for pb_qty, pb_price, pb_curr in parsed:
        if pb_qty <= max(1, qty):
            chosen_qty, chosen_price, currency = pb_qty, pb_price, pb_curr
        else:
            next_break = (pb_qty, pb_price, pb_curr)
            break

    tip = ""
    if next_break is not None and qty > 0:
        n_qty, n_price, _ = next_break
        cur_total = chosen_price * qty
        next_total = n_price * n_qty
        if next_total <= cur_total * 1.05:
            tip = "qty {} @ ${:.4g} = ${:.2f} (vs ${:.2f} for {})".format(
                n_qty, n_price, next_total, cur_total, qty,
            )
        elif n_qty <= max(qty * 2, 10) and n_price <= chosen_price * 0.85:
            tip = "drops to ${:.4g} ea @ qty {}".format(n_price, n_qty)

    return chosen_price, currency, tip


def adjust_qty_for_moq(qty: int, min_qty: int, mult_qty: int) -> tuple[int, list[str]]:
    """Return (orderable_qty, warnings) respecting Mouser's Min and Mult constraints."""
    notes: list[str] = []
    desired = max(1, int(qty))
    min_q = max(1, min_qty)
    mult_q = max(1, mult_qty)

    order_qty = max(desired, min_q)
    if order_qty % mult_q != 0:
        order_qty = int(math.ceil(order_qty / mult_q) * mult_q)

    if min_q > desired:
        notes.append("MOQ is {} (requested {})".format(min_q, desired))
    if mult_q > 1 and order_qty != desired:
        notes.append("ordered in multiples of {} -> adjusted qty to {}".format(mult_q, order_qty))
    return order_qty, notes


def normalize_part(raw: dict, qty: int = 1) -> dict:
    """Normalize a raw Mouser Search API part dict into structured fields + warnings."""
    mouser_pn = str(raw.get("MouserPartNumber") or "").strip()
    mpn = str(raw.get("ManufacturerPartNumber") or "").strip()
    mfr = str(raw.get("Manufacturer") or "").strip()
    desc = str(raw.get("Description") or "").strip()
    category = str(raw.get("Category") or "").strip()
    lifecycle = str(raw.get("LifecycleStatus") or "").strip()
    rohs = str(raw.get("ROHSStatus") or "").strip()
    availability = str(raw.get("Availability") or "").strip()
    stock = parse_int(raw.get("AvailabilityInStock"), default=-1)
    if stock < 0:
        # Fallback to Availability string if AvailabilityInStock was absent/empty
        if "in stock" in availability.lower():
            stock = parse_int(availability, default=0)
        else:
            stock = 0

    min_qty = parse_int(raw.get("Min"), default=1) or 1
    mult_qty = parse_int(raw.get("Mult"), default=1) or 1
    order_qty, qty_notes = adjust_qty_for_moq(qty, min_qty, mult_qty)
    unit_price, currency, price_tip = unit_price_for_qty(raw.get("PriceBreaks"), order_qty)
    extended_price = round(unit_price * order_qty, 4) if unit_price is not None else None

    warnings: list[str] = list(qty_notes)
    low_lc = lifecycle.lower()
    if any(tok in low_lc for tok in ("obsolete", "end of life", "eol", "discontinued")):
        warnings.append("Lifecycle: {}".format(lifecycle))
    elif "not recommended" in low_lc or "nrnd" in low_lc:
        warnings.append("Lifecycle: {}".format(lifecycle))

    if raw.get("IsDiscontinued") in (True, "true", "True"):
        warnings.append("Discontinued")
    if stock <= 0:
        warnings.append("Out of stock ({})".format(availability or "0"))
    elif stock < order_qty:
        warnings.append("Low stock ({} available, need {})".format(stock, order_qty))
    if min_qty >= 100 and qty < 100:
        warnings.append("High MOQ ({} — likely full reel/factory pack)".format(min_qty))

    return {
        "mouser_part_number": mouser_pn,
        "manufacturer_part_number": mpn,
        "manufacturer": mfr,
        "description": desc,
        "category": category,
        "lifecycle": lifecycle or "Active",
        "rohs": rohs,
        "availability": availability or ("{} In Stock".format(stock) if stock > 0 else "Out of Stock"),
        "stock": stock,
        "min_qty": min_qty,
        "mult_qty": mult_qty,
        "requested_qty": max(1, int(qty)),
        "order_qty": order_qty,
        "unit_price": unit_price,
        "extended_price": extended_price,
        "currency": currency,
        "price_tip": price_tip,
        "product_url": str(raw.get("ProductDetailUrl") or "").strip(),
        "datasheet_url": str(raw.get("DataSheetUrl") or "").strip(),
        "reeling": bool(raw.get("Reeling")),
        "warnings": warnings,
        "price_breaks": raw.get("PriceBreaks") or [],
    }


def pick_best_part(
    parts: list[dict],
    query: str = "",
    qty: int = 1,
    manufacturer: str = "",
) -> dict | None:
    """Rank normalized Mouser parts for single-unit/repair orders and return the best match."""
    if not parts:
        return None
    q_up = (query or "").strip().upper()
    mfr_low = (manufacturer or "").strip().lower()

    def _score(part: dict) -> tuple:
        mpn_up = part["mouser_part_number"].upper()
        mfg_up = part["manufacturer_part_number"].upper()
        exact_match = 2 if q_up and q_up in (mpn_up, mfg_up) else (
            1 if q_up and (mpn_up.endswith(q_up) or mfg_up.startswith(q_up)) else 0
        )
        mfr_match = 1 if (mfr_low and mfr_low in part["manufacturer"].lower()) else 0
        in_stock_enough = 2 if part["stock"] >= max(1, qty) else (1 if part["stock"] > 0 else 0)
        lc = part["lifecycle"].lower()
        not_obsolete = 0 if any(t in lc for t in ("obsolete", "end of life", "eol", "discontinued")) else (
            1 if ("not recommended" in lc or "nrnd" in lc) else 2
        )
        # Strongly prefer cut-tape/bulk parts whose Min MOQ fits the requested repair quantity
        moq_ok = 2 if part["min_qty"] <= max(1, qty) else (1 if part["min_qty"] <= max(10, qty * 2) else 0)
        has_pn = 1 if part["mouser_part_number"] and part["mouser_part_number"].upper() != "N/A" else 0
        # Prefer lower unit price (negated so higher tuple wins)
        neg_price = -(part["unit_price"] if part["unit_price"] is not None else 999999.0)
        return (has_pn, exact_match, mfr_match, in_stock_enough, moq_ok, not_obsolete, neg_price, part["stock"])

    return max(parts, key=_score)


def _extract_api_errors(data: dict) -> list[str]:
    errors = []
    for err in data.get("Errors") or []:
        if isinstance(err, dict):
            code = err.get("Code") or err.get("PropertyName") or ""
            msg = err.get("Message") or str(err)
            errors.append("{}: {}".format(code, msg) if code else msg)
        elif str(err).strip():
            errors.append(str(err).strip())
    return errors


def _post_json(
    endpoint: str,
    params: dict[str, str],
    payload: dict,
    *,
    client: Any = None,
) -> dict:
    url = "{}/{}".format(MOUSER_API_BASE.rstrip("/"), endpoint.lstrip("/"))
    try:
        if client is not None:
            resp = client.post(url, params=params, json=payload, headers=_MOUSER_HEADERS)
        else:
            with httpx.Client(timeout=_REQUEST_TIMEOUT, follow_redirects=True) as owned:
                resp = owned.post(url, params=params, json=payload, headers=_MOUSER_HEADERS)
    except Exception as exc:
        raise RuntimeError("Mouser API request failed: {}".format(sanitize_mouser_error(str(exc)))) from exc

    if resp.status_code == 401 or resp.status_code == 403:
        raise PermissionError(
            "Mouser API rejected the API key (HTTP {}). Verify that the correct Mouser key "
            "(Search API key for search/quote, Order/Cart API key for cart) is set.".format(resp.status_code)
        )
    if resp.status_code == 429:
        raise RuntimeError("Mouser API rate limit exceeded (HTTP 429). Wait a moment and retry.")
    if resp.status_code >= 400:
        body = sanitize_mouser_error(resp.text[:400])
        raise RuntimeError("Mouser API HTTP {}: {}".format(resp.status_code, body))

    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError("Mouser API returned non-JSON response: {}".format(resp.text[:200])) from exc
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected Mouser API response format.")
    return data


def _get_json(
    endpoint: str,
    params: dict[str, str],
    *,
    client: Any = None,
) -> dict:
    url = "{}/{}".format(MOUSER_API_BASE.rstrip("/"), endpoint.lstrip("/"))
    try:
        if client is not None:
            resp = client.get(url, params=params, headers=_MOUSER_HEADERS)
        else:
            with httpx.Client(timeout=_REQUEST_TIMEOUT, follow_redirects=True) as owned:
                resp = owned.get(url, params=params, headers=_MOUSER_HEADERS)
    except Exception as exc:
        raise RuntimeError("Mouser API request failed: {}".format(sanitize_mouser_error(str(exc)))) from exc

    if resp.status_code == 401 or resp.status_code == 403:
        raise PermissionError(
            "Mouser API rejected the API key (HTTP {}). Cart operations require a Mouser Order/Cart API key.".format(
                resp.status_code,
            )
        )
    if resp.status_code == 429:
        raise RuntimeError("Mouser API rate limit exceeded (HTTP 429). Wait a moment and retry.")
    if resp.status_code >= 400:
        body = sanitize_mouser_error(resp.text[:400])
        raise RuntimeError("Mouser API HTTP {}: {}".format(resp.status_code, body))

    data = resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected Mouser API response format.")
    return data


def search_by_part_number(
    part_numbers: list[str],
    *,
    exact: bool = False,
    api_key: str | None = None,
    client: Any = None,
) -> dict:
    """Query Mouser Search API v1 by up to N part numbers (automatically batched in groups of 10)."""
    key = (api_key or get_mouser_search_key()).strip()
    if not key:
        raise ValueError(missing_key_help("search"))

    cleaned = [p.strip() for p in part_numbers if p and p.strip()]
    if not cleaned:
        return {"parts": [], "errors": [], "total": 0}

    all_parts: list[dict] = []
    all_errors: list[str] = []
    total_results = 0

    for idx in range(0, len(cleaned), _MAX_PART_BATCH):
        batch = cleaned[idx : idx + _MAX_PART_BATCH]
        payload = {
            "SearchByPartRequest": {
                "mouserPartNumber": "|".join(batch),
                "partSearchOptions": "Exact" if exact else "None",
            }
        }
        data = _post_json("search/partnumber", {"apiKey": key}, payload, client=client)
        all_errors.extend(_extract_api_errors(data))
        sr = data.get("SearchResults") or {}
        parts = sr.get("Parts") or []
        all_parts.extend(parts)
        total_results += parse_int(sr.get("NumberOfResults"), default=len(parts))

    return {"parts": all_parts, "errors": all_errors, "total": total_results}


def search_by_keyword(
    keyword: str,
    *,
    records: int = 10,
    in_stock_only: bool = True,
    rohs_only: bool = False,
    starting_record: int = 0,
    api_key: str | None = None,
    client: Any = None,
) -> dict:
    """Query Mouser Search API v1 by free-text keyword."""
    key = (api_key or get_mouser_search_key()).strip()
    if not key:
        raise ValueError(missing_key_help("search"))

    kw = (keyword or "").strip()
    if not kw:
        return {"parts": [], "errors": ["Keyword cannot be empty."], "total": 0}

    if rohs_only and in_stock_only:
        search_opts = "RohsAndInStock"
    elif in_stock_only:
        search_opts = "InStock"
    elif rohs_only:
        search_opts = "Rohs"
    else:
        search_opts = "None"

    payload = {
        "SearchByKeywordRequest": {
            "keyword": kw,
            "records": max(1, min(50, int(records))),
            "startingRecord": max(0, int(starting_record)),
            "searchOptions": search_opts,
            "searchWithYourSignUpLanguage": "false",
        }
    }
    data = _post_json("search/keyword", {"apiKey": key}, payload, client=client)
    errors = _extract_api_errors(data)
    sr = data.get("SearchResults") or {}
    parts = sr.get("Parts") or []
    total = parse_int(sr.get("NumberOfResults"), default=len(parts))
    return {"parts": parts, "errors": errors, "total": total}


def insert_cart_items(
    items: list[dict],
    *,
    cart_key: str = "",
    api_key: str | None = None,
    client: Any = None,
) -> dict:
    """Insert verified MouserPartNumber + Quantity items into a Mouser Cart (creates cart if cart_key empty)."""
    key = (api_key or get_mouser_order_key()).strip()
    if not key:
        raise ValueError(missing_key_help("cart"))

    cart_items = []
    for item in items:
        mpn = str(item.get("MouserPartNumber") or item.get("mouser_part_number") or "").strip()
        qty = max(1, parse_int(item.get("Quantity") or item.get("quantity") or item.get("order_qty"), default=1))
        if not mpn:
            continue
        entry: dict[str, Any] = {
            "MouserPartNumber": mpn,
            "Quantity": qty,
        }
        cpn = str(item.get("CustomerPartNumber") or item.get("customer_part_number") or "").strip()
        if cpn:
            entry["CustomerPartNumber"] = cpn[:50]
        cart_items.append(entry)

    if not cart_items:
        raise ValueError("No valid MouserPartNumber items to insert into cart.")

    payload: dict[str, Any] = {
        "CartKey": (cart_key or "").strip(),
        "CartItems": cart_items,
    }
    data = _post_json("cart/items/insert", {"apiKey": key}, payload, client=client)
    return {
        "cart_key": str(data.get("CartKey") or cart_key or "").strip(),
        "items": data.get("CartItems") or [],
        "merchandise_total": data.get("MerchandiseTotal"),
        "currency": str(data.get("CurrencyCode") or "USD").strip(),
        "errors": _extract_api_errors(data),
        "raw": data,
    }


def get_cart(
    cart_key: str,
    *,
    api_key: str | None = None,
    client: Any = None,
) -> dict:
    """Retrieve an existing Mouser shopping cart by CartKey."""
    key = (api_key or get_mouser_order_key()).strip()
    if not key:
        raise ValueError(missing_key_help("cart"))
    ck = (cart_key or "").strip()
    if not ck:
        raise ValueError("cart_key is required for action='get_cart'.")

    data = _get_json("cart", {"apiKey": key, "cartKey": ck}, client=client)
    return {
        "cart_key": str(data.get("CartKey") or ck).strip(),
        "items": data.get("CartItems") or [],
        "merchandise_total": data.get("MerchandiseTotal"),
        "currency": str(data.get("CurrencyCode") or "USD").strip(),
        "errors": _extract_api_errors(data),
        "raw": data,
    }


def build_mouser_bom_csv(resolved_lines: list[dict]) -> str:
    """Render verified line items as a Mouser BOM Tool-compatible CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(_BOM_CSV_COLUMNS)
    for line in resolved_lines:
        part = line.get("part")
        if not part or not part.get("mouser_part_number"):
            continue
        writer.writerow([
            part["mouser_part_number"],
            part.get("manufacturer_part_number", ""),
            part.get("manufacturer", ""),
            line.get("customer_part_number", ""),
            part.get("description", ""),
            part.get("order_qty", line.get("requested_qty", 1)),
        ])
    return buf.getvalue()


def parse_bom_csv(csv_path: str | Path) -> list[dict]:
    """Parse an existing Mouser BOM CSV file into mouser_order item dicts."""
    path = Path(csv_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError("BOM CSV not found: {}".format(csv_path))

    text = path.read_text(encoding="utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("BOM CSV has no header row: {}".format(path.name))

    def _pick(row: dict, *candidates: str) -> str:
        lower_map = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k is not None}
        for cand in candidates:
            if cand in lower_map and lower_map[cand]:
                return lower_map[cand]
        return ""

    items: list[dict] = []
    for row in reader:
        mouser_pn = _pick(row, "mouser part number", "mouser_part_number", "mouser pn", "mouser#")
        mpn = _pick(row, "manufacturer part number", "manufacturer_part_number", "mpn", "part number", "part_number")
        mfr = _pick(row, "manufacturer", "mfg", "brand")
        cpn = _pick(row, "customer part number", "customer_part_number", "designator", "reference", "ref")
        desc = _pick(row, "description", "keyword", "notes", "value")
        qty_raw = _pick(row, "quantity", "qty", "order qty")
        qty = max(1, parse_int(qty_raw, default=1))

        part_num = mouser_pn or mpn
        if not part_num and not desc:
            continue
        item: dict[str, Any] = {"quantity": qty}
        if part_num:
            item["part_number"] = part_num
        if desc and not part_num:
            item["keyword"] = desc
        if cpn:
            item["customer_part_number"] = cpn
        if mfr:
            item["manufacturer"] = mfr
        items.append(item)
    return items
