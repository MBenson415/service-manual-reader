---
description: Build and verify a Mouser Electronics parts order (live pricing, stock, BOM CSV, and optional Mouser Cart) using the Mouser API tools.
argument-hint: "[job name / parts list / BOM CSV path]"
---

Run the Benchmark Audio Repair Mouser parts ordering workflow for: $ARGUMENTS

1. **Gather exact part specs**: If the request references a service manual, board ID, or component designators, check `get_parts_list`, `search_manual`, or `locate_component` first to verify original values, voltage/wattage ratings, and packages. If a BOM CSV path is given, pass it as `bom_csv_path` to `mouser_order`.
2. **Source & verify active Mouser parts**: Use `mouser_search` to confirm live Mouser Part Numbers, active lifecycle, stock availability, package/lead style, and repair-friendly MOQ (avoid full-reel MOQ parts when ordering small repair quantities). For obsolete vintage parts, suggest proven modern replacements (e.g., onsemi KSA/KSC transistors, Nichicon UPW/UKL/UHE or Panasonic FC/FM electrolytics, WIMA/Kemet film caps, Vishay NFR25 fusible resistors).
3. **Generate verified quote & BOM CSV**: Call `mouser_order(items=..., action="quote", job_name=..., save_csv=True)` (or `save_csv=False` if the user only wants an inline quote) to get live stock, Min/Mult quantity checks, unit/extended pricing, subtotal, bulk price-break tips, and a Mouser BOM Tool CSV.
4. **Optional Mouser Cart**: Only call `mouser_order(..., action="cart")` if the user explicitly asks to load the parts into a Mouser Cart (never auto-submit a paid checkout order).
5. **Summarize clearly**: Present the verified order table, total, stock/MOQ/lifecycle alerts, any price breaks where buying a slightly higher qty is cheaper, and the saved BOM CSV path (or `CartKey`).
