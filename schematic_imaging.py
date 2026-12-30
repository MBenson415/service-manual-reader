"""Scan classification, cleanup, geometry, and encoding helpers for service manuals."""

import base64
import math
import os
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


def preprocessing_enabled() -> bool:
    return os.environ.get("SCHEMATIC_PREPROCESS", "1").lower() not in {"0", "false", "no"}


def classify_scan(image: Image.Image) -> str:
    """Classify a page image as 'bitonal', 'clean_digital', or 'grayscale_scan'."""
    if image.mode == "1":
        return "bitonal"
    preview = image.convert("L")
    preview.thumbnail((1200, 1200), Image.Resampling.BILINEAR)
    pixels = np.asarray(preview, dtype=np.uint8)
    if pixels.size == 0:
        return "clean_digital"

    # Bitonal / 1-bit scans have nearly all pixels clustered at extreme black or white.
    extreme_frac = float(np.mean((pixels <= 24) | (pixels >= 231)))
    mid_frac = float(np.mean((pixels > 40) & (pixels < 215)))
    if extreme_frac >= 0.94 and mid_frac <= 0.03:
        # Distinguish speckled 1-bit scan from crisp vector render by checking
        # background uniformity and isolated pixel noise.
        dark_mask = (pixels < 128).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            tiny_count = int(np.sum(areas <= 2))
            if tiny_count >= 25 and tiny_count / max(len(areas), 1) >= 0.15:
                return "bitonal"
        # Pure high-contrast white background with sharp dark strokes is clean digital
        bg = pixels[pixels >= 220]
        if bg.size > pixels.size * 0.75 and float(np.std(bg)) < 3.5:
            return "clean_digital"
        return "bitonal"

    # Check if the background is flat pure white (born-digital PDF with antialiased text)
    bright = pixels[pixels >= 235]
    if bright.size >= pixels.size * 0.78 and float(np.std(bright)) < 2.5:
        # Also verify there is no dark scanner edge / uneven illumination
        p50 = float(np.percentile(pixels, 50))
        p95 = float(np.percentile(pixels, 95))
        if p50 >= 250.0 and (p95 - p50) <= 5.0:
            return "clean_digital"

    return "grayscale_scan"


def normalize_illumination(pixels: np.ndarray, suppress_bleedthrough: bool = True) -> np.ndarray:
    """Remove uneven paper illumination, binder spine shadows, and faint bleed-through."""
    if pixels.size == 0:
        return pixels
    h, w = pixels.shape[:2]
    if min(h, w) < 32:
        return pixels

    # Estimate slowly varying background illumination on a downscaled copy for speed.
    scale = min(1.0, 512.0 / max(h, w))
    small_w = max(16, int(round(w * scale)))
    small_h = max(16, int(round(h * scale)))
    small = cv2.resize(pixels, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Large morphological closing bridges text and schematic strokes to estimate paper shade.
    ksize = max(15, int(round(min(small_w, small_h) * 0.06)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(3.0, ksize * 0.25))
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Divide out the paper shade so shadows and yellowed margins become uniform white.
    norm = np.clip((pixels.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255)

    if suppress_bleedthrough:
        # Gently lift faint reverse-side bleed-through (>234) toward pure white while
        # preserving fine schematic lines and low-contrast labels below ~215.
        paper_level = float(np.percentile(norm, 92))
        white_point = max(226.0, min(246.0, paper_level - 4.0))
        dark_point = float(np.percentile(norm, 0.5))
        black_point = min(dark_point, 45.0)
        if white_point > black_point + 40.0:
            norm = np.clip((norm - black_point) * (255.0 / (white_point - black_point)), 0, 255)

    return norm.astype(np.uint8)


def despeckle_bitonal(pixels: np.ndarray, max_area: int = 3, max_dim: int = 2) -> np.ndarray:
    """Remove isolated salt-and-pepper noise specks from 1-bit/bitonal scans.

    Strictly removes tiny isolated specks (<= max_area px and <= max_dim x max_dim)
    so schematic solder junction dots, decimal points, and dashed lines stay intact.
    """
    if pixels.size == 0:
        return pixels
    dark_mask = (pixels < 128).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    if num_labels <= 1:
        return pixels

    areas = stats[:, cv2.CC_STAT_AREA]
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    speckle = (areas <= max_area) & (widths <= max_dim) & (heights <= max_dim)
    speckle[0] = False  # never touch background label 0

    if not np.any(speckle):
        return pixels
    cleaned = pixels.copy()
    cleaned[speckle[labels]] = 255
    return cleaned


def estimate_skew(image: Image.Image) -> float:
    """Estimate small scan skew in degrees using both horizontal and vertical lines.

    Returns the angle to pass directly to PIL ``image.rotate(angle, ...)`` to
    straighten the scan (positive = CCW, negative = CW).
    """
    preview = image.convert("L")
    preview.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    pixels = np.asarray(ImageOps.autocontrast(preview))
    if float(np.std(pixels)) < 2.0:
        return 0.0
    edges = cv2.Canny(pixels, 50, 150)
    min_len = max(40, min(preview.width, preview.height) // 8)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 720, threshold=40,
        minLineLength=min_len, maxLineGap=10,
    )
    if lines is None:
        return 0.0

    angles = []
    weights = []
    for line in lines.reshape(-1, 4):
        left, top, right, bottom = map(int, line)
        dx = right - left
        dy = bottom - top
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        # Near-horizontal lines
        if abs(angle) <= 5.0:
            angles.append(angle)
            weights.append(length)
        # Near-vertical lines (90° ± 5° or -90° ± 5°) map to the same skew sign
        elif abs(angle - 90.0) <= 5.0:
            angles.append(angle - 90.0)
            weights.append(length)
        elif abs(angle + 90.0) <= 5.0:
            angles.append(angle + 90.0)
            weights.append(length)

    if len(angles) < 5:
        return 0.0
    arr = np.asarray(angles, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    order = np.argsort(arr)
    cdf = np.cumsum(w_arr[order]) / np.sum(w_arr)
    median = float(arr[order[int(np.searchsorted(cdf, 0.5))]])
    if float(np.median(np.abs(arr - median))) > 0.5:
        return 0.0
    return median if abs(median) >= 0.15 else 0.0


def detect_content_bbox(
    image: Image.Image, pad_fraction: float = 0.015,
) -> tuple[int, int, int, int]:
    """Detect the main content bounding box, trimming blank margins and scanner edges.

    Returns ``(left, top, right, bottom)`` in original image pixel coordinates.
    """
    w, h = image.size
    if w < 100 or h < 100:
        return (0, 0, w, h)

    preview = image.convert("L")
    scale = min(1.0, 1000.0 / max(w, h))
    pw = max(1, int(round(w * scale)))
    ph = max(1, int(round(h * scale)))
    if scale < 1.0:
        preview = preview.resize((pw, ph), Image.Resampling.BILINEAR)

    pixels = normalize_illumination(np.asarray(preview, dtype=np.uint8), suppress_bleedthrough=False)
    ink = pixels < 200

    # Ignore dark scanner bars touching the outermost 1.5% border strip.
    margin_x = max(2, int(pw * 0.015))
    margin_y = max(2, int(ph * 0.015))
    inner = ink.copy()
    inner[:, :margin_x] = False
    inner[:, pw - margin_x:] = False
    inner[:margin_y, :] = False
    inner[ph - margin_y:, :] = False

    # Require at least a tiny density per row/col to ignore stray speckles/punch shadows.
    row_counts = np.sum(inner, axis=1)
    col_counts = np.sum(inner, axis=0)
    min_row_px = max(3, int(pw * 0.004))
    min_col_px = max(3, int(ph * 0.004))

    ys = np.where(row_counts >= min_row_px)[0]
    xs = np.where(col_counts >= min_col_px)[0]
    if ys.size < 2 or xs.size < 2:
        return (0, 0, w, h)

    left = int(xs[0] / scale)
    right = int((xs[-1] + 1) / scale)
    top = int(ys[0] / scale)
    bottom = int((ys[-1] + 1) / scale)

    pad_x = int(round(w * pad_fraction))
    pad_y = int(round(h * pad_fraction))
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(w, right + pad_x)
    bottom = min(h, bottom + pad_y)

    # Don't crop if the content box is tiny/degenerate or already fills almost the whole page.
    box_area = (right - left) * (bottom - top)
    if box_area < w * h * 0.10 or box_area > w * h * 0.92:
        return (0, 0, w, h)
    return (left, top, right, bottom)


def rotate_image_cw(image: Image.Image, degrees: int) -> Image.Image:
    """Rotate an image clockwise by an exact multiple of 90 degrees."""
    deg = degrees % 360
    if deg == 0:
        return image.copy()
    if deg == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if deg == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return image.transpose(Image.Transpose.ROTATE_90)
    raise ValueError("Rotation degrees must be a multiple of 90, got {}".format(degrees))


def map_bbox_from_rotated(bbox: list[float], degrees_cw: int) -> list[float]:
    """Map normalized [x0, y0, x1, y1] from a CW-rotated image back to original coords."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    deg = degrees_cw % 360
    if deg == 0:
        coords = [x0, y0, x1, y1]
    elif deg == 90:
        coords = [y0, 1.0 - x1, y1, 1.0 - x0]
    elif deg == 180:
        coords = [1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0]
    elif deg == 270:
        coords = [1.0 - y1, x0, 1.0 - y0, x1]
    else:
        raise ValueError("Rotation degrees must be a multiple of 90, got {}".format(degrees_cw))
    return [max(0.0, min(1.0, c)) for c in coords]


def map_bbox_to_rotated(bbox: list[float], degrees_cw: int) -> list[float]:
    """Map normalized [x0, y0, x1, y1] from original image coords into a CW-rotated image."""
    return map_bbox_from_rotated(bbox, (360 - (degrees_cw % 360)) % 360)


def preprocess_image(image: Image.Image) -> Image.Image:
    """Adaptive scan cleanup that preserves fine schematic lines and never mutates input."""
    original_mode = image.mode
    gray = image.convert("L")
    if not preprocessing_enabled():
        return gray

    pixels = np.asarray(gray, dtype=np.uint8)
    if pixels.size == 0 or float(np.std(pixels)) < 1.5:
        return gray

    scan_kind = "bitonal" if original_mode == "1" else classify_scan(gray)

    angle = estimate_skew(gray)
    if angle:
        fill = int(np.percentile(pixels, 95)) if scan_kind == "grayscale_scan" else 255
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
        pixels = np.asarray(gray, dtype=np.uint8)

    if scan_kind == "clean_digital":
        return gray

    if scan_kind == "bitonal":
        cleaned = despeckle_bitonal(pixels)
        return Image.fromarray(cleaned)

    # Grayscale flatbed/photographic scan: remove uneven paper shade & spine shadows,
    # gently suppress bleed-through, then apply restrained local contrast + sharpening.
    normalized = normalize_illumination(pixels, suppress_bleedthrough=True)
    enhanced = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(normalized)
    return Image.fromarray(enhanced).filter(ImageFilter.UnsharpMask(radius=1, percent=70, threshold=3))


def encode_image_for_vision(
    image: Image.Image,
    max_px: int = 2000,
    max_bytes: int = 3_500_000,
    prefer_png: bool = True,
    jpeg_quality: int = 88,
) -> tuple[str, str, int, int]:
    """Resize and encode an image for Claude vision, preferring lossless PNG for line-art.

    Returns ``(base64_data, media_type, width, height)``.
    """
    img = image.copy()
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")

    if max(img.size) > max_px:
        ratio = max_px / max(img.size)
        img = img.resize(
            (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
            Image.Resampling.LANCZOS,
        )

    if prefer_png:
        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True)
        if buf.tell() <= max_bytes:
            return (
                base64.standard_b64encode(buf.getvalue()).decode("ascii"),
                "image/png",
                img.width,
                img.height,
            )

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return (
        base64.standard_b64encode(buf.getvalue()).decode("ascii"),
        "image/jpeg",
        img.width,
        img.height,
    )


# ---------------------------------------------------------------------------
# PCB Board Photo Helpers (RGB-preserving, EXIF-aware, copper-trace alignment)
# ---------------------------------------------------------------------------

BOARD_PHOTO_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp",
})

_FLIP_AXIS_ALIASES = {
    "auto": "auto",
    "horizontal": "horizontal",
    "h": "horizontal",
    "lr": "horizontal",
    "left-right": "horizontal",
    "left_right": "horizontal",
    "vertical": "vertical",
    "v": "vertical",
    "tb": "vertical",
    "top-bottom": "vertical",
    "top_bottom": "vertical",
    "none": "none",
    "no": "none",
    "off": "none",
    "0": "none",
}


def normalize_flip_axis(flip_axis: str) -> str:
    """Normalize a bottom-photo flip axis spec to 'auto', 'horizontal', 'vertical', or 'none'."""
    key = (flip_axis or "auto").strip().lower()
    if key not in _FLIP_AXIS_ALIASES:
        raise ValueError(
            "Invalid flip_axis '{}'. Expected one of: auto, horizontal, vertical, none.".format(flip_axis)
        )
    return _FLIP_AXIS_ALIASES[key]


def load_board_photo(path: str | Path) -> Image.Image:
    """Load a board photograph in RGB with EXIF orientation applied.

    Supports PNG, JPEG, WebP, TIFF, and macOS HEIC/HEIF (via ``sips`` fallback).
    """
    photo_path = Path(path).expanduser()
    if not photo_path.exists():
        raise FileNotFoundError("Board photo not found: {}".format(photo_path))

    try:
        with Image.open(photo_path) as source:
            img = ImageOps.exif_transpose(source)
            return img.convert("RGB")
    except Exception as open_exc:
        if photo_path.suffix.lower() not in {".heic", ".heif"}:
            raise
        with tempfile.TemporaryDirectory() as tmpdir:
            converted = Path(tmpdir) / "photo.jpg"
            proc = subprocess.run(
                ["sips", "-s", "format", "jpeg", str(photo_path), "--out", str(converted)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not converted.exists():
                raise ValueError(
                    "Could not decode HEIC photo {}: {}".format(photo_path.name, proc.stderr or open_exc)
                ) from open_exc
            with Image.open(converted) as source:
                img = ImageOps.exif_transpose(source)
                return img.convert("RGB")


def enhance_pcb_copper(
    image: Image.Image,
    *,
    mirror_horizontal: bool = False,
    flip_vertical: bool = False,
) -> Image.Image:
    """Prepare a PCB solder/copper-side photo for top-to-bottom pad alignment and trace tracing.

    Applies optional mirroring (to match the component side's coordinate frame) and Lab-space
    CLAHE local contrast enhancement so traces under soldermask stand out while preserving color.
    """
    img = image.convert("RGB")
    if mirror_horizontal:
        img = ImageOps.mirror(img)
    if flip_vertical:
        img = ImageOps.flip(img)

    arr = np.asarray(img, dtype=np.uint8)
    if arr.size == 0 or min(arr.shape[:2]) < 16:
        return img

    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb).filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=2))


def encode_board_photo_for_vision(
    image: Image.Image,
    max_px: int = 1800,
    max_bytes: int = 2_000_000,
    jpeg_quality: int = 86,
) -> tuple[str, str, int, int]:
    """Resize and JPEG-encode a full-color PCB photo for Claude vision.

    Preserves RGB color for resistor color bands, polarity markings, and copper traces.
    Returns ``(base64_data, media_type, width, height)``.
    """
    img = image.convert("RGB")
    if max(img.size) > max_px:
        ratio = max_px / max(img.size)
        img = img.resize(
            (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
            Image.Resampling.LANCZOS,
        )

    for quality in (jpeg_quality, 76, 65, 52):
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        if buf.tell() <= max_bytes or quality == 52:
            return (
                base64.standard_b64encode(buf.getvalue()).decode("ascii"),
                "image/jpeg",
                img.width,
                img.height,
            )
    raise RuntimeError("Failed to encode board photo")


def align_bottom_photo(
    image: Image.Image,
    *,
    flip_axis: str = "horizontal",
    rotation_cw: int = 0,
    enhance_copper: bool = True,
) -> Image.Image:
    """Align a raw solder-side photo into the component-side coordinate frame.

    Applies clockwise ``rotation_cw`` (multiple of 90 degrees) first, then mirrors
    along ``flip_axis`` ('horizontal', 'vertical', or 'none'), and optionally runs
    Lab-CLAHE copper-trace contrast enhancement. Never mutates the input image.
    """
    axis = normalize_flip_axis(flip_axis)
    if axis == "auto":
        axis = "horizontal"
    deg = int(rotation_cw) % 360
    if deg not in (0, 90, 180, 270):
        raise ValueError("rotation_cw must be a multiple of 90, got {}".format(rotation_cw))

    working = image.convert("RGB")
    if deg:
        working = rotate_image_cw(working, deg)

    mirror_h = axis == "horizontal"
    flip_v = axis == "vertical"
    if enhance_copper:
        return enhance_pcb_copper(working, mirror_horizontal=mirror_h, flip_vertical=flip_v)

    if mirror_h:
        working = ImageOps.mirror(working)
    if flip_v:
        working = ImageOps.flip(working)
    return working


def _load_grid_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=max(10, size))
        except Exception:
            continue
    return ImageFont.load_default()


def add_coordinate_grid(
    image: Image.Image,
    *,
    cols: int = 4,
    rows: int = 4,
    header: str = "",
) -> Image.Image:
    """Add an outer A-Z / 1-N ruler margin and faint translucent alignment lines over a board photo.

    Ruler labels sit outside the image area so zero board pixels are occluded.
    """
    if cols < 1 or rows < 1:
        raise ValueError("Grid cols and rows must be >= 1")
    src = image.convert("RGBA")
    w, h = src.size

    ruler = max(22, min(48, int(round(min(w, h) * 0.035))))
    header_h = max(24, int(round(ruler * 1.15))) if header else 0
    total_w = ruler + w
    total_h = header_h + ruler + h

    canvas = Image.new("RGBA", (total_w, total_h), (24, 30, 41, 255))
    # Draw subtle semi-transparent grid lines over a copy of the board photo
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    line_w = max(1, min(3, int(round(min(w, h) / 600))))
    for c in range(1, cols):
        x = int(round(c * w / cols))
        odraw.line([(x, 0), (x, h)], fill=(0, 235, 255, 105), width=line_w)
    for r in range(1, rows):
        y = int(round(r * h / rows))
        odraw.line([(0, y), (w, y)], fill=(0, 235, 255, 105), width=line_w)

    gridded = Image.alpha_composite(src, overlay)
    canvas.paste(gridded, (ruler, header_h + ruler))

    draw = ImageDraw.Draw(canvas)
    font = _load_grid_font(max(12, int(round(ruler * 0.56))))

    if header:
        hfont = _load_grid_font(max(12, int(round(header_h * 0.52))))
        draw.rectangle([(0, 0), (total_w, header_h)], fill=(15, 23, 42, 255))
        draw.text((ruler + 8, max(2, (header_h - int(ruler * 0.6)) // 2)), header, fill=(241, 245, 249, 255), font=hfont)

    # Top column labels A, B, C...
    for c in range(cols):
        x0 = ruler + int(round(c * w / cols))
        x1 = ruler + int(round((c + 1) * w / cols))
        label = chr(ord("A") + (c % 26))
        draw.line([(x0, header_h), (x0, header_h + ruler)], fill=(71, 85, 105, 255), width=1)
        cx = (x0 + x1) // 2
        cy = header_h + ruler // 2
        draw.text((cx, cy), label, fill=(56, 189, 248, 255), font=font, anchor="mm")

    # Left row labels 1, 2, 3...
    for r in range(rows):
        y0 = header_h + ruler + int(round(r * h / rows))
        y1 = header_h + ruler + int(round((r + 1) * h / rows))
        label = str(r + 1)
        draw.line([(0, y0), (ruler, y0)], fill=(71, 85, 105, 255), width=1)
        cx = ruler // 2
        cy = (y0 + y1) // 2
        draw.text((cx, cy), label, fill=(56, 189, 248, 255), font=font, anchor="mm")

    return canvas.convert("RGB")


def crop_aligned_quadrants(
    top_image: Image.Image,
    bottom_image: Image.Image | None,
    *,
    grid: tuple[int, int] = (2, 2),
    overlap: float = 0.14,
    grid_cols: int = 4,
    grid_rows: int = 4,
) -> list[dict]:
    """Crop matching normalized regions from both top and aligned-bottom board photos.

    Even if ``top_image`` and ``bottom_image`` have different resolutions, each returned
    dict uses the exact same normalized ``bbox`` [x0, y0, x1, y1] on both images so the
    pair represents the same physical PCB region.
    """
    rows, cols = grid
    if rows < 1 or cols < 1:
        raise ValueError("Grid rows and cols must be >= 1")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("Overlap must be in [0, 1)")

    quad_names = {
        (0, 0): "top-left",
        (0, 1): "top-right",
        (1, 0): "bottom-left",
        (1, 1): "bottom-right",
    }

    pad_x = (1.0 / cols) * (overlap / 2.0)
    pad_y = (1.0 / rows) * (overlap / 2.0)
    tw, th = top_image.size
    bw, bh = bottom_image.size if bottom_image is not None else (0, 0)

    crops: list[dict] = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0.0, c / cols - pad_x)
            y0 = max(0.0, r / rows - pad_y)
            x1 = min(1.0, (c + 1) / cols + pad_x)
            y1 = min(1.0, (r + 1) / rows + pad_y)

            t_box = (
                max(0, min(tw - 1, int(round(x0 * tw)))),
                max(0, min(th - 1, int(round(y0 * th)))),
                max(1, min(tw, int(round(x1 * tw)))),
                max(1, min(th, int(round(y1 * th)))),
            )
            top_crop = top_image.crop(t_box).convert("RGB")

            bottom_crop = None
            if bottom_image is not None:
                b_box = (
                    max(0, min(bw - 1, int(round(x0 * bw)))),
                    max(0, min(bh - 1, int(round(y0 * bh)))),
                    max(1, min(bw, int(round(x1 * bw)))),
                    max(1, min(bh, int(round(y1 * bh)))),
                )
                bottom_crop = bottom_image.crop(b_box).convert("RGB")

            cells = []
            for gr in range(grid_rows):
                gy0, gy1 = gr / grid_rows, (gr + 1) / grid_rows
                if gy1 <= y0 or gy0 >= y1:
                    continue
                for gc in range(grid_cols):
                    gx0, gx1 = gc / grid_cols, (gc + 1) / grid_cols
                    if gx1 <= x0 or gx0 >= x1:
                        continue
                    cells.append("{}{}".format(chr(ord("A") + (gc % 26)), gr + 1))

            label = quad_names.get((r, c), "r{}c{}".format(r + 1, c + 1)) if grid == (2, 2) else "r{}c{}".format(r + 1, c + 1)
            crops.append({
                "label": label,
                "bbox": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
                "cells": cells,
                "top": top_crop,
                "bottom": bottom_crop,
            })

    return crops


def create_alignment_comparison(
    top_image: Image.Image,
    aligned_bottom_image: Image.Image,
    *,
    flip_note: str = "",
    max_height: int = 1100,
) -> Image.Image:
    """Create a side-by-side gridded comparison image of top and aligned-bottom PCB views."""
    top_rgb = top_image.convert("RGB")
    bot_rgb = aligned_bottom_image.convert("RGB")

    target_h = min(max_height, max(top_rgb.height, bot_rgb.height))
    if top_rgb.height != target_h:
        top_rgb = top_rgb.resize(
            (max(1, int(round(top_rgb.width * target_h / top_rgb.height))), target_h),
            Image.Resampling.LANCZOS,
        )
    if bot_rgb.height != target_h:
        bot_rgb = bot_rgb.resize(
            (max(1, int(round(bot_rgb.width * target_h / bot_rgb.height))), target_h),
            Image.Resampling.LANCZOS,
        )

    left = add_coordinate_grid(top_rgb, header="TOP (COMPONENT SIDE)")
    bot_header = "BOTTOM (ALIGNED SOLDER SIDE{})".format(" — " + flip_note if flip_note else "")
    right = add_coordinate_grid(bot_rgb, header=bot_header)

    gap = 12
    out_h = max(left.height, right.height)
    out = Image.new("RGB", (left.width + gap + right.width, out_h), (15, 23, 42))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def create_quadrant_comparison(
    top_crop: Image.Image,
    bottom_crop: Image.Image | None,
    *,
    label: str = "",
    max_height: int = 1000,
) -> Image.Image:
    """Create a high-res side-by-side sub-gridded comparison for a matched PCB quadrant pair."""
    top_rgb = top_crop.convert("RGB")
    if bottom_crop is None:
        return add_coordinate_grid(top_rgb, cols=3, rows=3, header="TOP QUADRANT ({})".format(label or "crop"))

    bot_rgb = bottom_crop.convert("RGB")
    target_h = min(max_height, max(top_rgb.height, bot_rgb.height))
    if top_rgb.height != target_h:
        top_rgb = top_rgb.resize(
            (max(1, int(round(top_rgb.width * target_h / top_rgb.height))), target_h),
            Image.Resampling.LANCZOS,
        )
    if bot_rgb.height != target_h:
        bot_rgb = bot_rgb.resize(
            (max(1, int(round(bot_rgb.width * target_h / bot_rgb.height))), target_h),
            Image.Resampling.LANCZOS,
        )

    left = add_coordinate_grid(top_rgb, cols=3, rows=3, header="TOP ({})".format(label or "quad"))
    right = add_coordinate_grid(bot_rgb, cols=3, rows=3, header="ALIGNED BOTTOM COPPER ({})".format(label or "quad"))
    gap = 10
    out = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), (15, 23, 42))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out
