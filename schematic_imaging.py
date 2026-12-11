"""Scan classification, cleanup, geometry, and encoding helpers for service manuals."""

import base64
import math
import os
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps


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
