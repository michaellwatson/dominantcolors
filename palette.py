#!/usr/bin/env python3
"""
Palette Extraction CLI - Artist-friendly dominant color extraction.

Usage:
    python palette.py <input_image> [options]

Examples:
    python palette.py photo.jpg
    python palette.py art.png --k 15 --out ./my_palettes
    python palette.py logo.png --max-dim 400 --dedupe-deltae 5

Outputs (in ./palette_out by default):
    - palette_weighted.png  : Weighted horizontal bar with hex and %
    - swatches_grid.png    : Grid of swatches with HEX, RGB, %
    - value_strips.png     : Colors sorted by lightness (L*)
    - harmony_board.png    : Harmony suggestions for top N colors
    - palette.json         : Full report with metadata and harmonies
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import sys
from math import atan2, exp, pi, sin, sqrt
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans

# --- Constants ---
DEFAULT_K = 10
DEFAULT_TOP = 5
DEFAULT_OUT = "./palette_out"
DEFAULT_MAX_DIM = 600
DEFAULT_DEDUPE_DELTAE = 3.0
SWATCH_SIZE = 80
GRID_COLS = 5
BAR_WIDTH = 1200
BAR_HEIGHT = 100
STRIP_HEIGHT = 60
HARMONY_SWATCH_SIZE = 50


# --- Color conversion ---

def delta_e_2000(l1: float, a1: float, b1: float, l2: float, a2: float, b2: float) -> float:
    """CIEDE2000 color difference (Sharma formulation). L in [0,100], a,b unbounded."""
    k_l = k_c = k_h = 1.0

    n = (sqrt(a1 * a1 + b1 * b1) + sqrt(a2 * a2 + b2 * b2)) * 0.5
    n = n * n * n * n * n * n * n
    n = 1.0 + 0.5 * (1.0 - sqrt(n / (n + 6103515625.0)))

    c_1 = sqrt(a1 * a1 * n * n + b1 * b1)
    c_2 = sqrt(a2 * a2 * n * n + b2 * b2)

    h_1 = atan2(b1, a1 * n)
    h_2 = atan2(b2, a2 * n)
    h_1 += 2.0 * pi * (h_1 < 0.0)
    h_2 += 2.0 * pi * (h_2 < 0.0)
    n = abs(h_2 - h_1)

    if pi - 1e-14 < n and n < pi + 1e-14:
        n = pi

    h_m = (h_1 + h_2) * 0.5
    h_d = (h_2 - h_1) * 0.5
    if pi < n:
        h_d += pi
    h_m += pi  # Sharma formulation

    p = 36.0 * h_m - 55.0 * pi
    n = (c_1 + c_2) * 0.5
    n = n * n * n * n * n * n * n
    r_t = -2.0 * sqrt(n / (n + 6103515625.0)) * sin(
        pi / 3.0 * exp(p * p / (-25.0 * pi * pi))
    )

    n = (l1 + l2) * 0.5
    n = (n - 50.0) * (n - 50.0)
    dl = (l2 - l1) / (k_l * (1.0 + 0.015 * n / sqrt(20.0 + n)))

    t = (
        1.0
        + 0.24 * sin(2.0 * h_m + pi * 0.5)
        + 0.32 * sin(3.0 * h_m + 8.0 * pi / 15.0)
        - 0.17 * sin(h_m + pi / 3.0)
        - 0.20 * sin(4.0 * h_m + 3.0 * pi / 20.0)
    )
    n = c_1 + c_2
    dh = 2.0 * sqrt(c_1 * c_2) * sin(h_d) / (k_h * (1.0 + 0.0075 * n * t))
    dc = (c_2 - c_1) / (k_c * (1.0 + 0.0225 * n))

    return sqrt(dl * dl + dh * dh + dc * dc + dc * dh * r_t)


def _lab_cv_to_standard(lab_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV LAB (L:0-255, a,b:0-255) to standard LAB (L:0-100, a,b:-128..127)."""
    out = lab_cv.astype(np.float64)
    out[..., 0] = out[..., 0] * 100.0 / 255.0
    out[..., 1] = out[..., 1] - 128.0
    out[..., 2] = out[..., 2] - 128.0
    return out


def _lab_standard_to_cv(lab: np.ndarray) -> np.ndarray:
    """Convert standard LAB to OpenCV LAB for cv2.cvtColor."""
    out = lab.astype(np.float64).copy()
    out[..., 0] = out[..., 0] * 255.0 / 100.0
    out[..., 1] = out[..., 1] + 128.0
    out[..., 2] = out[..., 2] + 128.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert LAB (standard: L 0-100, a,b -128..127) to sRGB uint8."""
    lab_cv = _lab_standard_to_cv(lab)
    if lab_cv.ndim == 2:
        lab_cv = lab_cv.reshape(1, -1, 3)
    bgr = cv2.cvtColor(lab_cv, cv2.COLOR_LAB2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] == 1:
        rgb = rgb.reshape(-1, 3)
    return rgb


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Convert RGB (0-255) to hex string."""
    return f"#{r:02X}{g:02X}{b:02X}"


# --- Harmony generation ---

def rgb_to_hsv_tuple(r: int, g: int, b: int) -> tuple[float, float, float]:
    """RGB 0-255 -> (H_deg 0-360, S 0-1, V 0-1)."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return (h * 360.0, s, v)


def hsv_to_rgb_tuple(h_deg: float, s: float, v: float) -> tuple[int, int, int]:
    """(H 0-360, S 0-1, V 0-1) -> RGB 0-255."""
    h = (h_deg % 360.0) / 360.0
    s = max(0.0, min(1.0, s))
    v = max(0.0, min(1.0, v))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def compute_harmonies(rgb: tuple[int, int, int]) -> dict[str, list[str]]:
    """Compute harmony hex lists for a base color. Returns dict of harmony_type -> [hex, ...]."""
    h, s, v = rgb_to_hsv_tuple(rgb[0], rgb[1], rgb[2])
    s = max(0.1, min(1.0, s))
    v = max(0.1, min(1.0, v))

    def hue_offset(offset: float) -> float:
        return (h + offset) % 360.0

    def make_hex(off: float, sat: float | None = None, val: float | None = None) -> str:
        r, g, b = hsv_to_rgb_tuple(hue_offset(off), sat or s, val or v)
        return rgb_to_hex(r, g, b)

    harmonies: dict[str, list[str]] = {
        "complementary": [make_hex(180)],
        "analogous": [make_hex(-30), make_hex(30)],
        "split_complementary": [make_hex(150), make_hex(-150)],
        "triadic": [make_hex(120), make_hex(240)],
        "tetradic": [make_hex(60), make_hex(180), make_hex(240)],
    }

    # Accent: complement with higher S and V for muted/dark bases
    s_acc = min(1.0, s * 1.2)
    v_acc = min(1.0, v * 1.2)
    harmonies["accent"] = [make_hex(180, sat=s_acc, val=v_acc)]

    return harmonies


# --- Extraction ---

def load_and_prepare(
    path: str, max_dim: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Load image, mask transparent pixels, downscale.
    Returns (pixels_rgb, pixels_lab, orig_w, orig_h).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Unable to read image: {path}")

    h, w = img.shape[:2]
    orig_w, orig_h = w, h

    # Downscale
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    # Handle alpha
    if img.shape[2] == 4:
        alpha = img[:, :, 3]
        mask = alpha > 0
        pixels_bgr = img[:, :, :3][mask]
    else:
        mask = np.ones((h, w), dtype=bool)
        pixels_bgr = img[:, :, :3].reshape(-1, 3)

    if len(pixels_bgr) == 0:
        raise ValueError("No non-transparent pixels in image")

    # BGR -> LAB
    pixels_bgr_2d = pixels_bgr.reshape(-1, 3).astype(np.uint8)
    lab_cv = cv2.cvtColor(pixels_bgr_2d.reshape(1, -1, 3), cv2.COLOR_BGR2LAB)
    pixels_lab = _lab_cv_to_standard(lab_cv.reshape(-1, 3))

    pixels_rgb = cv2.cvtColor(
        pixels_bgr_2d.reshape(1, -1, 3), cv2.COLOR_BGR2RGB
    ).reshape(-1, 3)

    return pixels_rgb, pixels_lab, orig_w, orig_h


def extract_dominant_colors(
    pixels_rgb: np.ndarray,
    pixels_lab: np.ndarray,
    k: int,
    seed: int | None,
    dedupe_deltae: float,
) -> list[dict[str, Any]]:
    """KMeans in LAB, dedupe by DeltaE2000, return list of color dicts."""
    n = len(pixels_lab)
    if n < k:
        k = max(1, n)

    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(pixels_lab)

    centers_lab = kmeans.cluster_centers_
    counts = np.bincount(labels, minlength=k)
    weights = counts / float(n)

    # Build initial list: (lab, rgb, weight)
    colors_raw: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i in range(k):
        lab = centers_lab[i]
        rgb = lab_to_rgb(lab.reshape(1, 3))[0]
        colors_raw.append((lab, rgb, float(weights[i])))

    # Sort by weight desc
    colors_raw.sort(key=lambda x: (x[2],), reverse=True)

    # Dedupe: keep if no kept color has DeltaE < threshold
    kept: list[dict[str, Any]] = []
    for lab, rgb, weight in colors_raw:
        l1, a1, b1 = float(lab[0]), float(lab[1]), float(lab[2])
        is_dup = False
        for kept_item in kept:
            l2, a2, b2 = kept_item["lab"][0], kept_item["lab"][1], kept_item["lab"][2]
            if delta_e_2000(l1, a1, b1, l2, a2, b2) < dedupe_deltae:
                is_dup = True
                break
        if not is_dup:
            r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
            kept.append({
                "hex": rgb_to_hex(r, g, b),
                "rgb": [r, g, b],
                "lab": [round(l1, 2), round(a1, 2), round(b1, 2)],
                "weight": round(weight, 4),
            })

    # Re-sort by weight desc and assign rank
    kept.sort(key=lambda x: (x["weight"],), reverse=True)
    for rank, c in enumerate(kept, 1):
        c["rank"] = rank

    return kept


# --- Output ---

def luminance(r: int, g: int, b: int) -> float:
    """Relative luminance 0-1 (black/white text choice)."""
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _get_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a readable font; fallback to default."""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        pass
    for name in ("Arial", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_palette_weighted(colors: list[dict[str, Any]], out_path: str) -> None:
    """Horizontal bar: segment width proportional to weight; hex and % below each."""
    bar_w = BAR_WIDTH
    bar_h = BAR_HEIGHT
    total_w = sum(c["weight"] for c in colors)
    if total_w <= 0:
        total_w = 1.0

    img = Image.new("RGB", (bar_w, bar_h + 60), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(12)

    x = 0
    for c in colors:
        w = int(bar_w * c["weight"] / total_w)
        if w < 2:
            w = 2
        r, g, b = c["rgb"]
        draw.rectangle([x, 0, x + w, bar_h], fill=(r, g, b))
        x += w

    # Labels below (on white background)
    x = 0
    for c in colors:
        w = int(bar_w * c["weight"] / total_w)
        if w < 2:
            w = 2
        cx = x + w // 2
        label = f"{c['hex']} {c['weight']*100:.1f}%"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, bar_h + 4), label, fill=(0, 0, 0), font=font)
        x += w

    img.save(out_path)


def draw_swatches_grid(colors: list[dict[str, Any]], out_path: str) -> None:
    """Grid of swatches: 5 cols, HEX, RGB, %."""
    cols = GRID_COLS
    rows = (len(colors) + cols - 1) // cols
    cell_w = SWATCH_SIZE + 20
    cell_h = SWATCH_SIZE + 70

    img_w = cols * cell_w
    img_h = rows * cell_h
    img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(11)

    for idx, c in enumerate(colors):
        col = idx % cols
        row = idx // cols
        x0 = col * cell_w + 10
        y0 = row * cell_h + 10

        r, g, b = c["rgb"]
        draw.rectangle([x0, y0, x0 + SWATCH_SIZE, y0 + SWATCH_SIZE], fill=(r, g, b))
        draw.text((x0, y0 + SWATCH_SIZE + 4), c["hex"], fill=(0, 0, 0), font=font)
        draw.text((x0, y0 + SWATCH_SIZE + 18), f"RGB({r},{g},{b})", fill=(0, 0, 0), font=font)
        draw.text((x0, y0 + SWATCH_SIZE + 32), f"{c['weight']*100:.1f}%", fill=(0, 0, 0), font=font)

    img.save(out_path)


def draw_value_strips(colors: list[dict[str, Any]], out_path: str) -> None:
    """Equal-width strips sorted by L* (lightness), light to dark."""
    sorted_colors = sorted(colors, key=lambda c: c["lab"][0], reverse=True)
    strip_h = STRIP_HEIGHT
    total_w = 800
    img_h = len(sorted_colors) * strip_h
    img = Image.new("RGB", (total_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(12)

    for i, c in enumerate(sorted_colors):
        y0 = i * strip_h
        r, g, b = c["rgb"]
        draw.rectangle([0, y0, total_w, y0 + strip_h], fill=(r, g, b))
        txt_color = (0, 0, 0) if luminance(r, g, b) > 0.5 else (255, 255, 255)
        label = f"{c['hex']}  L*={c['lab'][0]:.1f}"
        draw.text((10, y0 + strip_h // 2 - 8), label, fill=txt_color, font=font)

    img.save(out_path)


def draw_harmony_board(
    colors: list[dict[str, Any]], top_n: int, harmonies_data: dict[str, dict[str, list[str]]], out_path: str
) -> None:
    """Base swatch + harmony swatches for top N colors."""
    top = colors[:top_n]
    sw = HARMONY_SWATCH_SIZE
    row_h = sw + 50
    harmony_config = [
        ("complementary", "Complementary"),
        ("analogous", "Analogous"),
        ("split_complementary", "Split Complementary"),
        ("triadic", "Triadic"),
        ("tetradic", "Tetradic"),
        ("accent", "Accent"),
    ]
    # Layout: base + up to 10 harmony swatches per row
    row_w = 1000
    img_h = len(top) * row_h
    img = Image.new("RGB", (row_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)

    for row_idx, c in enumerate(top):
        base_hex = c["hex"]
        row_harmonies = harmonies_data.get(base_hex, compute_harmonies(tuple(c["rgb"])))
        y0 = row_idx * row_h
        x = 10

        # Base swatch
        draw.rectangle([x, y0, x + sw, y0 + sw], fill=tuple(c["rgb"]))
        draw.text((x, y0 + sw + 2), "Base", fill=(0, 0, 0), font=font)
        draw.text((x, y0 + sw + 14), base_hex, fill=(0, 0, 0), font=font)
        x += sw + 70

        for hkey, hlabel in harmony_config:
            hexes = row_harmonies.get(hkey, [])
            for h in hexes:
                rgb = _hex_to_rgb(h)
                draw.rectangle([x, y0, x + sw, y0 + sw], fill=rgb)
                draw.text((x, y0 + sw + 2), hlabel[:10], fill=(0, 0, 0), font=font)
                draw.text((x, y0 + sw + 14), h, fill=(0, 0, 0), font=font)
                x += sw + 12
            x += 20

    img.save(out_path)


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Parse #RRGGBB to (r,g,b)."""
    hex_str = hex_str.lstrip("#")
    return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))


def write_json(
    out_path: str,
    input_meta: dict[str, Any],
    colors: list[dict[str, Any]],
    harmonies_per_color: dict[str, dict[str, list[str]]],
) -> None:
    """Write palette.json with input metadata, colors, and harmonies."""
    data = {
        "input": input_meta,
        "colors": colors,
        "harmonies": harmonies_per_color,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --- Main ---

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract dominant colors and generate palette images."
    )
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Number of clusters (default {DEFAULT_K})")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help=f"Top N for harmonies (default {DEFAULT_TOP})")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"Output directory (default {DEFAULT_OUT})")
    parser.add_argument("--seed", type=int, default=None, help="KMeans random seed")
    parser.add_argument("--max-dim", type=int, default=DEFAULT_MAX_DIM, help=f"Max dimension for downscale (default {DEFAULT_MAX_DIM})")
    parser.add_argument("--dedupe-deltae", type=float, default=DEFAULT_DEDUPE_DELTAE, help=f"DeltaE merge threshold (default {DEFAULT_DEDUPE_DELTAE})")
    args = parser.parse_args()

    try:
        pixels_rgb, pixels_lab, orig_w, orig_h = load_and_prepare(args.input, args.max_dim)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    colors = extract_dominant_colors(
        pixels_rgb, pixels_lab, args.k, args.seed, args.dedupe_deltae
    )

    os.makedirs(args.out, exist_ok=True)

    # Harmonies for top N
    harmonies_per_color: dict[str, dict[str, list[str]]] = {}
    for c in colors[: args.top]:
        harmonies_per_color[c["hex"]] = compute_harmonies(tuple(c["rgb"]))

    input_meta = {
        "filename": os.path.basename(args.input),
        "width": orig_w,
        "height": orig_h,
        "k_requested": args.k,
        "k_final": len(colors),
    }

    json_path = os.path.join(args.out, "palette.json")
    write_json(json_path, input_meta, colors, harmonies_per_color)

    draw_palette_weighted(colors, os.path.join(args.out, "palette_weighted.png"))
    draw_swatches_grid(colors, os.path.join(args.out, "swatches_grid.png"))
    draw_value_strips(colors, os.path.join(args.out, "value_strips.png"))
    draw_harmony_board(
        colors, args.top, harmonies_per_color, os.path.join(args.out, "harmony_board.png")
    )

    print(f"Input: {args.input}")
    print(f"Clusters: {args.k} requested, {len(colors)} after deduplication")
    print(f"Output: {args.out}")
    print("  - palette.json")
    print("  - palette_weighted.png")
    print("  - swatches_grid.png")
    print("  - value_strips.png")
    print("  - harmony_board.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
