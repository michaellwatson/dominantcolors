#!/usr/bin/env python3
"""
Palette Extraction CLI - Artist-friendly dominant color extraction.

Usage:
    python palette.py <input_image> [options]

Examples:
    python palette.py photo.jpg
    python palette.py art.png --k 15 --out ./my_palettes
    python palette.py logo.png --max-dim 400 --dedupe-deltae 5
    python palette.py art.png --extras

Outputs (in ./palette_out by default):
    - palette_weighted.png  : Weighted horizontal bar with hex and %
    - swatches_grid.png    : Grid of swatches with HEX, RGB, %
    - value_strips.png     : Colors sorted by lightness (L*)
    - harmony_board.png    : Harmony suggestions for top N colors
    - palette.json         : Full report with metadata and harmonies

With --extras or --features: focal_simulation, contrast_heatmap, temperature_map,
diagnosis_card, value_compression, harmony_wheel, painting_simulation,
accent_strength_test, cinematic_lighting, limited_palette, composition_weight_map,
gold_ratio, complement_stress_test, saturation_ladder, shadow_bias, etc.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import sys
import random
from math import atan2, cos, exp, pi, sin, sqrt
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


# --- Artist feature helpers ---

def classify_temperature(rgb: tuple[int, int, int]) -> str:
    """Classify color as warm, cool, or neutral. RGB 0-255."""
    h, s, v = rgb_to_hsv_tuple(rgb[0], rgb[1], rgb[2])
    if s < 0.15:
        return "neutral"
    if (0 <= h <= 60) or (300 <= h <= 360):
        return "warm"
    if 180 <= h <= 300:
        return "cool"
    return "neutral"


def get_saturation_pct(rgb: tuple[int, int, int]) -> float:
    """HSV saturation as 0-100."""
    _, s, _ = rgb_to_hsv_tuple(rgb[0], rgb[1], rgb[2])
    return s * 100


def get_material_category(rgb: tuple[int, int, int], lab: list[float]) -> str | None:
    """Classify into material based on hue/saturation/L*."""
    h, s, v = rgb_to_hsv_tuple(rgb[0], rgb[1], rgb[2])
    l_star = lab[0]
    h_deg = h
    s_pct = s * 100

    if l_star < 25:
        return "shadow"
    if 200 <= h_deg <= 260 and s_pct > 5:
        return "sky"
    if s_pct < 15 and 40 <= l_star <= 75:
        return "metal"
    if 20 <= h_deg <= 45 and s_pct < 40:
        return "skin"
    if 20 <= h_deg <= 60 and s_pct < 25:
        return "stone"
    if 20 <= h_deg <= 40 and 15 <= s_pct <= 50:
        return "wood"
    return None


def get_material_support(colors: list[dict[str, Any]]) -> list[str]:
    """Aggregate material categories; return scene suggestions."""
    cats: dict[str, float] = {}
    for c in colors:
        m = get_material_category(tuple(c["rgb"]), c["lab"])
        if m:
            cats[m] = cats.get(m, 0) + c["weight"]
    scene_map = {
        "stone": "Earth",
        "wood": "Western",
        "shadow": "Depth",
        "skin": "Portrait",
        "metal": "Industrial",
        "sky": "Sky",
        "earth": "Desert",
    }
    support = []
    for cat, _ in sorted(cats.items(), key=lambda x: -x[1]):
        support.append(scene_map.get(cat, cat.title()))
    if not support:
        support = ["Versatile"]
    return support[:6]


def compute_palette_dna(colors: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute palette DNA: hue spread, value spread, saturation, contrast, temperature, mood."""
    if not colors:
        return {}
    hues = []
    l_stars = []
    sats = []
    for c in colors:
        h, s, _ = rgb_to_hsv_tuple(c["rgb"][0], c["rgb"][1], c["rgb"][2])
        hues.append(h)
        sats.append(s * 100)
        l_stars.append(c["lab"][0])
    hue_range = max(hues) - min(hues) if hues else 0
    l_range = max(l_stars) - min(l_stars) if l_stars else 0
    avg_sat = sum(sats) / len(sats) if sats else 0

    hue_spread = "narrow" if hue_range < 60 else ("wide" if hue_range > 150 else "medium")
    value_spread = "narrow" if l_range < 25 else ("wide" if l_range > 45 else "medium")
    sat_dominant = "low" if avg_sat < 25 else ("high" if avg_sat > 50 else "medium")

    max_de = 0
    for i, ci in enumerate(colors):
        for cj in colors[i + 1 :]:
            de = delta_e_2000(
                ci["lab"][0], ci["lab"][1], ci["lab"][2],
                cj["lab"][0], cj["lab"][1], cj["lab"][2],
            )
            max_de = max(max_de, de)
    contrast = "low" if max_de < 15 else ("high" if max_de > 40 else "moderate")

    warm = sum(1 for c in colors if classify_temperature(tuple(c["rgb"])) == "warm")
    cool = sum(1 for c in colors if classify_temperature(tuple(c["rgb"])) == "cool")
    temp_bias = "warm" if warm > cool else ("cool" if cool > warm else "neutral")

    mood = []
    if temp_bias == "warm" and sat_dominant == "low":
        mood.extend(["Grounded", "Natural", "Historical"])
    if contrast == "low":
        mood.append("Cohesive")
    if value_spread == "medium" and sat_dominant == "low":
        mood.append("Cinematic")
    if not mood:
        mood = ["Balanced"]

    return {
        "hue_spread": hue_spread,
        "value_spread": value_spread,
        "saturation_dominant": sat_dominant,
        "contrast": contrast,
        "temperature_bias": temp_bias,
        "mood": mood[:5],
    }


def infer_palette_wants(dna: dict[str, Any], temp: dict[str, float]) -> str:
    """Infer what the palette wants to be based on DNA and temperature."""
    parts = []
    if temp.get("warm_pct", 0) > 60:
        parts.append("Natural light")
        parts.append("warm key light")
    if temp.get("cool_pct", 0) < 15:
        parts.append("dusty atmosphere")
    if dna.get("saturation_dominant") == "low":
        parts.append("soft cinematic shadows")
    if dna.get("contrast") == "moderate":
        parts.append("balanced depth")
    if dna.get("value_spread") == "medium":
        parts.append("mid-value grounding")
    if not parts:
        parts = ["versatile lighting", "balanced composition"]
    return ", ".join(parts)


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


# --- Extra artist outputs ---

def draw_focal_simulation(colors: list[dict[str, Any]], out_path: str) -> None:
    """90% dominant, 8% secondary, 2% accent - large bg, smaller shapes, tiny accent."""
    if not colors:
        return
    w, h = 800, 600
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)

    dominant = colors[0]
    secondary = colors[1] if len(colors) > 1 else colors[0]
    accent = colors[-1] if len(colors) > 2 else colors[0]

    draw.rectangle([0, 0, w, h], fill=tuple(dominant["rgb"]))
    draw.ellipse([150, 100, 500, 350], fill=tuple(secondary["rgb"]))
    draw.ellipse([300, 200, 600, 450], fill=tuple(secondary["rgb"]))
    draw.rectangle([w - 80, h - 80, w, h], fill=tuple(accent["rgb"]))
    draw.text((w - 75, h - 75), "accent", fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_contrast_heatmap(colors: list[dict[str, Any]], out_path: str) -> None:
    """NxN matrix of DeltaE between every pair. Dark=low, bright=high contrast."""
    n = len(colors)
    if n < 2:
        return
    cell_sz = 40
    pad = 60
    sz = n * cell_sz + pad * 2
    img = Image.new("RGB", (sz, sz), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(9)

    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i, j] = 0
            else:
                c1, c2 = colors[i], colors[j]
                de = delta_e_2000(
                    c1["lab"][0], c1["lab"][1], c1["lab"][2],
                    c2["lab"][0], c2["lab"][1], c2["lab"][2],
                )
                matrix[i, j] = de
    max_de = max(1, matrix.max())
    for i in range(n):
        for j in range(n):
            val = matrix[i, j] / max_de
            gray = int(255 * (1 - val))  # dark = low contrast
            x0 = pad + j * cell_sz
            y0 = pad + i * cell_sz
            draw.rectangle([x0, y0, x0 + cell_sz, y0 + cell_sz], fill=(gray, gray, gray))
    for i in range(n):
        draw.text((5, pad + i * cell_sz + 12), colors[i]["hex"][:7], fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_temperature_map(colors: list[dict[str, Any]], out_path: str) -> None:
    """Horizontal bar: warm/cool/neutral %, with suggestion text."""
    warm_pct = sum(c["weight"] * 100 for c in colors if classify_temperature(tuple(c["rgb"])) == "warm")
    cool_pct = sum(c["weight"] * 100 for c in colors if classify_temperature(tuple(c["rgb"])) == "cool")
    neutral_pct = 100 - warm_pct - cool_pct
    bar_w = 600
    bar_h = 60
    img_h = 120
    img = Image.new("RGB", (bar_w + 40, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(11)
    x = 0
    if warm_pct > 0:
        w = int(bar_w * warm_pct / 100)
        draw.rectangle([x, 0, x + w, bar_h], fill=(220, 100, 60))
        draw.text((x + 5, bar_h + 5), f"Warm {warm_pct:.0f}%", fill=(0, 0, 0), font=font)
        x += w
    if cool_pct > 0:
        w = int(bar_w * cool_pct / 100)
        draw.rectangle([x, 0, x + w, bar_h], fill=(60, 120, 200))
        draw.text((x + 5, bar_h + 5), f"Cool {cool_pct:.0f}%", fill=(0, 0, 0), font=font)
        x += w
    if neutral_pct > 0:
        w = bar_w - x
        draw.rectangle([x, 0, x + w, bar_h], fill=(180, 180, 180))
        draw.text((x + 5, bar_h + 5), f"Neutral {neutral_pct:.0f}%", fill=(0, 0, 0), font=font)
    sugg = "Suggest adding deep blue or cool shadow." if cool_pct < 15 else ""
    if sugg:
        draw.text((0, bar_h + 30), sugg, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_saturation_ladder(colors: list[dict[str, Any]], out_path: str) -> None:
    """Sort by saturation (muted->vibrant), horizontal strip with hex + S%."""
    sorted_colors = sorted(colors, key=lambda c: get_saturation_pct(tuple(c["rgb"])))
    strip_h = 50
    total_w = 800
    img_h = len(sorted_colors) * strip_h + 40
    img = Image.new("RGB", (total_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)
    for i, c in enumerate(sorted_colors):
        y0 = i * strip_h
        r, g, b = c["rgb"]
        draw.rectangle([0, y0, total_w, y0 + strip_h], fill=(r, g, b))
        s_pct = get_saturation_pct(tuple(c["rgb"]))
        txt_color = (0, 0, 0) if luminance(r, g, b) > 0.5 else (255, 255, 255)
        draw.text((10, y0 + 15), f"{c['hex']}  S={s_pct:.1f}%", fill=txt_color, font=font)
    avg_s = sum(get_saturation_pct(tuple(c["rgb"])) for c in colors) / len(colors) if colors else 0
    txt = "Heavily muted. Supports realism, cinematic grading, historical themes." if avg_s < 30 else "Moderate saturation."
    draw.text((0, img_h - 35), txt, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_value_compression(colors: list[dict[str, Any]], out_path: str) -> None:
    """Grayscale strip of palette by L*, histogram of L*, suggestion if no highlights."""
    sorted_colors = sorted(colors, key=lambda c: c["lab"][0])
    strip_h = 40
    hist_h = 80
    total_w = 600
    img_h = len(sorted_colors) * strip_h + hist_h + 60
    img = Image.new("RGB", (total_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)
    for i, c in enumerate(sorted_colors):
        y0 = i * strip_h
        l_star = c["lab"][0]
        gray = int(l_star * 255 / 100)
        draw.rectangle([0, y0, total_w, y0 + strip_h], fill=(gray, gray, gray))
        draw.text((10, y0 + 10), f"{c['hex']} L*={l_star:.1f}", fill=(0, 0, 0) if l_star > 50 else (255, 255, 255), font=font)
    bins = [0.0] * 10
    for c in colors:
        idx = min(9, int(c["lab"][0] / 10))
        bins[idx] += c["weight"] * 100
    max_bin = max(bins) or 1
    for i, v in enumerate(bins):
        bar_h = int(hist_h * v / max_bin)
        x0 = 20 + i * 58
        draw.rectangle([x0, img_h - 60 - bar_h, x0 + 50, img_h - 60], fill=(150, 150, 150))
    sugg = "Add one L* > 85 highlight for sparkle." if max(c["lab"][0] for c in colors) < 85 else ""
    if sugg:
        draw.text((0, img_h - 35), sugg, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_shadow_bias(colors: list[dict[str, Any]], out_path: str) -> None:
    """Shift all colors L* *= 0.85, show before/after strips."""
    strip_h = 40
    total_w = 600
    img_h = len(colors) * strip_h * 2 + 50
    img = Image.new("RGB", (total_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)
    for i, c in enumerate(colors):
        y0 = i * strip_h
        r, g, b = c["rgb"]
        draw.rectangle([0, y0, total_w, y0 + strip_h], fill=(r, g, b))
        draw.text((10, y0 + 10), "Before", fill=(0, 0, 0) if luminance(r, g, b) > 0.5 else (255, 255, 255), font=font)
    dark_colors = []
    for c in colors:
        lab = [c["lab"][0] * 0.85, c["lab"][1], c["lab"][2]]
        rgb = lab_to_rgb(np.array([[lab]], dtype=np.float64))[0]
        dark_colors.append({"rgb": (int(rgb[0]), int(rgb[1]), int(rgb[2])), "lab": lab})
    for i, c in enumerate(dark_colors):
        y0 = len(colors) * strip_h + 30 + i * strip_h
        r, g, b = c["rgb"]
        draw.rectangle([0, y0, total_w, y0 + strip_h], fill=(r, g, b))
        draw.text((10, y0 + 10), "After -15%", fill=(0, 0, 0) if luminance(r, g, b) > 0.5 else (255, 255, 255), font=font)
    de_before = 0
    de_after = 0
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            c1, c2 = colors[i], colors[j]
            de_before += delta_e_2000(c1["lab"][0], c1["lab"][1], c1["lab"][2], c2["lab"][0], c2["lab"][1], c2["lab"][2])
            d1, d2 = dark_colors[i], dark_colors[j]
            de_after += delta_e_2000(d1["lab"][0], d1["lab"][1], d1["lab"][2], d2["lab"][0], d2["lab"][1], d2["lab"][2])
    n_pairs = len(colors) * (len(colors) - 1) // 2 or 1
    status = "Palette holds." if de_after / n_pairs > 5 else "Palette collapses - lacks shadow depth."
    draw.text((0, img_h - 20), status, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_complement_stress_test(
    colors: list[dict[str, Any]], harmonies_data: dict[str, dict[str, list[str]]], out_path: str
) -> None:
    """Dominant + pure complement, muted complement (S*0.5), saturated complement (S*1.3), value-shifted."""
    dominant = colors[0] if colors else None
    if not dominant:
        return
    base_hex = dominant["hex"]
    harmonies = harmonies_data.get(base_hex, compute_harmonies(tuple(dominant["rgb"])))
    comp_hex = harmonies.get("complementary", [dominant["hex"]])[0]
    comp_rgb = _hex_to_rgb(comp_hex)
    h2, s2, v2 = rgb_to_hsv_tuple(comp_rgb[0], comp_rgb[1], comp_rgb[2])
    muted = hsv_to_rgb_tuple(h2, s2 * 0.5, v2)
    saturated = hsv_to_rgb_tuple(h2, min(1.0, s2 * 1.3), v2)
    val_shift_up = hsv_to_rgb_tuple(h2, s2, min(1.0, v2 * 1.2))
    sw = 70
    row_h = sw + 40
    img = Image.new("RGB", (sw * 5 + 100, row_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(8)
    items = [
        (tuple(dominant["rgb"]), "Base"),
        (comp_rgb, "Pure"),
        (muted, "Muted"),
        (saturated, "Saturated"),
        (val_shift_up, "Value+"),
    ]
    for i, (rgb, label) in enumerate(items):
        x0 = 15 + i * (sw + 8)
        draw.rectangle([x0, 0, x0 + sw, sw], fill=rgb)
        draw.text((x0, sw + 5), label, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_diagnosis_card(
    colors: list[dict[str, Any]],
    dna: dict[str, Any],
    material_support: list[str],
    palette_wants: str,
    out_path: str,
) -> None:
    """Compact card: labels, suggestions, material support, palette wants."""
    w, h = 450, 380
    img = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)
    font_small = _get_font(8)
    y = 15
    labels = []
    if dna.get("temperature_bias") == "warm" and dna.get("saturation_dominant") == "low":
        labels.append("Earthy")
    if dna.get("value_spread") == "medium":
        labels.append("Mid-value heavy")
    if dna.get("saturation_dominant") == "low":
        labels.append("Low saturation dominant")
    if any(c["lab"][0] < 30 for c in colors):
        labels.append("Strong shadow anchors")
    if dna.get("mood"):
        labels.extend(dna["mood"][:2])
    draw.text((15, y), " | ".join(labels[:5]), fill=(0, 0, 0), font=font)
    y += 35
    suggs = []
    if max(c["lab"][0] for c in colors) < 85:
        suggs.append("Increase highlight contrast")
    if dna.get("saturation_dominant") == "low":
        suggs.append("Add one high-chroma focal pop")
    if dna.get("temperature_bias") == "warm":
        suggs.append("Push shadows cooler for depth")
    for s in suggs[:3]:
        draw.text((15, y), f"• {s}", fill=(60, 60, 60), font=font_small)
        y += 22
    y += 10
    if material_support:
        draw.text((15, y), "Supports: " + ", ".join(material_support[:5]), fill=(0, 0, 0), font=font_small)
        y += 30
    draw.text((15, y), "What this palette wants:", fill=(0, 0, 0), font=font)
    y += 20
    text = palette_wants[:120] + ("..." if len(palette_wants) > 120 else "")
    draw.text((15, y), text, fill=(50, 50, 50), font=font_small)
    img.save(out_path)


def draw_harmony_wheel(
    colors: list[dict[str, Any]], harmonies_data: dict[str, dict[str, list[str]]], out_path: str
) -> None:
    """Plot colors on circular wheel; draw lines for complement, triad, tetrad."""
    sz = 500
    cx, cy = sz // 2, sz // 2
    r_outer = 200
    r_inner = 130
    img = Image.new("RGB", (sz, sz), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(8)
    for deg in range(0, 360, 2):
        rad = deg * pi / 180
        h_norm = deg / 360.0
        r, g, b = colorsys.hsv_to_rgb(h_norm, 1.0, 1.0)
        rgb = (int(r * 255), int(g * 255), int(b * 255))
        x1 = cx + r_inner * cos(rad)
        y1 = cy - r_inner * sin(rad)
        x2 = cx + r_outer * cos(rad)
        y2 = cy - r_outer * sin(rad)
        draw.line([(x1, y1), (x2, y2)], fill=rgb, width=4)
    dot_r = 12
    for c in colors[:min(8, len(colors))]:
        h, s, _ = rgb_to_hsv_tuple(c["rgb"][0], c["rgb"][1], c["rgb"][2])
        rad = (h - 90) * pi / 180
        r = r_inner + (r_outer - r_inner) * s
        x = cx + r * cos(rad)
        y = cy - r * sin(rad)
        draw.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=tuple(c["rgb"]), outline=(0, 0, 0))
    dominant = colors[0] if colors else None
    if dominant:
        harmonies = harmonies_data.get(dominant["hex"], compute_harmonies(tuple(dominant["rgb"])))
        comp_hex = harmonies.get("complementary", [dominant["hex"]])[0]
        comp_rgb = _hex_to_rgb(comp_hex)
        h1, _, _ = rgb_to_hsv_tuple(dominant["rgb"][0], dominant["rgb"][1], dominant["rgb"][2])
        h2, _, _ = rgb_to_hsv_tuple(comp_rgb[0], comp_rgb[1], comp_rgb[2])
        rad1 = (h1 - 90) * pi / 180
        rad2 = (h2 - 90) * pi / 180
        mid_r = (r_inner + r_outer) / 2
        x1, y1 = cx + mid_r * cos(rad1), cy - mid_r * sin(rad1)
        x2, y2 = cx + mid_r * cos(rad2), cy - mid_r * sin(rad2)
        draw.line([(x1, y1), (x2, y2)], fill=(130, 130, 130), width=2)
    img.save(out_path)


def draw_painting_simulation(colors: list[dict[str, Any]], out_path: str, seed: int | None = None) -> None:
    """Abstract composition: 10-15 random shapes using palette colors."""
    if seed is not None:
        random.seed(seed)
    w, h = 800, 600
    base = Image.new("RGB", (w, h), tuple(colors[0]["rgb"]) if colors else (255, 255, 255))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    weights = [c["weight"] for c in colors]
    total_w = sum(weights) or 1
    for _ in range(12):
        idx = random.choices(range(len(colors)), weights=weights)[0]
        r, g, b = colors[idx]["rgb"]
        alpha = random.randint(80, 180)
        x1, y1 = random.randint(0, w - 200), random.randint(0, h - 150)
        x2, y2 = x1 + random.randint(100, 250), y1 + random.randint(80, 200)
        if random.random() > 0.5:
            draw.ellipse([x1, y1, x2, y2], fill=(r, g, b, alpha))
        else:
            draw.rectangle([x1, y1, x2, y2], fill=(r, g, b, alpha))
    base = base.convert("RGBA")
    out_img = Image.alpha_composite(base, overlay)
    out_img = out_img.convert("RGB")
    out_img.save(out_path)


def draw_accent_strength_test(colors: list[dict[str, Any]], top_n: int, out_path: str) -> None:
    """Per dominant color: base + sat boost, value boost, darker grounding."""
    top = colors[:top_n]
    sw = 60
    row_h = sw + 50
    n_cols = 4
    img_w = n_cols * (sw + 20) + 40
    img_h = len(top) * row_h
    img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(8)
    for row_idx, c in enumerate(top):
        r, g, b = c["rgb"]
        h, s, v = rgb_to_hsv_tuple(r, g, b)
        s = max(0.05, min(1.0, s))
        v = max(0.1, min(1.0, v))
        variants = [
            (hsv_to_rgb_tuple(h, min(1.0, s * 1.4), v), "Sat boost"),
            (hsv_to_rgb_tuple(h, s, min(1.0, v * 1.2)), "Value boost"),
            (hsv_to_rgb_tuple(h, s, max(0.1, v * 0.6)), "Darker"),
        ]
        items = [(tuple(c["rgb"]), "Base")] + variants
        for col_idx, (rgb, label) in enumerate(items):
            x0 = 20 + col_idx * (sw + 15)
            y0 = row_idx * row_h + 10
            draw.rectangle([x0, y0, x0 + sw, y0 + sw], fill=rgb)
            draw.text((x0, y0 + sw + 3), label, fill=(0, 0, 0), font=font)
    img.save(out_path)


def draw_cinematic_lighting(colors: list[dict[str, Any]], top_n: int, out_path: str) -> None:
    """Warm light/cool shadow, cool light/warm shadow, neutral - swatches per row."""
    top = colors[:top_n]
    sw = 50
    row_h = sw + 60
    scenarios = [
        ("Warm light / Cool shadow", 20, -20),
        ("Cool light / Warm shadow", -20, 20),
        ("Neutral", 0, 0),
    ]
    n_rows = len(scenarios)
    n_cols = len(top) * 2
    img_w = n_cols * (sw + 5) + 100
    img_h = n_rows * row_h
    img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(9)
    for row_idx, (label, light_shift, shadow_shift) in enumerate(scenarios):
        y0 = row_idx * row_h
        draw.text((5, y0 + 5), label, fill=(0, 0, 0), font=font)
        x = 100
        for c in top:
            r, g, b = c["rgb"]
            h, s, v = rgb_to_hsv_tuple(r, g, b)
            light_rgb = hsv_to_rgb_tuple((h + light_shift) % 360, s, min(1.0, v * 1.1))
            shadow_rgb = hsv_to_rgb_tuple((h + shadow_shift) % 360, s, max(0.2, v * 0.7))
            draw.rectangle([x, y0 + 25, x + sw, y0 + 25 + sw], fill=light_rgb)
            x += sw + 5
            draw.rectangle([x, y0 + 25, x + sw, y0 + 25 + sw], fill=shadow_rgb)
            x += sw + 15
    img.save(out_path)


def draw_limited_palette(colors: list[dict[str, Any]], out_path: str, seed: int | None = None) -> None:
    """3-color, 5-color, 2-color composition previews."""
    if seed is not None:
        random.seed(seed)
    w, h = 350, 200
    configs = [
        (3, colors[:3] if len(colors) >= 3 else colors),
        (5, colors[:5] if len(colors) >= 5 else colors),
        (2, [colors[0], colors[-1]] if len(colors) >= 2 else colors),
    ]
    total_h = 0
    for _, pal in configs:
        total_h += h + 50
    img = Image.new("RGB", (w + 40, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(10)
    y0 = 0
    for n, pal in configs:
        if not pal:
            continue
        draw.text((10, y0 + 5), f"{n}-color palette", fill=(0, 0, 0), font=font)
        bg = pal[0]["rgb"]
        draw.rectangle([10, y0 + 30, 10 + w, y0 + 30 + h], fill=tuple(bg))
        for i, c in enumerate(pal):
            x1 = 10 + random.randint(20, w // 3)
            y1 = y0 + 40 + random.randint(0, 60)
            x2 = x1 + random.randint(80, 150)
            y2 = y1 + random.randint(60, 120)
            if random.random() > 0.5:
                draw.ellipse([x1, y1, x2, y2], fill=tuple(c["rgb"]))
            else:
                draw.rectangle([x1, y1, x2, y2], fill=tuple(c["rgb"]))
        y0 += h + 50
    img.save(out_path)


def draw_composition_weight_map(colors: list[dict[str, Any]], out_path: str) -> None:
    """Radial: size=weight, distance=saturation, angle=hue."""
    sz = 400
    cx, cy = sz // 2, sz // 2
    img = Image.new("RGB", (sz, sz), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(8)
    total_w = sum(c["weight"] for c in colors) or 1
    max_sat = max(get_saturation_pct(tuple(c["rgb"])) for c in colors) or 1
    for c in colors:
        h, s, _ = rgb_to_hsv_tuple(c["rgb"][0], c["rgb"][1], c["rgb"][2])
        rad = (h - 90) * pi / 180
        dist = 100 + 80 * (get_saturation_pct(tuple(c["rgb"])) / max_sat)
        r_circle = max(8, 40 * (c["weight"] / total_w * len(colors)))
        x = cx + dist * cos(rad)
        y = cy - dist * sin(rad)
        draw.ellipse([x - r_circle, y - r_circle, x + r_circle, y + r_circle], fill=tuple(c["rgb"]), outline=(0, 0, 0))
    img.save(out_path)


def draw_gold_ratio(colors: list[dict[str, Any]], out_path: str) -> None:
    """Suggest 60/30/10 or 70/20/10 structure; visual breakdown."""
    top_w = colors[0]["weight"] * 100 if colors else 20
    if 15 <= top_w <= 25:
        pct = (60, 30, 10)
    else:
        pct = (70, 20, 10)
    bar_w = 600
    bar_h = 60
    img = Image.new("RGB", (bar_w + 40, bar_h + 80), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(11)
    x = 0
    pal = colors[:3] if len(colors) >= 3 else (colors + colors[:1])[:3]
    labels = ["Dominant", "Secondary", "Accent"]
    for i, (p, c) in enumerate(zip(pct, pal)):
        w = int(bar_w * p / 100)
        draw.rectangle([x, 0, x + w, bar_h], fill=tuple(c["rgb"]))
        draw.text((x + 5, bar_h + 5), f"{labels[i]} {p}%", fill=(0, 0, 0), font=font)
        x += w
    draw.text((0, bar_h + 30), f"Suggested: {pct[0]}% dominant, {pct[1]}% secondary, {pct[2]}% accent", fill=(0, 0, 0), font=font)
    img.save(out_path)


def write_json(
    out_path: str,
    input_meta: dict[str, Any],
    colors: list[dict[str, Any]],
    harmonies_per_color: dict[str, dict[str, list[str]]],
    temperature: dict[str, float] | None = None,
    palette_dna: dict[str, Any] | None = None,
    material_support: list[str] | None = None,
    palette_wants: str | None = None,
) -> None:
    """Write palette.json with input metadata, colors, harmonies, and optional extras."""
    data: dict[str, Any] = {
        "input": input_meta,
        "colors": colors,
        "harmonies": harmonies_per_color,
    }
    if temperature is not None:
        data["temperature"] = temperature
    if palette_dna is not None:
        data["palette_dna"] = palette_dna
    if material_support is not None:
        data["material_support"] = material_support
    if palette_wants is not None:
        data["palette_wants"] = palette_wants
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --- Main ---

EXTRA_FEATURES = [
    "focal", "heatmap", "temperature", "diagnosis", "value_compression",
    "harmony_wheel", "painting", "accent_test", "cinematic", "material",
    "limited_palette", "weight_map", "gold_ratio", "complement_stress",
    "saturation_ladder", "shadow_bias", "dna", "wants",
]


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
    parser.add_argument("--extras", action="store_true", help="Enable all artist features")
    parser.add_argument("--features", type=str, default="", help="Comma-separated: " + ",".join(EXTRA_FEATURES))
    args = parser.parse_args()

    enabled = set(
        f.strip().lower() for f in args.features.split(",") if f.strip()
    ) if args.features else set()
    if args.extras:
        enabled = set(EXTRA_FEATURES)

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

    temperature: dict[str, float] | None = None
    palette_dna: dict[str, Any] | None = None
    material_support: list[str] | None = None
    palette_wants: str | None = None
    if enabled:
        warm_pct = sum(c["weight"] * 100 for c in colors if classify_temperature(tuple(c["rgb"])) == "warm")
        cool_pct = sum(c["weight"] * 100 for c in colors if classify_temperature(tuple(c["rgb"])) == "cool")
        neutral_pct = 100 - warm_pct - cool_pct
        temperature = {"warm_pct": round(warm_pct, 1), "cool_pct": round(cool_pct, 1), "neutral_pct": round(neutral_pct, 1)}
        palette_dna = compute_palette_dna(colors)
        material_support = get_material_support(colors)
        palette_wants = infer_palette_wants(palette_dna, temperature)

    json_path = os.path.join(args.out, "palette.json")
    write_json(
        json_path, input_meta, colors, harmonies_per_color,
        temperature=temperature, palette_dna=palette_dna,
        material_support=material_support, palette_wants=palette_wants,
    )

    out_dir = args.out
    draw_palette_weighted(colors, os.path.join(out_dir, "palette_weighted.png"))
    draw_swatches_grid(colors, os.path.join(out_dir, "swatches_grid.png"))
    draw_value_strips(colors, os.path.join(out_dir, "value_strips.png"))
    draw_harmony_board(
        colors, args.top, harmonies_per_color, os.path.join(out_dir, "harmony_board.png")
    )

    print(f"Input: {args.input}")
    print(f"Clusters: {args.k} requested, {len(colors)} after deduplication")
    print(f"Output: {args.out}")
    print("  - palette.json")
    print("  - palette_weighted.png")
    print("  - swatches_grid.png")
    print("  - value_strips.png")
    print("  - harmony_board.png")

    if enabled:
        if "focal" in enabled:
            draw_focal_simulation(colors, os.path.join(out_dir, "focal_simulation.png"))
            print("  - focal_simulation.png")
        if "heatmap" in enabled:
            draw_contrast_heatmap(colors, os.path.join(out_dir, "contrast_heatmap.png"))
            print("  - contrast_heatmap.png")
        if "temperature" in enabled:
            draw_temperature_map(colors, os.path.join(out_dir, "temperature_map.png"))
            print("  - temperature_map.png")
        if "saturation_ladder" in enabled:
            draw_saturation_ladder(colors, os.path.join(out_dir, "saturation_ladder.png"))
            print("  - saturation_ladder.png")
        if "value_compression" in enabled:
            draw_value_compression(colors, os.path.join(out_dir, "value_compression.png"))
            print("  - value_compression.png")
        if "shadow_bias" in enabled:
            draw_shadow_bias(colors, os.path.join(out_dir, "shadow_bias.png"))
            print("  - shadow_bias.png")
        if "complement_stress" in enabled:
            draw_complement_stress_test(
                colors, harmonies_per_color, os.path.join(out_dir, "complement_stress_test.png")
            )
            print("  - complement_stress_test.png")
        if "diagnosis" in enabled and palette_dna and material_support and palette_wants:
            draw_diagnosis_card(
                colors, palette_dna, material_support, palette_wants,
                os.path.join(out_dir, "diagnosis_card.png"),
            )
            print("  - diagnosis_card.png")
        if "harmony_wheel" in enabled:
            draw_harmony_wheel(colors, harmonies_per_color, os.path.join(out_dir, "harmony_wheel.png"))
            print("  - harmony_wheel.png")
        if "painting" in enabled:
            draw_painting_simulation(
                colors, os.path.join(out_dir, "painting_simulation.png"), seed=args.seed
            )
            print("  - painting_simulation.png")
        if "accent_test" in enabled:
            draw_accent_strength_test(
                colors, args.top, os.path.join(out_dir, "accent_strength_test.png")
            )
            print("  - accent_strength_test.png")
        if "cinematic" in enabled:
            draw_cinematic_lighting(
                colors, args.top, os.path.join(out_dir, "cinematic_lighting.png")
            )
            print("  - cinematic_lighting.png")
        if "limited_palette" in enabled:
            draw_limited_palette(
                colors, os.path.join(out_dir, "limited_palette.png"), seed=args.seed
            )
            print("  - limited_palette.png")
        if "weight_map" in enabled:
            draw_composition_weight_map(
                colors, os.path.join(out_dir, "composition_weight_map.png")
            )
            print("  - composition_weight_map.png")
        if "gold_ratio" in enabled:
            draw_gold_ratio(colors, os.path.join(out_dir, "gold_ratio.png"))
            print("  - gold_ratio.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
