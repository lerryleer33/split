#!/usr/bin/env python3
"""Generate the Stem Splitter app icon: macOS-style rounded squircle (1024x1024 RGBA).

Motif: satu gelombang audio yang terpisah menjadi empat "stem" berwarna
(cyan, kuning, pink, lime) di atas gradient biru-violet, dengan glow lembut.

Jalankan:  /usr/local/bin/python3 scripts/make_icon.py [output.png]
Butuh: numpy, Pillow.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_SIZE = 1024
SS = 3  # supersampling factor
W = OUT_SIZE * SS  # working canvas (3072)
K = W / 1024.0  # scale helper: kalikan ukuran skala 1024 dengan K

# Geometri tile ala grid ikon macOS Big Sur+:
# kanvas 1024, body 824x824 di tengah (margin 100), squircle eksponen ~5.
TILE_MARGIN = 100.0 * K
TILE_HALF = (512.0 - 100.0) * K  # 412*K
CX = W / 2.0
EXPONENT = 5.0


def superellipse_f(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    dx = np.abs(xs - CX) / TILE_HALF
    dy = np.abs(ys - CX) / TILE_HALF
    return dx**EXPONENT + dy**EXPONENT


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def build_background(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Gradient biru -> violet -> ungu dengan highlight dan vignette. Return RGB float 0..255."""
    x_left = CX - TILE_HALF
    y_top = CX - TILE_HALF
    size = TILE_HALF * 2.0
    xr = (xs - x_left) / size  # 0..1 dalam tile
    yr = (ys - y_top) / size

    # Diagonal gradient 3-stop
    t = np.clip((xr + yr) * 0.5, 0.0, 1.0)[..., None]
    c0 = np.array([46, 116, 255], dtype=np.float32)   # biru elektrik
    c1 = np.array([94, 72, 252], dtype=np.float32)    # violet
    c2 = np.array([176, 58, 242], dtype=np.float32)   # ungu-magenta
    rgb = np.where(t < 0.5, lerp(c0, c1, t * 2.0), lerp(c1, c2, (t - 0.5) * 2.0))

    def radial_glow(cxr, cyr, radius, color, strength):
        d = np.sqrt((xr - cxr) ** 2 + (yr - cyr) ** 2) / radius
        a = (np.clip(1.0 - d, 0.0, 1.0) ** 2 * strength)[..., None]
        return rgb * (1 - a) + np.array(color, dtype=np.float32) * a

    # Sorotan hangat kiri-atas
    rgb = radial_glow(0.26, 0.14, 0.78, (150, 205, 255), 0.55)
    # Aksen magenta kanan-bawah
    rgb = radial_glow(0.92, 0.94, 0.62, (255, 120, 225), 0.28)
    # "Lift" lembut di tengah supaya motif menonjol
    rgb = radial_glow(0.50, 0.50, 0.52, (220, 225, 255), 0.13)

    # Vignette gelap halus di tepi bawah
    v = smoothstep(0.35, 1.05, yr)[..., None]
    rgb = rgb * (1 - 0.30 * v) + np.array([18, 6, 52], dtype=np.float32) * (0.30 * v)
    return np.clip(rgb, 0, 255)


# Empat lane stem: (warna RGB, offset y relatif tile, amplitudo skala-1024, frekuensi, fase, ketebalan skala-1024)
LANES = [
    ((86, 232, 255), -0.166, 27.0, 2.35, 0.55, 22.0),   # cyan  — vocals
    ((255, 212, 66), -0.055, 25.0, 4.90, 1.85, 21.0),   # kuning — drums
    ((255, 106, 163), 0.056, 32.0, 1.22, 0.95, 24.0),   # pink  — bass
    ((168, 246, 96), 0.167, 26.0, 3.55, 2.35, 22.0),    # lime  — other
]


def ribbon_polygon(lane, x_start: float, x_end: float, base_y: float, n: int = 700):
    (_, y_off, amp, freq, phase, thick) = lane
    cx_y = base_y + y_off * (TILE_HALF * 2.0)
    amp_px = amp * K
    half_t = thick * K * 0.5
    us = np.linspace(0.0, 1.0, n)
    xs = x_start + (x_end - x_start) * us
    env = np.sin(math.pi * us) ** 0.5
    ys = cx_y + amp_px * env * np.sin(2.0 * math.pi * freq * us + phase)
    top = [(float(xs[i]), float(ys[i] - half_t)) for i in range(n)]
    bot = [(float(xs[i]), float(ys[i] + half_t)) for i in range(n - 1, -1, -1)]
    return top + bot, xs[0], xs[-1], cx_y, half_t


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "src-tauri" / "app-icon.png"

    # ---- koordinat & mask squircle ----
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    f = superellipse_f(xx + 0.5, yy + 0.5)

    # ---- background ----
    bg = build_background(xx + 0.5, yy + 0.5)

    # ---- ribbons: layer warna + layer alpha terpisah (agar glow tidak berbayang gelap) ----
    x_margin = 104.0 * K
    x_start = TILE_MARGIN + x_margin
    x_end = W - TILE_MARGIN - x_margin
    ribbons_rgb = Image.new("RGB", (W, W), (0, 0, 0))
    ribbons_a = Image.new("L", (W, W), 0)
    draw_rgb = ImageDraw.Draw(ribbons_rgb)
    draw_a = ImageDraw.Draw(ribbons_a)
    for lane in LANES:
        color = lane[0]
        poly, x0, x1, cy, r = ribbon_polygon(lane, x_start, x_end, CX)
        draw_rgb.polygon(poly, fill=color)
        draw_a.polygon(poly, fill=255)
        # round caps
        for xc in (x0, x1):
            box = [xc - r, cy - r, xc + r, cy + r]
            draw_rgb.ellipse(box, fill=color)
            draw_a.ellipse(box, fill=255)

    # Glow aditif (screen blend): blur warna di atas latar hitam, tanpa campuran hitam.
    rgb = bg.copy()
    glow_rgb = np.asarray(ribbons_rgb.filter(ImageFilter.GaussianBlur(radius=15.0 * K)), dtype=np.float32)
    g = np.clip(glow_rgb * 1.05, 0, 255)
    rgb = 255.0 - (255.0 - rgb) * (255.0 - g) / 255.0

    # Ribbon tajam di atasnya
    ribbon_arr = np.asarray(ribbons_rgb, dtype=np.float32)
    ra = np.asarray(ribbons_a, dtype=np.float32)[..., None] / 255.0
    rgb = rgb * (1.0 - ra) + ribbon_arr * ra

    # ---- sheen kaca di bagian atas + rim highlight ----
    size = TILE_HALF * 2.0
    yr = (yy + 0.5 - (CX - TILE_HALF)) / size
    sheen = (np.clip(1.0 - yr / 0.46, 0.0, 1.0) ** 1.7) * 0.16
    rgb = rgb * (1 - sheen[..., None]) + 255.0 * sheen[..., None]

    rim = smoothstep(0.960, 1.0, f) * 0.30
    rgb = rgb * (1 - rim[..., None]) + 255.0 * rim[..., None]

    # ---- rakit tile RGBA ----
    # Alpha antialias ~1px: f = 1 di tepi squircle, gradien |∇f| ≈ EXPONENT / TILE_HALF per piksel.
    grad_px = TILE_HALF / EXPONENT
    alpha = np.clip(0.5 + (1.0 - f) * grad_px, 0.0, 1.0)
    tile = np.zeros((W, W, 4), dtype=np.float32)
    tile[..., :3] = np.clip(rgb, 0, 255)
    tile[..., 3] = alpha * 255.0

    # ---- drop shadow lembut ----
    sh = Image.fromarray(np.clip(tile[..., 3], 0, 255).astype(np.uint8), "L")
    shadow = Image.new("L", (W, W), 0)
    shadow.paste(sh, (0, int(round(13.0 * K))))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=19.0 * K))
    sh_a = (np.asarray(shadow, dtype=np.float32) / 255.0) * 0.44

    canvas = np.zeros((W, W, 4), dtype=np.float32)
    canvas[..., 3] = sh_a * 255.0  # hitam dengan alpha bayangan

    # composite tile di atas shadow (straight alpha over)
    ta = tile[..., 3:4] / 255.0
    out_a = ta + (canvas[..., 3:4] / 255.0) * (1 - ta)
    out_rgb = (tile[..., :3] * ta + canvas[..., :3] * (canvas[..., 3:4] / 255.0) * (1 - ta)) / np.maximum(out_a, 1e-6)
    canvas[..., :3] = out_rgb
    canvas[..., 3] = out_a[..., 0] * 255.0

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGBA")
    img = img.resize((OUT_SIZE, OUT_SIZE), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG", optimize=True)
    print(f"wrote {out_path} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
