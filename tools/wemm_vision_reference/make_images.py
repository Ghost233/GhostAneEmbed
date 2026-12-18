#!/usr/bin/env python3
"""Deterministic synthetic image fixtures for T40 WeMM vision evidence.

Run with the external acceptance venv (Pillow only); outputs go to ./images.
The JPEG fixture is deliberately high quality 4:4:4 with smooth low-frequency
content: Apple ImageIO and libjpeg/Pillow JPEG decoders differ in IDCT/chroma
rounding, and the WeMM vision tower is sensitive to small pixel changes; this
fixture keeps the native-vs-official final embedding cosine >= 0.999. Decode
differences are documented in docs/evidence/t40-wemm-vision.md.
"""
from pathlib import Path
import math
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "images"

def rgb_gradient_canvas(w, h):
    im = Image.new("RGB", (w, h))
    px = im.load()
    return im, px

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1 small square PNG: diagonal gradient, striped square, circle, bright line.
    W, H = 96, 96
    im, px = rgb_gradient_canvas(W, H)
    for y in range(H):
        for x in range(W):
            px[x, y] = (int(40 + 160 * x / (W - 1)), int(60 + 120 * y / (H - 1)),
                        int(180 - 100 * ((x + y) / (W + H - 2))))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 36, 36], fill=(240, 190, 40))
    d.ellipse([50, 48, 86, 84], fill=(220, 60, 80))
    d.line([0, H - 1, W - 1, 10], fill=(250, 250, 250), width=3)
    im.save(OUT / "square_gradient_96x96.png", optimize=False)

    # 2 wide landscape JPEG, 4:4:4 quality=100, smooth blurred shapes + water band.
    W, H = 640, 240
    im, px = rgb_gradient_canvas(W, H)
    for y in range(H):
        for x in range(W):
            t = y / (H - 1)
            px[x, y] = (int(245 - 55 * t), int(165 + 50 * t), int(125 + 95 * t))
    d = ImageDraw.Draw(im)
    d.ellipse([490, 28, 580, 118], fill=(255, 238, 170))
    d.polygon([(0, 180), (170, 92), (340, 180)], fill=(88, 104, 145))
    d.polygon([(200, 180), (430, 74), (660, 180)], fill=(108, 122, 160))
    d.polygon([(370, 180), (520, 112), (670, 180)], fill=(78, 92, 132))
    im = im.filter(ImageFilter.GaussianBlur(radius=3))
    px = im.load()
    for y in range(180, H):
        for x in range(W):
            r, g, b = px[x, y]
            band = int(10 * math.sin(y * 0.35 + x * 0.025))
            px[x, y] = (max(0, r - 25 + band), max(0, g - 10 + band), min(255, b + 20 + band))
    im.save(OUT / "wide_landscape_640x240.jpg", quality=100, subsampling=0, optimize=False)

    # 3 portrait shapes WebP lossless 180x480 (upscaled width only).
    W, H = 180, 480
    im, px = rgb_gradient_canvas(W, H)
    for y in range(H):
        for x in range(W):
            px[x, y] = (int(20 + 100 * y / H), int(50 + 80 * (1 - y / H)), int(120 + 90 * x / W))
    d = ImageDraw.Draw(im)
    for i in range(6):
        y = 20 + i * 75
        col = [(255, 220, 80), (70, 210, 120), (250, 110, 90), (100, 170, 255), (220, 120, 240), (255, 160, 60)][i]
        if i % 2 == 0:
            d.ellipse([30, y, 150, y + 80], fill=col)
        else:
            d.rounded_rectangle([20, y, 160, y + 70], radius=18, fill=col)
    im.save(OUT / "portrait_shapes_180x480.webp", lossless=True, quality=100, method=6)

    # 4 asymmetric odd-dimension WebP lossless 333x197 (both axes upscaled).
    W, H = 333, 197
    im, px = rgb_gradient_canvas(W, H)
    for y in range(H):
        for x in range(W):
            px[x, y] = (int(30 + 170 * x / W), int(200 - 120 * y / H),
                        int(60 + 140 * ((x + 2 * y) / (W + 2 * H))))
    d = ImageDraw.Draw(im)
    for i in range(0, W, 41):
        d.line([i, 0, i, H], fill=(240, 240, 240), width=2)
    for j in range(0, H, 37):
        d.line([0, j, W, j], fill=(25, 25, 35), width=2)
    d.polygon([(40, 150), (150, 30), (260, 150), (200, 180), (80, 180)], fill=(255, 210, 70))
    im.save(OUT / "asymmetric_333x197.webp", lossless=True, quality=100, method=6)

    # 5 larger wide PNG 1024x448 (1536 patches, 448 merged image tokens, 8 ANE chunks).
    W, H = 1024, 448
    im, px = rgb_gradient_canvas(W, H)
    for y in range(H):
        for x in range(W):
            r = int(50 + 180 * math.sin(x * 0.012) ** 2)
            g = int(60 + 150 * y / H)
            b = int(80 + 120 * math.cos(x * 0.007 + y * 0.02) ** 2)
            px[x, y] = (r, g, b)
    d = ImageDraw.Draw(im)
    d.ellipse([700, 80, 960, 340], fill=(40, 120, 230))
    for k in range(10):
        d.rectangle([30, 30 + k * 40, 450, 42 + k * 40], fill=(250, 220, 60))
    im.save(OUT / "large_wide_1024x448.png", optimize=False)

if __name__ == "__main__":
    main()
