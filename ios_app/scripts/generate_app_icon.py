#!/usr/bin/env python3
"""Generate 1024x1024 opaque RGB AppIcon PNG matching android_app's dark tech theme."""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

SIZE = 1024


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _blend(dst: tuple[int, int, int], src: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    if alpha <= 0.0:
        return dst
    if alpha >= 1.0:
        return src
    inv = 1.0 - alpha
    return (
        int(round(dst[0] * inv + src[0] * alpha)),
        int(round(dst[1] * inv + src[1] * alpha)),
        int(round(dst[2] * inv + src[2] * alpha)),
    )


def _dist_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    seg_len2 = vx * vx + vy * vy
    if seg_len2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len2))
    cx, cy = ax + t * vx, ay + t * vy
    return math.hypot(px - cx, py - cy)


def _rounded_rect_sdf(px: float, py: float, x0: float, y0: float, x1: float, y1: float, r: float) -> float:
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    hx = (x1 - x0) * 0.5 - r
    hy = (y1 - y0) * 0.5 - r
    qx = abs(px - cx) - hx
    qy = abs(py - cy) - hy
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def render_icon_png(size: int = SIZE) -> bytes:
    scale = size / 108.0
    bg_top = (7, 13, 26)      # #070D1A
    bg_bot = (13, 25, 48)     # subtle depth gradient
    card_fill = (17, 31, 56)  # #111F38
    cyan_border = (34, 211, 238)  # #22D3EE
    trend_gold = (253, 230, 138)  # #FDE68A
    gold_accent = (245, 158, 11)  # #F59E0B

    bars = [
        (35.0, 58.0, 40.0, 70.0, (14, 116, 144)),   # #0E7490
        (43.0, 50.0, 48.0, 70.0, (6, 182, 212)),    # #06B6D4
        (51.0, 44.0, 56.0, 70.0, (34, 211, 238)),   # #22D3EE
        (59.0, 53.0, 64.0, 70.0, (6, 182, 212)),    # #06B6D4
        (67.0, 39.0, 73.0, 70.0, gold_accent),      # #F59E0B
    ]
    pts = [(37.5, 54.0), (45.5, 46.0), (53.5, 40.0), (61.5, 49.0), (70.0, 35.0)]
    nodes = [
        (37.5, 54.0, 2.5, cyan_border),
        (53.5, 40.0, 2.7, cyan_border),
        (70.0, 35.0, 3.2, gold_accent),
    ]

    # Map viewport [18..90] into full 1024x1024 icon nicely
    view_min = 18.0
    view_span = 72.0

    rows = bytearray()
    for y in range(size):
        rows.append(0)  # PNG filter type 0
        t_bg = y / max(1, size - 1)
        base_r = int(round(bg_top[0] * (1.0 - t_bg) + bg_bot[0] * t_bg))
        base_g = int(round(bg_top[1] * (1.0 - t_bg) + bg_bot[1] * t_bg))
        base_b = int(round(bg_top[2] * (1.0 - t_bg) + bg_bot[2] * t_bg))
        vy = view_min + (y + 0.5) * view_span / size

        for x in range(size):
            vx = view_min + (x + 0.5) * view_span / size
            col = (base_r, base_g, base_b)

            # Subtle radial glow behind chart
            glow_d = math.hypot(vx - 54.0, vy - 52.0)
            if glow_d < 34.0:
                glow_a = ((1.0 - glow_d / 34.0) ** 2) * 0.22
                col = _blend(col, (14, 116, 144), glow_a)

            # Rounded dashboard card: x in [28, 80], y in [30, 78], r=6
            sdf = _rounded_rect_sdf(vx, vy, 28.0, 30.0, 80.0, 78.0, 6.0)
            if sdf < 1.2:
                fill_a = max(0.0, min(1.0, 0.5 - sdf * 2.0))
                col = _blend(col, card_fill, fill_a)
                border_dist = abs(sdf)
                if border_dist < 1.2:
                    border_a = max(0.0, min(1.0, (0.95 - border_dist) * 2.0)) * 0.72
                    col = _blend(col, cyan_border, border_a)

            # Five vertical bars with soft top corners
            for bx0, by0, bx1, by1, bcol in bars:
                if bx0 - 0.5 <= vx <= bx1 + 0.5 and by0 - 0.5 <= vy <= by1 + 0.5:
                    bsdf = _rounded_rect_sdf(vx, vy, bx0, by0, bx1, by1, 0.9)
                    ba = max(0.0, min(1.0, 0.5 - bsdf * 2.5))
                    if ba > 0.0:
                        col = _blend(col, bcol, ba)

            # Trend line segments
            min_seg = 999.0
            for idx in range(len(pts) - 1):
                d = _dist_segment(vx, vy, pts[idx][0], pts[idx][1], pts[idx + 1][0], pts[idx + 1][1])
                if d < min_seg:
                    min_seg = d
            if min_seg < 1.6:
                line_a = max(0.0, min(1.0, (1.25 - min_seg) * 2.4))
                col = _blend(col, trend_gold, line_a)

            # Highlight nodes
            for nx, ny, nr, ncol in nodes:
                nd = math.hypot(vx - nx, vy - ny)
                if nd < nr + 0.8:
                    na = max(0.0, min(1.0, (nr - nd + 0.25) * 2.5))
                    col = _blend(col, ncol, na)

            rows.extend(col)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def main() -> None:
    ios_dir = Path(__file__).resolve().parents[1]
    assets_dir = ios_dir / "PL5Analyzer" / "Assets.xcassets"
    icon_dir = assets_dir / "AppIcon.appiconset"
    launch_bg_dir = assets_dir / "LaunchBg.colorset"
    icon_dir.mkdir(parents=True, exist_ok=True)
    launch_bg_dir.mkdir(parents=True, exist_ok=True)

    (assets_dir / "Contents.json").write_text(
        json.dumps({"info": {"author": "xcode", "version": 1}}, indent=2) + "\n",
        encoding="utf-8",
    )

    png_bytes = render_icon_png(SIZE)
    (icon_dir / "AppIcon-1024.png").write_bytes(png_bytes)

    icon_contents = {
        "images": [
            {
                "filename": "AppIcon-1024.png",
                "idiom": "universal",
                "platform": "ios",
                "size": "1024x1024",
            }
        ],
        "info": {"author": "xcode", "version": 1},
    }
    (icon_dir / "Contents.json").write_text(
        json.dumps(icon_contents, indent=2) + "\n",
        encoding="utf-8",
    )

    launch_bg_contents = {
        "colors": [
            {
                "color": {
                    "color-space": "srgb",
                    "components": {
                        "alpha": "1.000",
                        "blue": "0x1A",
                        "green": "0x0D",
                        "red": "0x07",
                    },
                },
                "idiom": "universal",
            }
        ],
        "info": {"author": "xcode", "version": 1},
    }
    (launch_bg_dir / "Contents.json").write_text(
        json.dumps(launch_bg_contents, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Generated AppIcon-1024.png ({len(png_bytes)} bytes) and LaunchBg colorset")


if __name__ == "__main__":
    main()
