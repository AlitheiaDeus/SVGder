"""Visualize an image's pixel distribution on a 2D Color Wheel + 1D Hue & Lightness histograms.

Run:
    .venv\\Scripts\\python.exe research/celmite_lab/color_wheel.py test_library/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def render_color_wheel_report(image_bgr: np.ndarray, out_path: Path, chroma_thresh: float = 12.0) -> None:
    lab = bgr_to_lab_std(image_bgr).reshape(-1, 3)
    rgb = image_bgr[..., ::-1].reshape(-1, 3)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360.0

    # --- Panel 1: 2D (a, b) Color Wheel (720x720) ---
    S = 720
    cx = cy = S // 2
    max_ab = 115.0  # Lab a/b range
    scale = (S * 0.44) / max_ab

    wheel = np.full((S, S, 3), 18, dtype=np.uint8)  # dark background #121212
    # Polar grid: chroma rings + 30-degree spokes
    for r_lab in (20, 40, 60, 80, 100):
        rad = int(round(r_lab * scale))
        col = (60, 65, 78) if r_lab != int(chroma_thresh) else (90, 90, 130)
        cv2.circle(wheel, (cx, cy), rad, col, 1, cv2.LINE_AA)
    cv2.circle(wheel, (cx, cy), int(round(chroma_thresh * scale)), (110, 110, 150), 1, cv2.LINE_AA)

    for deg in range(0, 360, 30):
        rad_ang = np.radians(deg)
        x1 = int(round(cx + np.cos(rad_ang) * max_ab * scale))
        y1 = int(round(cy - np.sin(rad_ang) * max_ab * scale))
        cv2.line(wheel, (cx, cy), (x1, y1), (40, 44, 54), 1, cv2.LINE_AA)
        lx = int(round(cx + np.cos(rad_ang) * (max_ab + 8) * scale)) - 14
        ly = int(round(cy - np.sin(rad_ang) * (max_ab + 8) * scale)) + 4
        cv2.putText(wheel, f"{deg}", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 138, 155), 1, cv2.LINE_AA)

    # Bin pixels onto wheel grid (quantize a, b to 1-pixel steps)
    px = np.clip(np.round(cx + a * scale).astype(np.int32), 0, S - 1)
    py = np.clip(np.round(cy - b * scale).astype(np.int32), 0, S - 1)
    lin_idx = py * S + px
    counts = np.bincount(lin_idx, minlength=S * S)

    # Weighted average RGB per occupied wheel pixel (in BGR for cv2)
    bgr_flat = image_bgr.reshape(-1, 3).astype(np.float32)
    sum_b = np.bincount(lin_idx, weights=bgr_flat[:, 0], minlength=S * S)
    sum_g = np.bincount(lin_idx, weights=bgr_flat[:, 1], minlength=S * S)
    sum_r = np.bincount(lin_idx, weights=bgr_flat[:, 2], minlength=S * S)

    occ = counts > 0
    occ_y, occ_x = np.divmod(np.flatnonzero(occ), S)
    occ_cnt = counts[occ].astype(np.float32)
    occ_bgr = np.stack([sum_b[occ], sum_g[occ], sum_r[occ]], axis=1) / occ_cnt[:, None]

    # Sort low-count to high-count so dense peaks render on top, and boost visibility with log-density
    order = np.argsort(occ_cnt)
    max_log = float(np.log1p(occ_cnt.max()))
    for idx in order:
        x_i, y_i = int(occ_x[idx]), int(occ_y[idx])
        c_i = float(occ_cnt[idx])
        alpha = 0.35 + 0.65 * (np.log1p(c_i) / max_log)
        col_bgr = tuple(int(np.clip(v * (0.45 + 0.55 * alpha), 0, 255)) for v in occ_bgr[idx])
        radius = 1 if c_i < 20 else (2 if c_i < 200 else 3)
        cv2.circle(wheel, (x_i, y_i), radius, col_bgr, -1, cv2.LINE_AA)

    cv2.putText(wheel, "2D Color Wheel (CIELAB a, b)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 234, 242), 2, cv2.LINE_AA)
    cv2.putText(wheel, f"Center ring = Neutral (C < {chroma_thresh:.0f})", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (155, 165, 185), 1, cv2.LINE_AA)

    # --- Panel 2 (Right Top): 1D Hue Histogram (0..360 deg, 72 bins of 5 deg) ---
    RW, RH = 720, 360
    hue_panel = np.full((RH, RW, 3), 22, dtype=np.uint8)
    is_chrom = chroma >= chroma_thresh
    chrom_hue = hue[is_chrom]
    chrom_bgr = bgr_flat[is_chrom]

    n_bins = 72
    bin_idx = np.clip((chrom_hue / 360.0 * n_bins).astype(np.int32), 0, n_bins - 1)
    h_counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float32)
    h_max = max(float(h_counts.max()), 1.0)

    pad_l, pad_r, pad_t, pad_b = 42, 20, 48, 42
    plot_w = RW - pad_l - pad_r
    plot_h = RH - pad_t - pad_b
    bar_w = plot_w / n_bins

    for b_i in range(n_bins):
        cnt = h_counts[b_i]
        if cnt <= 0:
            continue
        sel = bin_idx == b_i
        mean_bgr = chrom_bgr[sel].mean(axis=0)
        col = tuple(int(np.clip(v, 0, 255)) for v in mean_bgr)
        x0 = int(round(pad_l + b_i * bar_w))
        x1 = int(round(pad_l + (b_i + 1) * bar_w)) - 1
        bh = int(round((cnt / h_max) * plot_h))
        y1 = RH - pad_b
        y0 = y1 - max(bh, 2)
        cv2.rectangle(hue_panel, (x0, y0), (max(x0 + 1, x1), y1), col, -1)

    for deg in range(0, 361, 45):
        xp = int(round(pad_l + (deg / 360.0) * plot_w))
        cv2.line(hue_panel, (xp, pad_t), (xp, RH - pad_b), (48, 52, 64), 1)
        cv2.putText(hue_panel, f"{deg}", (xp - 10, RH - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 168, 185), 1, cv2.LINE_AA)

    chrom_pct = 100.0 * float(np.mean(is_chrom))
    cv2.putText(hue_panel, f"Hue Histogram (0-360 deg, Chromatic {chrom_pct:.1f}%)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 234, 242), 2, cv2.LINE_AA)

    # --- Panel 3 (Right Bottom): Neutral Lightness Histogram (L 0..100, 50 bins) ---
    neut_panel = np.full((RH, RW, 3), 22, dtype=np.uint8)
    is_neut = ~is_chrom
    neut_L = L[is_neut]
    l_bins = 50
    l_idx = np.clip((neut_L / 100.0 * l_bins).astype(np.int32), 0, l_bins - 1)
    l_counts = np.bincount(l_idx, minlength=l_bins).astype(np.float32)
    l_max = max(float(l_counts.max()), 1.0)
    l_bar_w = plot_w / l_bins

    for b_i in range(l_bins):
        cnt = l_counts[b_i]
        if cnt <= 0:
            continue
        gray_v = int(np.clip((b_i + 0.5) / l_bins * 255, 25, 255))
        x0 = int(round(pad_l + b_i * l_bar_w))
        x1 = int(round(pad_l + (b_i + 1) * l_bar_w)) - 1
        bh = int(round((cnt / l_max) * plot_h))
        y1 = RH - pad_b
        y0 = y1 - max(bh, 2)
        cv2.rectangle(neut_panel, (x0, y0), (max(x0 + 1, x1), y1), (gray_v, gray_v, gray_v), -1)

    for lv in range(0, 101, 20):
        xp = int(round(pad_l + (lv / 100.0) * plot_w))
        cv2.line(neut_panel, (xp, pad_t), (xp, RH - pad_b), (48, 52, 64), 1)
        cv2.putText(neut_panel, f"L={lv}", (xp - 14, RH - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 168, 185), 1, cv2.LINE_AA)

    neut_pct = 100.0 - chrom_pct
    cv2.putText(neut_panel, f"Neutrals Lightness (C < {chroma_thresh:.0f}, {neut_pct:.1f}% of image)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 234, 242), 2, cv2.LINE_AA)

    right_col = np.vstack([hue_panel, neut_panel])
    combined = np.hstack([wheel, right_col])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2D Color Wheel + Hue/Lightness histograms")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("research/celmite_lab/outputs/color_wheel.png"))
    parser.add_argument("--chroma-thresh", type=float, default=12.0)
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    render_color_wheel_report(img, args.out, chroma_thresh=args.chroma_thresh)
    print(f"Color wheel saved: {args.out}")


if __name__ == "__main__":
    main()
