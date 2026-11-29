"""Computational String Art Vectorizer: 3x virtual pin ring with greedy Radon-like chord optimization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import sys
from typing import Literal

import cv2
import numpy as np

from svgder.curves import rgb_to_hex

_NATIVE_BIN = (
    Path(__file__).resolve().parents[2]
    / "native"
    / "stringart-rs"
    / "target"
    / "release"
    / ("stringart-rs.exe" if sys.platform == "win32" else "stringart-rs")
)

_CMYK_PALETTE = np.array(
    [
        [0.0, 183.0, 235.0],   # Cyan (#00b7eb)
        [255.0, 0.0, 144.0],   # Magenta (#ff0090)
        [255.0, 239.0, 0.0],   # Yellow (#ffef00)
        [17.0, 17.0, 17.0],    # Key/Black (#111111)
    ],
    dtype=np.float32,
)


@dataclass
class StringArtOptions:
    lines: int = 1200
    pins: int = 360
    ring_scale: float = 3.0
    color_mode: Literal["color", "mono", "cmyk"] = "color"
    crop: Literal["rect", "circle"] = "rect"
    line_opacity: float = 0.30
    stroke_width: float = 1.0
    work_size: int = 240
    candidates_per_step: int = 1024
    seed: int = 42
    use_native: bool = True


def _build_chord_pool(
    ww: int,
    wh: int,
    pins: int,
    ring_scale: float,
    crop: Literal["rect", "circle"],
    rng: np.random.Generator,
    max_pool: int = 8000,
    samples_per_chord: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate outer-ring pin pairs, clip chords to the inner crop, and precompute pixel sample indices."""
    cx = ww * 0.5
    cy = wh * 0.5
    radius = (math.hypot(ww, wh) * 0.5) * max(1.0, float(ring_scale))

    angles = np.linspace(0.0, 2.0 * math.pi, pins, endpoint=False, dtype=np.float64)
    px = cx + radius * np.cos(angles)
    py = cy + radius * np.sin(angles)

    i_idx, j_idx = np.triu_indices(pins, k=1)
    x0 = px[i_idx]
    y0 = py[i_idx]
    dx = px[j_idx] - x0
    dy = py[j_idx] - y0

    t0 = np.zeros_like(dx)
    t1 = np.ones_like(dx)
    alive = np.ones(len(dx), dtype=bool)

    # Vectorized Liang-Barsky clipping against [0, ww - 1] x [0, wh - 1]
    max_x = float(ww - 1)
    max_y = float(wh - 1)
    for p, q in (
        (-dx, x0),
        (dx, max_x - x0),
        (-dy, y0),
        (dy, max_y - y0),
    ):
        parallel = np.abs(p) < 1e-12
        alive &= ~(parallel & (q < 0.0))

        neg = (~parallel) & (p < 0.0)
        pos = (~parallel) & (p > 0.0)
        r_neg = np.zeros_like(t0)
        r_pos = np.ones_like(t1)
        r_neg[neg] = q[neg] / p[neg]
        r_pos[pos] = q[pos] / p[pos]

        t0 = np.where(neg, np.maximum(t0, r_neg), t0)
        t1 = np.where(pos, np.minimum(t1, r_pos), t1)

    if crop == "circle":
        r_crop = min(ww, wh) * 0.5 - 0.5
        fx = x0 - cx
        fy = y0 - cy
        a = dx * dx + dy * dy
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - r_crop * r_crop
        disc = b * b - 4.0 * a * c
        hit = (disc > 0.0) & (a > 1e-9)
        alive &= hit

        sqrt_disc = np.zeros_like(disc)
        sqrt_disc[hit] = np.sqrt(disc[hit])
        safe_a = np.where(hit, 2.0 * a, 1.0)
        tc0 = (-b - sqrt_disc) / safe_a
        tc1 = (-b + sqrt_disc) / safe_a
        t0 = np.where(hit, np.maximum(t0, tc0), t0)
        t1 = np.where(hit, np.minimum(t1, tc1), t1)

    cx1 = x0 + t0 * dx
    cy1 = y0 + t0 * dy
    cx2 = x0 + t1 * dx
    cy2 = y0 + t1 * dy
    lengths = np.hypot(cx2 - cx1, cy2 - cy1)

    valid = alive & (t0 < t1) & (lengths >= 4.0)
    cx1 = cx1[valid].astype(np.float32)
    cy1 = cy1[valid].astype(np.float32)
    cx2 = cx2[valid].astype(np.float32)
    cy2 = cy2[valid].astype(np.float32)
    lengths = lengths[valid].astype(np.float32)

    m = len(lengths)
    if m > max_pool:
        keep = rng.choice(m, size=max_pool, replace=False)
        cx1 = cx1[keep]
        cy1 = cy1[keep]
        cx2 = cx2[keep]
        cy2 = cy2[keep]
        lengths = lengths[keep]
        m = max_pool

    if m == 0:
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_i = np.zeros((0, samples_per_chord), dtype=np.int32)
        return empty_f, empty_f, empty_f, empty_f, empty_f, empty_i

    ts = np.linspace(0.0, 1.0, samples_per_chord, dtype=np.float32)[None, :]
    xs = np.clip(np.rint(cx1[:, None] + ts * (cx2 - cx1)[:, None]).astype(np.int32), 0, ww - 1)
    ys = np.clip(np.rint(cy1[:, None] + ts * (cy2 - cy1)[:, None]).astype(np.int32), 0, wh - 1)
    chord_idx = ys * ww + xs
    return cx1, cy1, cx2, cy2, lengths, chord_idx


def _solve_rust(
    small_rgb_u8: np.ndarray,
    ww: int,
    wh: int,
    opts: StringArtOptions,
    alpha: float,
) -> tuple[str, float, list[tuple[float, float, float, float, str]]]:
    """Run the compiled Rust sidecar solver and parse its chosen chords."""
    args = [
        str(_NATIVE_BIN),
        str(ww),
        str(wh),
        str(max(0, opts.lines)),
        str(max(12, opts.pins)),
        str(opts.ring_scale),
        opts.color_mode,
        opts.crop,
        f"{alpha:.6f}",
        str(max(0, opts.candidates_per_step)),
        str(opts.seed),
    ]
    proc = subprocess.run(
        args,
        input=np.ascontiguousarray(small_rgb_u8, dtype=np.uint8).tobytes(),
        capture_output=True,
        check=True,
    )
    out_lines = proc.stdout.decode("utf-8").splitlines()
    if not out_lines or not out_lines[0].startswith("META "):
        raise RuntimeError("Unexpected output from stringart-rs")

    meta_parts = out_lines[0].split()
    bg_hex = rgb_to_hex((int(meta_parts[1]), int(meta_parts[2]), int(meta_parts[3])))
    rmse = float(meta_parts[4])

    chosen_lines: list[tuple[float, float, float, float, str]] = []
    for line in out_lines[1:]:
        if not line:
            continue
        p = line.split()
        chosen_lines.append(
            (
                float(p[0]),
                float(p[1]),
                float(p[2]),
                float(p[3]),
                rgb_to_hex((int(p[4]), int(p[5]), int(p[6]))),
            )
        )
    return bg_hex, rmse, chosen_lines


def _solve_numpy(
    target: np.ndarray,
    ww: int,
    wh: int,
    opts: StringArtOptions,
    alpha: float,
) -> tuple[str, float, list[tuple[float, float, float, float, str]]]:
    """Pure-NumPy greedy solver fallback."""
    if opts.color_mode == "color":
        border = np.concatenate(
            [target[0, :, :], target[-1, :, :], target[:, 0, :], target[:, -1, :]],
            axis=0,
        )
        bg_rgb = np.median(border, axis=0).astype(np.float32)
        bg_hex = rgb_to_hex(np.rint(bg_rgb).astype(int))
        canvas = np.broadcast_to(bg_rgb, (wh, ww, 3)).copy()
    else:
        bg_hex = "#ffffff"
        canvas = np.full((wh, ww, 3), 255.0, dtype=np.float32)

    target_flat = target.reshape(-1, 3)
    canvas_flat = canvas.reshape(-1, 3)

    rng = np.random.default_rng(opts.seed)
    samples_per_chord = 64
    cx1, cy1, cx2, cy2, chord_len, chord_idx = _build_chord_pool(
        ww=ww,
        wh=wh,
        pins=max(12, opts.pins),
        ring_scale=opts.ring_scale,
        crop=opts.crop,
        rng=rng,
        max_pool=6000,
        samples_per_chord=samples_per_chord,
    )

    m = len(chord_len)
    alpha2 = alpha * alpha
    batch = m if opts.candidates_per_step <= 0 else min(max(16, opts.candidates_per_step), m)
    replace_sample = batch >= m

    chosen_lines: list[tuple[float, float, float, float, str]] = []
    if m > 0:
        for _ in range(max(0, opts.lines)):
            cand = np.arange(m) if batch >= m else rng.choice(m, size=batch, replace=replace_sample)
            idx = chord_idx[cand]
            T = target_flat[idx]
            A = canvas_flat[idx]
            R = T - A
            weights = chord_len[cand] / float(samples_per_chord)

            if opts.color_mode == "color":
                colors = np.clip(np.mean(A + R / alpha, axis=1), 0.0, 255.0)
                diff = colors[:, None, :] - A
                gains = np.sum(2.0 * alpha * R * diff - alpha2 * (diff * diff), axis=(1, 2)) * weights
                best_pos = int(np.argmax(gains))
                best_gain = float(gains[best_pos])
                best_color = colors[best_pos]
            elif opts.color_mode == "mono":
                diff = -A
                gains = np.sum(2.0 * alpha * R * diff - alpha2 * (diff * diff), axis=(1, 2)) * weights
                best_pos = int(np.argmax(gains))
                best_gain = float(gains[best_pos])
                best_color = np.zeros(3, dtype=np.float32)
            else:  # "cmyk"
                diff = _CMYK_PALETTE[:, None, None, :] - A[None, :, :, :]
                gains = (
                    np.sum(2.0 * alpha * R[None, :, :, :] * diff - alpha2 * (diff * diff), axis=(2, 3))
                    * weights[None, :]
                )
                flat_best = int(np.argmax(gains))
                c_idx, best_pos = divmod(flat_best, batch)
                best_gain = float(gains[c_idx, best_pos])
                best_color = _CMYK_PALETTE[c_idx]

            if best_gain <= 0.0:
                break

            pool_i = int(cand[best_pos])
            x1 = float(cx1[pool_i])
            y1 = float(cy1[pool_i])
            x2 = float(cx2[pool_i])
            y2 = float(cy2[pool_i])
            length = float(chord_len[pool_i])

            n_dense = max(2, int(math.ceil(length)))
            ts_d = np.linspace(0.0, 1.0, n_dense, dtype=np.float32)
            dxs = np.clip(np.rint(x1 + ts_d * (x2 - x1)).astype(np.int32), 0, ww - 1)
            dys = np.clip(np.rint(y1 + ts_d * (y2 - y1)).astype(np.int32), 0, wh - 1)
            didx = np.unique(dys * ww + dxs)
            canvas_flat[didx] = (1.0 - alpha) * canvas_flat[didx] + alpha * best_color[None, :]

            hex_c = rgb_to_hex(np.rint(best_color).astype(int))
            chosen_lines.append((x1, y1, x2, y2, hex_c))

    rmse = float(np.sqrt(np.mean((target - canvas) ** 2)))
    return bg_hex, rmse, chosen_lines


def vectorize_stringart(
    image_bgr: np.ndarray,
    options: StringArtOptions | None = None,
) -> tuple[str, dict]:
    """Reconstruct an image using straight chords stretched across a scaled virtual pin circle."""
    opts = options or StringArtOptions()
    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(1.0, opts.work_size / float(max(orig_w, orig_h)))
    ww = max(32, int(round(orig_w * scale)))
    wh = max(32, int(round(orig_h * scale)))

    small_bgr = cv2.resize(image_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    alpha = float(np.clip(opts.line_opacity, 0.02, 1.0))

    backend = "numpy"
    if opts.use_native and _NATIVE_BIN.exists():
        try:
            bg_hex, rmse, chosen_lines = _solve_rust(small_rgb, ww, wh, opts, alpha)
            backend = "rust"
        except (OSError, subprocess.SubprocessError, RuntimeError):
            bg_hex, rmse, chosen_lines = _solve_numpy(small_rgb.astype(np.float32), ww, wh, opts, alpha)
    else:
        bg_hex, rmse, chosen_lines = _solve_numpy(small_rgb.astype(np.float32), ww, wh, opts, alpha)

    inv_sx = orig_w / float(max(1, ww - 1))
    inv_sy = orig_h / float(max(1, wh - 1))
    effective_stroke_width = opts.stroke_width * (max(orig_w, orig_h) / float(max(ww, wh)))

    if opts.crop == "circle":
        r_out = min(orig_w, orig_h) * 0.5
        clip_shape = f'<circle cx="{orig_w * 0.5:.1f}" cy="{orig_h * 0.5:.1f}" r="{r_out:.1f}"/>'
        bg_shape = f'  <circle cx="{orig_w * 0.5:.1f}" cy="{orig_h * 0.5:.1f}" r="{r_out:.1f}" fill="{bg_hex}"/>'
    else:
        clip_shape = f'<rect x="0" y="0" width="{orig_w}" height="{orig_h}"/>'
        bg_shape = f'  <rect width="100%" height="100%" fill="{bg_hex}"/>'

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" width="{orig_w}" height="{orig_h}">',
        f"  <!-- Generated by SVGder (StringArt engine: {len(chosen_lines)} lines, {opts.ring_scale:.1f}x ring, {opts.color_mode}, RMSE={rmse:.2f}) -->",
        "  <defs>",
        f'    <clipPath id="sa-clip">{clip_shape}</clipPath>',
        "  </defs>",
        bg_shape,
        f'  <g clip-path="url(#sa-clip)" stroke-linecap="round" stroke-width="{effective_stroke_width:.2f}" stroke-opacity="{alpha:.3f}">',
    ]

    for x1, y1, x2, y2, hex_c in chosen_lines:
        ox1 = x1 * inv_sx
        oy1 = y1 * inv_sy
        ox2 = x2 * inv_sx
        oy2 = y2 * inv_sy
        svg_lines.append(
            f'    <line x1="{ox1:.1f}" y1="{oy1:.1f}" x2="{ox2:.1f}" y2="{oy2:.1f}" stroke="{hex_c}"/>'
        )

    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    stats = {
        "engine": "stringart",
        "backend": backend,
        "width": orig_w,
        "height": orig_h,
        "lines": len(chosen_lines),
        "pins": opts.pins,
        "ring_scale": opts.ring_scale,
        "color_mode": opts.color_mode,
        "crop": opts.crop,
        "rmse": round(rmse, 2),
    }
    return "\n".join(svg_lines), stats
