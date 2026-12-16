"""Step 1B Lab: Hue-Channel First Palette Discovery (+ Tone-Step Split).

Separates low-chroma neutrals (ink/white/gray) from chromatic pixels, discovers
core Hue families in 1D circular Hue space, then optionally splits each Hue
family into cel-shading tone steps (shadow / base / highlight).

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/step1_hue_lab.py test_library/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import html
from pathlib import Path

import cv2
import numpy as np


@dataclass
class HueConfig:
    chroma_thresh: float = 12.0       # Lab chroma below this is treated as neutral (black/gray/white)
    hue_merge_deg: float = 16.0       # Merge hue seeds closer than this (degrees)
    hue_dev_deg: float = 18.0         # Max allowed hue deviation (degrees)
    hue_target_cov: float = 0.96      # Coverage target on flat chromatic pixels
    tone_merge_de: float = 14.0       # Merge tone steps within a hue family if closer than this ΔE
    neutral_merge_dl: float = 18.0    # Merge neutral lightness steps closer than this ΔL
    max_hues: int = 16
    rng_seed: int = 42


def bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    reshaped = False
    orig_shape = lab_std.shape
    if lab_std.ndim == 2:
        arr = lab_std[:, None, :]
        reshaped = True
    else:
        arr = lab_std
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(orig_shape) if reshaped else rgb


def circular_hue_dist(h1_deg: np.ndarray, h2_deg: np.ndarray) -> np.ndarray:
    d = np.abs(h1_deg - h2_deg) % 360.0
    return np.minimum(d, 360.0 - d)


def circular_hue_mean(hues_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    rad = np.radians(hues_deg)
    if weights is None:
        s = float(np.mean(np.sin(rad)))
        c = float(np.mean(np.cos(rad)))
    else:
        w = weights / max(float(np.sum(weights)), 1e-6)
        s = float(np.sum(w * np.sin(rad)))
        c = float(np.sum(w * np.cos(rad)))
    return float(np.degrees(np.arctan2(s, c)) % 360.0)


def merge_hues(hues_deg: np.ndarray, merge_deg: float, weights: np.ndarray | None = None) -> np.ndarray:
    if len(hues_deg) <= 1:
        return hues_deg.copy()
    pts = hues_deg.astype(np.float32).copy()
    w = np.ones(len(pts), dtype=np.float32) if weights is None else weights.astype(np.float32).copy()

    while len(pts) > 1:
        dist = circular_hue_dist(pts[:, None], pts[None, :])
        np.fill_diagonal(dist, np.inf)
        min_idx = int(np.argmin(dist))
        i, j = divmod(min_idx, len(pts))
        if dist[i, j] > merge_deg:
            break
        merged = circular_hue_mean(np.array([pts[i], pts[j]]), np.array([w[i], w[j]]))
        keep = [k for k in range(len(pts)) if k not in (i, j)]
        pts = np.append(pts[keep], merged) if keep else np.array([merged], dtype=np.float32)
        w = np.append(w[keep], w[i] + w[j]) if keep else np.array([w[i] + w[j]], dtype=np.float32)
    return pts


def discover_hue_families(
    flat_hue: np.ndarray,
    flat_chroma: np.ndarray,
    flat_mask: np.ndarray,
    cfg: HueConfig,
) -> tuple[np.ndarray, list[dict]]:
    """Seed -> Merge -> Slide -> Outlier-Resample in 1D circular Hue space."""
    rng = np.random.default_rng(cfg.rng_seed)
    chrom_idx = np.flatnonzero(flat_mask)
    if len(chrom_idx) == 0:
        return np.array([], dtype=np.float32), []

    # Sample up to 80k chromatic pixels for fast sliding
    sub_n = min(len(chrom_idx), 80_000)
    sub_idx = rng.choice(chrom_idx, size=sub_n, replace=False) if len(chrom_idx) > sub_n else chrom_idx
    sub_h = flat_hue[sub_idx]
    sub_w = flat_chroma[sub_idx]  # Weight by chroma so vivid flat regions pull stronger than muddy edges

    seed_idx = rng.choice(sub_idx, size=min(24, len(sub_idx)), replace=False)
    hues = merge_hues(flat_hue[seed_idx], cfg.hue_merge_deg)

    history: list[dict] = []
    for rnd in range(1, 10):
        # Slide in circular hue space
        for _ in range(8):
            d = circular_hue_dist(sub_h[:, None], hues[None, :])
            assign = np.argmin(d, axis=1)
            new_h, new_w = [], []
            for k in range(len(hues)):
                sel = assign == k
                if np.any(sel):
                    new_h.append(circular_hue_mean(sub_h[sel], sub_w[sel]))
                    new_w.append(float(np.sum(sub_w[sel])))
            if not new_h:
                break
            hues = merge_hues(np.array(new_h, dtype=np.float32), cfg.hue_merge_deg, np.array(new_w, dtype=np.float32))

        # Evaluate on all chromatic flat pixels
        d_all = circular_hue_dist(flat_hue[chrom_idx, None], hues[None, :])
        min_d = np.min(d_all, axis=1)
        outliers = min_d > cfg.hue_dev_deg
        cov = 1.0 - float(np.mean(outliers))
        history.append(
            {
                "round": rnd,
                "hues": len(hues),
                "coverage": cov,
                "mean_deg": float(np.mean(min_d)),
                "p95_deg": float(np.percentile(min_d, 95)),
                "outliers": int(np.count_nonzero(outliers)),
            }
        )
        if cov >= cfg.hue_target_cov or len(hues) >= cfg.max_hues:
            break

        out_pool = chrom_idx[outliers]
        if len(out_pool) == 0:
            break
        budget = min(6, cfg.max_hues - len(hues), len(out_pool))
        if budget <= 0:
            break
        picked = rng.choice(out_pool, size=budget, replace=False)
        hues = merge_hues(np.append(hues, flat_hue[picked]), cfg.hue_merge_deg)

    return hues, history


def _merge_1d_or_3d(pts: np.ndarray, weights: np.ndarray, thresh: float) -> np.ndarray:
    pts = pts.astype(np.float32).copy()
    w = weights.astype(np.float32).copy()
    while len(pts) > 1:
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        i, j = divmod(int(np.argmin(dist)), len(pts))
        if dist[i, j] > thresh:
            break
        wi, wj = max(w[i], 1e-6), max(w[j], 1e-6)
        merged = (pts[i] * wi + pts[j] * wj) / (wi + wj)
        keep = [k for k in range(len(pts)) if k not in (i, j)]
        pts = np.vstack([pts[keep], merged[None, :]]) if keep else merged[None, :]
        w = np.append(w[keep], wi + wj) if keep else np.array([wi + wj], dtype=np.float32)
    return pts


def split_tones_for_bucket(bucket_lab: np.ndarray, merge_thresh: float, max_tones: int = 4) -> np.ndarray:
    """Find 1..max_tones representative cel-shading tones inside a single Hue (or Neutral) bucket."""
    if len(bucket_lab) == 0:
        return np.empty((0, 3), dtype=np.float32)
    # Quantile seeds along Lightness L so shadow / mid / highlight are all represented
    ls = bucket_lab[:, 0]
    qs = np.linspace(5, 95, max_tones)
    seeds = []
    for q in qs:
        target_l = np.percentile(ls, q)
        nearest = int(np.argmin(np.abs(ls - target_l)))
        seeds.append(bucket_lab[nearest])
    pts = np.array(seeds, dtype=np.float32)
    pts = _merge_1d_or_3d(pts, np.ones(len(pts), dtype=np.float32), merge_thresh)

    # Subsample for fast K-means slide
    sub = bucket_lab
    if len(sub) > 30_000:
        rng = np.random.default_rng(7)
        sub = sub[rng.choice(len(sub), size=30_000, replace=False)]

    for _ in range(6):
        d = np.linalg.norm(sub[:, None, :] - pts[None, :, :], axis=-1)
        assign = np.argmin(d, axis=1)
        new_pts, new_w = [], []
        for k in range(len(pts)):
            sel = assign == k
            if np.any(sel):
                new_pts.append(sub[sel].mean(axis=0))
                new_w.append(float(np.count_nonzero(sel)))
        if not new_pts:
            break
        pts = _merge_1d_or_3d(np.array(new_pts, dtype=np.float32), np.array(new_w, dtype=np.float32), merge_thresh)
    return pts


def run_hue_lab(image_bgr: np.ndarray, cfg: HueConfig) -> dict:
    img_lab = bgr_to_lab_std(image_bgr)
    h, w = img_lab.shape[:2]
    flat_lab = img_lab.reshape(-1, 3)

    # Suppress 1px AA edge pixels when discovering hues/tones by checking local gradient
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy).ravel()
    is_flat = grad < np.percentile(grad, 80)

    a, b = flat_lab[:, 1], flat_lab[:, 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360.0

    is_chrom = chroma >= cfg.chroma_thresh
    hues, hue_history = discover_hue_families(hue, chroma, is_chrom & is_flat, cfg)

    # Assign every chromatic pixel to its nearest Hue family
    d_hue = circular_hue_dist(hue[:, None], hues[None, :])
    hue_idx = np.argmin(d_hue, axis=1)
    hue_err = d_hue[np.arange(len(hue)), hue_idx]

    # Build Hue-only visualization: each Hue family gets its mean Lab color
    hue_family_labs = []
    hue_family_counts = []
    hue_only_rgb = np.zeros((len(flat_lab), 3), dtype=np.uint8)
    for k in range(len(hues)):
        sel = is_chrom & (hue_idx == k)
        cnt = int(np.count_nonzero(sel))
        hue_family_counts.append(cnt)
        mean_lab = flat_lab[sel].mean(axis=0) if cnt > 0 else np.array([50.0, 0.0, 0.0], dtype=np.float32)
        hue_family_labs.append(mean_lab)
        hue_only_rgb[sel] = lab_std_to_rgb_u8(mean_lab[None, :])[0]

    # Neutral bucket for Hue-only vis
    neut_sel = ~is_chrom
    neut_mean = flat_lab[neut_sel].mean(axis=0) if np.any(neut_sel) else np.array([20.0, 0.0, 0.0], dtype=np.float32)
    hue_only_rgb[neut_sel] = lab_std_to_rgb_u8(neut_mean[None, :])[0]

    # Now split each Hue family + Neutrals into cel-shading tone steps (on flat pixels)
    tone_palette_labs = []
    tone_groups = []  # track which family each tone belongs to
    neut_tones = split_tones_for_bucket(flat_lab[neut_sel & is_flat], cfg.neutral_merge_dl, max_tones=4)
    for t in neut_tones:
        tone_palette_labs.append(t)
        tone_groups.append("Neutral")

    for k in range(len(hues)):
        sel = is_chrom & is_flat & (hue_idx == k)
        if not np.any(sel):
            sel = is_chrom & (hue_idx == k)
        tones = split_tones_for_bucket(flat_lab[sel], cfg.tone_merge_de, max_tones=4)
        for t in tones:
            tone_palette_labs.append(t)
            tone_groups.append(f"Hue {k+1} ({hues[k]:.0f}°)")

    tone_palette = np.array(tone_palette_labs, dtype=np.float32)

    # Map every pixel to its nearest Hue+Tone color
    n = len(flat_lab)
    best_tone = np.empty(n, dtype=np.int32)
    best_de = np.empty(n, dtype=np.float32)
    for s in range(0, n, 200_000):
        e = min(n, s + 200_000)
        d = np.linalg.norm(flat_lab[s:e, None, :] - tone_palette[None, :, :], axis=-1)
        idx = np.argmin(d, axis=1)
        best_tone[s:e] = idx
        best_de[s:e] = d[np.arange(e - s), idx]

    tone_rgb = lab_std_to_rgb_u8(tone_palette)
    mapped_tone_rgb = tone_rgb[best_tone].reshape(h, w, 3)

    return {
        "width": w,
        "height": h,
        "hues": hues,
        "hue_history": hue_history,
        "hue_family_labs": np.array(hue_family_labs, dtype=np.float32),
        "hue_family_counts": hue_family_counts,
        "neutral_count": int(np.count_nonzero(neut_sel)),
        "hue_only_rgb": hue_only_rgb.reshape(h, w, 3),
        "hue_err_chrom": hue_err[is_chrom],
        "tone_palette_rgb": tone_rgb,
        "tone_groups": tone_groups,
        "tone_counts": np.bincount(best_tone, minlength=len(tone_palette)),
        "mapped_tone_rgb": mapped_tone_rgb,
        "tone_de": best_de.reshape(h, w),
    }


def save_outputs(image_bgr: np.ndarray, res: dict, cfg: HueConfig, out_dir: Path, image_name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = res["height"], res["width"]

    hue_bgr = cv2.cvtColor(res["hue_only_rgb"], cv2.COLOR_RGB2BGR)
    tone_bgr = cv2.cvtColor(res["mapped_tone_rgb"], cv2.COLOR_RGB2BGR)

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_hue = cv2.resize(hue_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_tone = cv2.resize(tone_bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    preview_path = out_dir / "step1_hue_preview.png"
    cv2.imwrite(str(preview_path), np.hstack([p_orig, p_hue, p_tone]))
    cv2.imwrite(str(out_dir / "hue_panel_orig.png"), p_orig)
    cv2.imwrite(str(out_dir / "hue_panel_pure.png"), p_hue)
    cv2.imwrite(str(out_dir / "hue_panel_tones.png"), p_tone)

    total_pix = w * h
    de_flat = res["tone_de"].ravel()
    cov_10 = float(np.mean(de_flat <= 10.0)) * 100.0
    cov_12 = float(np.mean(de_flat <= 12.0)) * 100.0

    hue_chips = []
    hue_rgbs = lab_std_to_rgb_u8(res["hue_family_labs"]) if len(res["hues"]) else np.empty((0, 3), dtype=np.uint8)
    for i, (deg, rgb, cnt) in enumerate(zip(res["hues"], hue_rgbs, res["hue_family_counts"])):
        hx = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
        pct = 100.0 * cnt / total_pix
        hue_chips.append(
            f'<div class="swatch"><div class="chip" style="background:{hx}"></div>'
            f'<div class="meta"><b>Hue {i+1}: {deg:.0f}° ({hx})</b><span>{pct:.1f}% of image</span></div></div>'
        )
    neut_pct = 100.0 * res["neutral_count"] / total_pix
    hue_chips.append(
        f'<div class="swatch"><div class="chip" style="background:#555"></div>'
        f'<div class="meta"><b>Neutrals (C &lt; {cfg.chroma_thresh:.0f})</b><span>{neut_pct:.1f}% of image</span></div></div>'
    )

    tone_chips = []
    order = np.argsort(-res["tone_counts"])
    for idx in order:
        cnt = int(res["tone_counts"][idx])
        if cnt == 0:
            continue
        rgb = res["tone_palette_rgb"][idx]
        hx = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
        pct = 100.0 * cnt / total_pix
        tone_chips.append(
            f'<div class="swatch"><div class="chip" style="background:{hx}"></div>'
            f'<div class="meta"><b>{hx}</b><span>{html.escape(res["tone_groups"][idx])} · {pct:.2f}%</span></div></div>'
        )

    report_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Step 1B Hue-First Lab — {html.escape(image_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#111318; color:#e6e9ef; margin:24px; }}
  h1, h2 {{ margin: 0 0 12px; font-weight: 600; }}
  .stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:12px 14px; }}
  .card .k {{ font-size:12px; color:#9aa3b2; }}
  .card .v {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .panels {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-bottom:24px; }}
  .panel {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:10px; }}
  .panel img {{ width:100%; height:auto; display:block; border-radius:4px; }}
  .panel .cap {{ font-size:13px; color:#b5bdcb; margin-top:8px; }}
  .swatches {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap:8px; margin-bottom:24px; }}
  .swatch {{ display:flex; align-items:center; gap:10px; background:#1a1d24; border:1px solid #2b303c; border-radius:6px; padding:8px; }}
  .chip {{ width:28px; height:28px; border-radius:4px; border:1px solid rgba(255,255,255,0.2); flex-shrink:0; }}
  .meta {{ display:flex; flex-direction:column; font-size:12px; }}
  .meta span {{ color:#9aa3b2; }}
</style>
</head>
<body>
  <h1>Step 1B: Hue-First Palette — {html.escape(image_name)}</h1>
  <div class="stats">
    <div class="card"><div class="k">Core Hue Families</div><div class="v">{len(res["hues"])} (+ Neutral)</div></div>
    <div class="card"><div class="k">Total Tone Colors</div><div class="v">{len(tone_chips)}</div></div>
    <div class="card"><div class="k">Coverage (&Delta;E &le; 10)</div><div class="v">{cov_10:.2f}%</div></div>
    <div class="card"><div class="k">Coverage (&Delta;E &le; 12)</div><div class="v">{cov_12:.2f}%</div></div>
    <div class="card"><div class="k">Mean &Delta;E</div><div class="v">{float(np.mean(de_flat)):.2f}</div></div>
    <div class="card"><div class="k">95th Pct &Delta;E</div><div class="v">{float(np.percentile(de_flat, 95)):.2f}</div></div>
  </div>
  <div class="panels">
    <div class="panel"><img src="hue_panel_orig.png"><div class="cap">Original ({w}x{h})</div></div>
    <div class="panel"><img src="hue_panel_pure.png"><div class="cap">Pure Hue-Only ({len(res["hues"])} hues + neutral)</div></div>
    <div class="panel"><img src="hue_panel_tones.png"><div class="cap">Hue + Tone Split ({len(tone_chips)} colors)</div></div>
  </div>
  <h2>Discovered Hue Families ({len(res["hues"])} + Neutral)</h2>
  <div class="swatches">{"".join(hue_chips)}</div>
  <h2>Final Hue + Tone Palette ({len(tone_chips)} colors)</h2>
  <div class="swatches">{"".join(tone_chips)}</div>
</body>
</html>
"""
    report_path = out_dir / "step1_hue_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    return preview_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1B Hue-First Palette Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("scratch/raster_lab"))
    parser.add_argument("--chroma-thresh", type=float, default=12.0)
    parser.add_argument("--hue-merge", type=float, default=16.0)
    parser.add_argument("--hue-dev", type=float, default=18.0)
    parser.add_argument("--tone-merge", type=float, default=14.0)
    args = parser.parse_args()

    image_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")

    cfg = HueConfig(
        chroma_thresh=args.chroma_thresh,
        hue_merge_deg=args.hue_merge,
        hue_dev_deg=args.hue_dev,
        tone_merge_de=args.tone_merge,
    )
    res = run_hue_lab(image_bgr, cfg)
    preview_path, report_path = save_outputs(image_bgr, res, cfg, args.out_dir, args.image.name)

    de_flat = res["tone_de"].ravel()
    active_tones = int(np.count_nonzero(res["tone_counts"]))
    print(f"Hue families: {len(res['hues'])} (+ Neutral)")
    for row in res["hue_history"]:
        print(
            f"  Hue Round {row['round']:2d}: {row['hues']:2d} hues | "
            f"cov={row['coverage']*100:6.2f}% | mean_deg={row['mean_deg']:5.2f} | "
            f"p95_deg={row['p95_deg']:5.2f}"
        )
    print(
        f"Hue + Tone Split: {active_tones} colors | "
        f"cov(dE<=10)={np.mean(de_flat <= 10.0)*100:.2f}% | "
        f"cov(dE<=12)={np.mean(de_flat <= 12.0)*100:.2f}% | "
        f"mean_dE={np.mean(de_flat):.2f} | p95_dE={np.percentile(de_flat, 95):.2f}"
    )
    print(f"Preview PNG: {preview_path}")
    print(f"HTML Report: {report_path}")


if __name__ == "__main__":
    main()
