"""Step 1 Lab: Seed -> Merge -> Slide -> Outlier-Resample Palette Discovery.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/step1_palette.py test_library/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import html
from pathlib import Path

from typing import Literal

import cv2
import numpy as np

from step1_hue_lab import HueConfig, run_hue_lab


@dataclass
class Step1Config:
    space: Literal["lab", "oklab"] = "oklab"
    method: Literal["seed", "shift"] = "shift"
    initial_seeds: int = 24
    resample_seeds: int = 8
    merge_delta_e: float = 9.5
    deviation_limit: float = 10.0
    target_coverage: float = 0.98
    slide_iters: int = 8
    max_rounds: int = 12
    max_colors: int = 64
    bin_size: float = 2.0
    bandwidth: float = 11.0
    min_cluster_frac: float = 0.0005
    denoise: bool = False
    flat_seed: bool = False
    rng_seed: int = 42


def bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 standard CIELAB (L in [0,100], a/b centered at 0)."""
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def bgr_to_oklab100(bgr_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 OKLab scaled by 100 (L in [0,100], a/b in ~[-40,40])."""
    srgb = bgr_u8[..., ::-1].astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, a, b_ok), axis=-1) * 100.0


def oklab100_to_rgb_u8(ok_100: np.ndarray) -> np.ndarray:
    """Convert float32 OKLab*100 (..., 3) to uint8 RGB."""
    ok = ok_100 / 100.0
    L, a, b = ok[..., 0], ok[..., 1], ok[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    lin = np.clip(np.stack((r, g, b_lin), axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def bgr_to_space(bgr_u8: np.ndarray, space: Literal["lab", "oklab"]) -> np.ndarray:
    return bgr_to_oklab100(bgr_u8) if space == "oklab" else bgr_to_lab_std(bgr_u8)


def space_to_rgb_u8(arr: np.ndarray, space: Literal["lab", "oklab"]) -> np.ndarray:
    return oklab100_to_rgb_u8(arr) if space == "oklab" else lab_std_to_rgb_u8(arr)


def lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    """Convert float32 standard CIELAB (..., 3) to uint8 RGB."""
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


def merge_palette(palette_lab: np.ndarray, merge_thresh: float, weights: np.ndarray | None = None) -> np.ndarray:
    """Greedily merge palette colors closer than `merge_thresh` in CIELAB."""
    if len(palette_lab) <= 1:
        return palette_lab.copy()
    pts = palette_lab.astype(np.float32).copy()
    w = np.ones(len(pts), dtype=np.float32) if weights is None else weights.astype(np.float32).copy()

    while len(pts) > 1:
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        min_idx = int(np.argmin(dist))
        i, j = divmod(min_idx, len(pts))
        if dist[i, j] > merge_thresh:
            break
        wi, wj = max(w[i], 1e-6), max(w[j], 1e-6)
        merged = (pts[i] * wi + pts[j] * wj) / (wi + wj)
        keep = [k for k in range(len(pts)) if k not in (i, j)]
        pts = np.vstack([pts[keep], merged[None, :]]) if keep else merged[None, :]
        w = np.append(w[keep], wi + wj) if keep else np.array([wi + wj], dtype=np.float32)
    return pts


def assign_pixels(flat_lab: np.ndarray, palette_lab: np.ndarray, chunk_size: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Assign each pixel to nearest palette color, returning (indices, delta_e)."""
    n = len(flat_lab)
    best_idx = np.empty(n, dtype=np.int32)
    best_dist = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        chunk = flat_lab[start:end]
        # (M, K, 3) -> (M, K)
        d = np.linalg.norm(chunk[:, None, :] - palette_lab[None, :, :], axis=-1)
        idx = np.argmin(d, axis=1)
        best_idx[start:end] = idx
        best_dist[start:end] = d[np.arange(end - start), idx]
    return best_idx, best_dist


def slide_palette(
    sample_lab: np.ndarray,
    palette_lab: np.ndarray,
    cfg: Step1Config,
) -> np.ndarray:
    """Slide palette colors toward the mean of their assigned pixels, merging if they collide."""
    pts = palette_lab.copy()
    for _ in range(cfg.slide_iters):
        idx, _ = assign_pixels(sample_lab, pts)
        counts = np.bincount(idx, minlength=len(pts)).astype(np.float32)
        new_pts = []
        new_weights = []
        for k in range(len(pts)):
            if counts[k] > 0:
                new_pts.append(sample_lab[idx == k].mean(axis=0))
                new_weights.append(counts[k])
        if not new_pts:
            break
        pts = np.array(new_pts, dtype=np.float32)
        w = np.array(new_weights, dtype=np.float32)
        pts = merge_palette(pts, cfg.merge_delta_e, weights=w)
    return pts


def discover_palette_shift(image_bgr: np.ndarray, cfg: Step1Config) -> dict:
    """Full-image histogram mode-seeking (order-independent gravity toward dense color peaks)."""
    work_bgr = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=24, sigmaSpace=5) if cfg.denoise else image_bgr
    img_lab = bgr_to_space(work_bgr, cfg.space)
    h, w = img_lab.shape[:2]
    flat_lab = img_lab.reshape(-1, 3)
    n_pix = len(flat_lab)

    if cfg.flat_seed:
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy).ravel()
        pool_lab = flat_lab[grad < np.percentile(grad, 78)]
    else:
        pool_lab = flat_lab

    # Bin ALL pool pixels into a coarse 3D Lab grid so every color in the image is represented
    q = np.round(pool_lab / cfg.bin_size).astype(np.int32)
    uniq_q, inv, bin_counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    # Use actual mean Lab of pixels in each bin
    bin_labs = np.zeros((len(uniq_q), 3), dtype=np.float32)
    np.add.at(bin_labs, inv, pool_lab)
    bin_labs /= bin_counts[:, None]
    weights = bin_counts.astype(np.float32)

    # Mode-seeking: each bin gravitates toward the density-weighted center of nearby bins
    pts = bin_labs.copy()
    history: list[dict] = []
    bw = cfg.bandwidth
    for it in range(1, cfg.slide_iters + 1):
        # Chunked pairwise distance in case there are many bins
        new_pts = np.empty_like(pts)
        m = len(pts)
        for s in range(0, m, 512):
            e = min(m, s + 512)
            d = np.linalg.norm(pts[s:e, None, :] - bin_labs[None, :, :], axis=-1)
            # Gaussian kernel weighted by pixel count in each bin
            k_w = np.exp(-0.5 * (d / bw) ** 2) * weights[None, :]
            w_sum = np.maximum(k_w.sum(axis=1, keepdims=True), 1e-6)
            new_pts[s:e] = (k_w @ bin_labs) / w_sum
        shift = float(np.max(np.linalg.norm(new_pts - pts, axis=1)))
        pts = new_pts
        if shift < 0.15:
            break

    # Collapse bins that converged to the same peak (order-independent: sort by weight descending first)
    peak_order = np.argsort(-weights)
    peaks: list[np.ndarray] = []
    peak_w: list[float] = []
    for idx in peak_order:
        p = pts[idx]
        w_i = float(weights[idx])
        if not peaks:
            peaks.append(p)
            peak_w.append(w_i)
            continue
        dists = np.linalg.norm(np.array(peaks) - p[None, :], axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] <= cfg.merge_delta_e:
            tot = peak_w[nearest] + w_i
            peaks[nearest] = (peaks[nearest] * peak_w[nearest] + p * w_i) / tot
            peak_w[nearest] = tot
        else:
            peaks.append(p)
            peak_w.append(w_i)

    palette = np.array(peaks, dtype=np.float32)
    p_weights = np.array(peak_w, dtype=np.float32)
    # Drop ultra-tiny speck peaks (< min_cluster_frac of pool) if we have plenty of colors
    min_w = max(20.0, len(pool_lab) * cfg.min_cluster_frac)
    keep = p_weights >= min_w
    if np.any(keep):
        palette = palette[keep]
    if len(palette) > cfg.max_colors:
        palette = palette[: cfg.max_colors]

    best_idx, best_dist = assign_pixels(flat_lab, palette)
    counts = np.bincount(best_idx, minlength=len(palette))
    order = np.argsort(-counts)
    palette = palette[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    best_idx = inv_order[best_idx]
    counts = counts[order]

    palette_rgb = space_to_rgb_u8(palette, cfg.space)
    mapped_rgb = palette_rgb[best_idx].reshape(h, w, 3)

    # Always evaluate final ΔE in standard CIELAB so lab vs oklab share the exact same yardstick
    if cfg.space == "oklab":
        orig_cie = bgr_to_lab_std(work_bgr).reshape(-1, 3)
        pal_cie = bgr_to_lab_std(palette_rgb[:, None, ::-1]).reshape(-1, 3)
        eval_dist = np.linalg.norm(orig_cie - pal_cie[best_idx], axis=-1)
    else:
        eval_dist = best_dist
    outliers = eval_dist > cfg.deviation_limit
    history.append(
        {
            "round": 1,
            "colors": len(palette),
            "coverage": 1.0 - float(np.mean(outliers)),
            "mean_de": float(np.mean(eval_dist)),
            "p95_de": float(np.percentile(eval_dist, 95)),
            "max_de": float(np.max(eval_dist)),
            "outlier_pixels": int(np.count_nonzero(outliers)),
        }
    )

    return {
        "palette_lab": palette,
        "palette_rgb": palette_rgb,
        "counts": counts,
        "mapped_rgb": mapped_rgb,
        "dist_map": eval_dist.reshape(h, w),
        "best_idx": best_idx.reshape(h, w),
        "history": history,
        "width": w,
        "height": h,
        "bins_count": len(uniq_q),
    }


def discover_palette(image_bgr: np.ndarray, cfg: Step1Config) -> dict:
    if cfg.method == "shift":
        return discover_palette_shift(image_bgr, cfg)
    return discover_palette_seed(image_bgr, cfg)


def discover_palette_seed(image_bgr: np.ndarray, cfg: Step1Config) -> dict:
    """Run iterative Seed -> Merge -> Slide -> Outlier-Resample palette discovery."""
    rng = np.random.default_rng(cfg.rng_seed)
    work_bgr = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=24, sigmaSpace=5) if cfg.denoise else image_bgr
    img_lab = bgr_to_space(work_bgr, cfg.space)
    h, w = img_lab.shape[:2]
    flat_lab = img_lab.reshape(-1, 3)
    n_pix = len(flat_lab)

    if cfg.flat_seed:
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy).ravel()
        flat_pool = np.flatnonzero(grad < np.percentile(grad, 78))
    else:
        flat_pool = np.arange(n_pix)

    # Use a fast subsample for sliding if image is large, but evaluate full-res every round
    slide_n = min(len(flat_pool), 80_000)
    slide_idx = rng.choice(flat_pool, size=slide_n, replace=False) if len(flat_pool) > slide_n else flat_pool
    slide_lab = flat_lab[slide_idx]

    # Initial seeds
    seed_indices = rng.choice(flat_pool, size=min(cfg.initial_seeds, len(flat_pool)), replace=False)
    palette = merge_palette(flat_lab[seed_indices], cfg.merge_delta_e)

    history: list[dict] = []
    best_idx = np.zeros(n_pix, dtype=np.int32)
    best_dist = np.zeros(n_pix, dtype=np.float32)
    is_flat_mask = np.zeros(n_pix, dtype=bool)
    is_flat_mask[flat_pool] = True

    for rnd in range(1, cfg.max_rounds + 1):
        palette = slide_palette(slide_lab, palette, cfg)
        best_idx, best_dist = assign_pixels(flat_lab, palette)
        outliers = best_dist > cfg.deviation_limit
        eval_outliers = outliers & is_flat_mask if cfg.flat_seed else outliers
        coverage = 1.0 - float(np.mean(outliers))
        flat_cov = 1.0 - float(np.mean(outliers[flat_pool]))
        mean_de = float(np.mean(best_dist))
        p95_de = float(np.percentile(best_dist, 95))
        max_de = float(np.max(best_dist))

        history.append(
            {
                "round": rnd,
                "colors": len(palette),
                "coverage": flat_cov if cfg.flat_seed else coverage,
                "mean_de": mean_de,
                "p95_de": p95_de,
                "max_de": max_de,
                "outlier_pixels": int(np.count_nonzero(eval_outliers)),
            }
        )

        target_reached = (flat_cov if cfg.flat_seed else coverage) >= cfg.target_coverage
        if target_reached or len(palette) >= cfg.max_colors:
            break

        outlier_indices = np.flatnonzero(eval_outliers)
        if len(outlier_indices) == 0:
            break

        budget = min(cfg.resample_seeds, cfg.max_colors - len(palette), len(outlier_indices))
        if budget <= 0:
            break
        # Sample new seeds from the outlier pool
        picked = rng.choice(outlier_indices, size=budget, replace=False)
        palette = merge_palette(np.vstack([palette, flat_lab[picked]]), cfg.merge_delta_e)

    # Sort palette by pixel share descending
    counts = np.bincount(best_idx, minlength=len(palette))
    order = np.argsort(-counts)
    palette = palette[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    best_idx = inv_order[best_idx]
    counts = counts[order]

    palette_rgb = lab_std_to_rgb_u8(palette)
    mapped_rgb = palette_rgb[best_idx].reshape(h, w, 3)
    dist_map = best_dist.reshape(h, w)

    return {
        "palette_lab": palette,
        "palette_rgb": palette_rgb,
        "counts": counts,
        "mapped_rgb": mapped_rgb,
        "dist_map": dist_map,
        "best_idx": best_idx.reshape(h, w),
        "history": history,
        "width": w,
        "height": h,
    }


def _group_palette_by_hue(
    palette_lab: np.ndarray,
    counts: np.ndarray,
    best_idx: np.ndarray,
    chroma_thresh: float = 12.0,
    hue_merge_deg: float = 18.0,
) -> dict:
    """Group discovered palette colors into Neutral (C < chroma_thresh) and Hue families."""
    a, b = palette_lab[:, 1], palette_lab[:, 2]
    chroma = np.hypot(a, b)
    hue_deg = np.degrees(np.arctan2(b, a)) % 360.0
    is_neut = chroma < chroma_thresh

    chrom_ids = np.flatnonzero(~is_neut)
    # Greedily cluster chromatic palette colors by circular hue distance
    hue_clusters: list[dict] = []
    for cid in chrom_ids:
        h_val = float(hue_deg[cid])
        w_val = float(counts[cid])
        best_c = None
        best_d = 1e9
        for cl in hue_clusters:
            d = abs(h_val - cl["hue"]) % 360.0
            d = min(d, 360.0 - d)
            if d <= hue_merge_deg and d < best_d:
                best_d = d
                best_c = cl
        if best_c is None:
            hue_clusters.append({"hue": h_val, "cids": [int(cid)], "weight": w_val})
        else:
            best_c["cids"].append(int(cid))
            # Circular weighted mean update
            cids = best_c["cids"]
            rads = np.radians(hue_deg[cids])
            ws = counts[cids].astype(np.float32)
            ws = ws / max(float(ws.sum()), 1e-6)
            best_c["hue"] = float(np.degrees(np.arctan2(np.sum(ws * np.sin(rads)), np.sum(ws * np.cos(rads)))) % 360.0)
            best_c["weight"] += w_val

    hue_clusters.sort(key=lambda c: -c["weight"])

    # Compute mean Lab per Hue family + Neutral for the Hue-only visual panel
    family_of_cid = np.full(len(palette_lab), -1, dtype=np.int32)
    family_labs: list[np.ndarray] = []
    family_labels: list[str] = []
    family_cids: list[list[int]] = []

    for f_idx, cl in enumerate(hue_clusters):
        cids = cl["cids"]
        ws = counts[cids].astype(np.float32)
        mean_lab = np.sum(palette_lab[cids] * ws[:, None], axis=0) / max(float(ws.sum()), 1e-6)
        family_labs.append(mean_lab)
        family_labels.append(f"Hue {f_idx + 1} ({cl['hue']:.0f}°)")
        # Sort tones inside family from lightest to darkest
        family_cids.append(sorted(cids, key=lambda c: -float(palette_lab[c, 0])))
        for c in cids:
            family_of_cid[c] = f_idx

    neut_ids = [int(c) for c in np.flatnonzero(is_neut)]
    if neut_ids:
        ws = counts[neut_ids].astype(np.float32)
        mean_lab = np.sum(palette_lab[neut_ids] * ws[:, None], axis=0) / max(float(ws.sum()), 1e-6)
        neut_f_idx = len(family_labs)
        family_labs.append(mean_lab)
        family_labels.append(f"Neutrals (C < {chroma_thresh:.0f})")
        family_cids.append(sorted(neut_ids, key=lambda c: -float(palette_lab[c, 0])))
        for c in neut_ids:
            family_of_cid[c] = neut_f_idx

    fam_lab_arr = np.array(family_labs, dtype=np.float32)
    fam_rgb_arr = lab_std_to_rgb_u8(fam_lab_arr)
    hue_only_rgb = fam_rgb_arr[family_of_cid[best_idx.ravel()]].reshape(best_idx.shape + (3,))

    return {
        "n_hues": len(hue_clusters),
        "family_labels": family_labels,
        "family_rgb": fam_rgb_arr,
        "family_cids": family_cids,
        "hue_only_rgb": hue_only_rgb,
        "hue_deg": hue_deg,
        "chroma": chroma,
    }


def _make_outlier_vis(image_bgr: np.ndarray, dist_map: np.ndarray, dev_limit: float) -> np.ndarray:
    outlier_mask = dist_map > dev_limit
    norm_err = np.clip((dist_map - dev_limit) / max(dev_limit, 1.0), 0.0, 1.0)
    heat = cv2.applyColorMap(
        (np.clip(dist_map / (dev_limit * 2.5), 0.0, 1.0) * 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO,
    )
    vis = (image_bgr.astype(np.float32) * 0.25).astype(np.uint8)
    vis[outlier_mask] = heat[outlier_mask]
    vis[norm_err > 0.75] = np.array([255, 255, 0], dtype=np.uint8)
    return vis


def _make_hist_bars(flat_dist: np.ndarray, bins: np.ndarray, dev_limit: float) -> list[str]:
    hist_counts, hist_edges = np.histogram(flat_dist, bins=bins)
    max_bin = max(int(hist_counts.max()), 1)
    bars = []
    for c_val, e0, e1 in zip(hist_counts, hist_edges[:-1], hist_edges[1:]):
        h_pct = 100.0 * float(c_val) / max_bin
        cls = "bar out" if e0 >= dev_limit else "bar"
        bars.append(
            f'<div class="{cls}" style="height:{h_pct:.1f}%" '
            f'title="ΔE {e0:.1f}–{e1:.1f}: {int(c_val):,} px"></div>'
        )
    return bars


def save_outputs(image_bgr: np.ndarray, res: dict, cfg: Step1Config, out_dir: Path, image_name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)
    hue_info = _group_palette_by_hue(res["palette_lab"], res["counts"], res["best_idx"])
    hue_tone_res = run_hue_lab(
        cv2.bilateralFilter(image_bgr, d=5, sigmaColor=24, sigmaSpace=5) if cfg.denoise else image_bgr,
        HueConfig(),
    )
    hue_tone_bgr = cv2.cvtColor(hue_tone_res["mapped_tone_rgb"], cv2.COLOR_RGB2BGR)
    hue_pure_bgr = cv2.cvtColor(hue_tone_res["hue_only_rgb"], cv2.COLOR_RGB2BGR)
    hue_tone_colors = int(np.count_nonzero(hue_tone_res["tone_counts"]))
    hue_tone_de_map = hue_tone_res["tone_de"]
    hue_tone_de = hue_tone_de_map.ravel()
    hue_tone_mean_de = float(np.mean(hue_tone_de))
    hue_tone_p95_de = float(np.percentile(hue_tone_de, 95))
    hue_tone_outliers = int(np.count_nonzero(hue_tone_de > cfg.deviation_limit))
    hue_tone_cov = float(np.mean(hue_tone_de <= cfg.deviation_limit)) * 100.0

    # Outlier heatmaps for both methods
    dist_map = res["dist_map"]
    outlier_vis = _make_outlier_vis(image_bgr, dist_map, cfg.deviation_limit)
    ht_outlier_vis = _make_outlier_vis(image_bgr, hue_tone_de_map, cfg.deviation_limit)

    # 2x3 preview grid (scaled down if huge)
    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_map = cv2.resize(mapped_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_out = cv2.resize(outlier_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
    p_hue = cv2.resize(hue_pure_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_ht = cv2.resize(hue_tone_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_ht_out = cv2.resize(ht_outlier_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)

    preview_bgr = np.vstack([np.hstack([p_orig, p_map, p_out]), np.hstack([p_hue, p_ht, p_ht_out])])
    preview_path = out_dir / "step1_preview.png"
    cv2.imwrite(str(preview_path), preview_bgr)

    # Also save individual panels for HTML report
    cv2.imwrite(str(out_dir / "panel_orig.png"), p_orig)
    cv2.imwrite(str(out_dir / "panel_mapped.png"), p_map)
    cv2.imwrite(str(out_dir / "panel_hue.png"), p_hue)
    cv2.imwrite(str(out_dir / "panel_hue_tone.png"), p_ht)
    cv2.imwrite(str(out_dir / "panel_outliers.png"), p_out)
    cv2.imwrite(str(out_dir / "panel_ht_outliers.png"), p_ht_out)

    # Shared ΔE histogram bins so both methods are directly comparable
    flat_dist = dist_map.ravel()
    max_bin_edge = max(
        float(np.percentile(flat_dist, 99.5)),
        float(np.percentile(hue_tone_de, 99.5)),
        cfg.deviation_limit * 2.0,
    )
    bins = np.linspace(0.0, max_bin_edge, 31)
    bar_divs = _make_hist_bars(flat_dist, bins, cfg.deviation_limit)
    ht_bar_divs = _make_hist_bars(hue_tone_de, bins, cfg.deviation_limit)

    total_pix = w * h
    final = res["history"][-1]

    family_blocks = []
    for f_label, f_rgb, cids in zip(hue_info["family_labels"], hue_info["family_rgb"], hue_info["family_cids"]):
        f_hex = f"#{int(f_rgb[0]):02x}{int(f_rgb[1]):02x}{int(f_rgb[2]):02x}"
        f_pct = 100.0 * sum(float(res["counts"][c]) for c in cids) / total_pix
        chips = []
        for c in cids:
            rgb = res["palette_rgb"][c]
            cnt = int(res["counts"][c])
            hex_col = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
            pct = 100.0 * cnt / total_pix
            l_val = float(res["palette_lab"][c, 0])
            chips.append(
                f'<div class="swatch">'
                f'<div class="chip" style="background:{hex_col}"></div>'
                f'<div class="meta"><b>{hex_col}</b><span>L={l_val:.0f} · {pct:.2f}% ({cnt:,} px)</span></div>'
                f'</div>'
            )
        family_blocks.append(
            f'<div class="fam-block">'
            f'<div class="fam-head"><span class="fam-dot" style="background:{f_hex}"></span>'
            f'<b>{html.escape(f_label)}</b><span class="fam-stat">{len(cids)} tones · {f_pct:.1f}% of image</span></div>'
            f'<div class="swatches">{"".join(chips)}</div>'
            f'</div>'
        )

    ht_chips = []
    for idx in np.argsort(-hue_tone_res["tone_counts"]):
        cnt = int(hue_tone_res["tone_counts"][idx])
        if cnt == 0:
            continue
        rgb = hue_tone_res["tone_palette_rgb"][idx]
        hx = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
        pct = 100.0 * cnt / total_pix
        ht_chips.append(
            f'<div class="swatch">'
            f'<div class="chip" style="background:{hx}"></div>'
            f'<div class="meta"><b>{hx}</b><span>{html.escape(hue_tone_res["tone_groups"][idx])} · {pct:.2f}% ({cnt:,} px)</span></div>'
            f'</div>'
        )

    round_rows = []
    for row in res["history"]:
        round_rows.append(
            f"<tr><td>{row['round']}</td><td>{row['colors']}</td>"
            f"<td>{row['coverage']*100:.2f}%</td><td>{row['mean_de']:.2f}</td>"
            f"<td>{row['p95_de']:.2f}</td><td>{row['max_de']:.2f}</td>"
            f"<td>{row['outlier_pixels']:,}</td></tr>"
        )

    report_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Step 1 Palette Lab — {html.escape(image_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#111318; color:#e6e9ef; margin:24px; }}
  h1, h2 {{ margin: 0 0 12px; font-weight: 600; }}
  .stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:12px 14px; }}
  .card .k {{ font-size:12px; color:#9aa3b2; }}
  .card .v {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .panels {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-bottom:24px; }}
  .hist-grid {{ display:grid; grid-template-columns: repeat(2, 1fr); gap:12px; margin-bottom:24px; }}
  .panel {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:10px; }}
  .panel img {{ width:100%; height:auto; display:block; border-radius:4px; }}
  .panel .cap {{ font-size:13px; color:#b5bdcb; margin-top:8px; }}
  .hist {{ display:flex; align-items:flex-end; gap:3px; height:140px; background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:12px; margin-bottom:24px; }}
  .bar {{ flex:1; background:#4ea1ff; border-radius:2px 2px 0 0; min-height:2px; }}
  .bar.out {{ background:#ff5c7a; }}
  .fam-block {{ background:#161920; border:1px solid #2b303c; border-radius:8px; padding:12px; margin-bottom:12px; }}
  .fam-head {{ display:flex; align-items:center; gap:10px; margin-bottom:10px; font-size:14px; }}
  .fam-dot {{ width:14px; height:14px; border-radius:50%; border:1px solid rgba(255,255,255,0.3); display:inline-block; }}
  .fam-stat {{ color:#9aa3b2; font-size:12px; margin-left:auto; }}
  .swatches {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap:8px; }}
  .swatch {{ display:flex; align-items:center; gap:10px; background:#1a1d24; border:1px solid #2b303c; border-radius:6px; padding:8px; }}
  .chip {{ width:28px; height:28px; border-radius:4px; border:1px solid rgba(255,255,255,0.2); flex-shrink:0; }}
  .meta {{ display:flex; flex-direction:column; font-size:12px; }}
  .meta span {{ color:#9aa3b2; }}
  table {{ width:100%; border-collapse:collapse; background:#1a1d24; border:1px solid #2b303c; border-radius:8px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:8px 12px; text-align:right; border-bottom:1px solid #252a35; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:#9aa3b2; font-weight:600; }}
</style>
</head>
<body>
  <h1>Step 1 Palette Lab — {html.escape(image_name)}</h1>
  <div class="stats">
    <div class="card"><div class="k">3D Lab Colors</div><div class="v">{len(res["palette_rgb"])}</div></div>
    <div class="card"><div class="k">3D Lab Cov (&le; {cfg.deviation_limit})</div><div class="v">{final["coverage"]*100:.2f}%</div></div>
    <div class="card"><div class="k">3D Lab Mean / P95 &Delta;E</div><div class="v">{final["mean_de"]:.2f} / {final["p95_de"]:.2f}</div></div>
    <div class="card"><div class="k">3D Lab Outliers</div><div class="v">{final["outlier_pixels"]:,}</div></div>
    <div class="card"><div class="k">Hue+Tone Colors</div><div class="v">{hue_tone_colors} ({len(hue_tone_res["hues"])}+N)</div></div>
    <div class="card"><div class="k">Hue+Tone Cov (&le; {cfg.deviation_limit})</div><div class="v">{hue_tone_cov:.2f}%</div></div>
    <div class="card"><div class="k">Hue+Tone Mean / P95 &Delta;E</div><div class="v">{hue_tone_mean_de:.2f} / {hue_tone_p95_de:.2f}</div></div>
    <div class="card"><div class="k">Hue+Tone Outliers</div><div class="v">{hue_tone_outliers:,}</div></div>
  </div>

  <div class="panels">
    <div class="panel"><img src="panel_orig.png"><div class="cap">Original ({w}x{h})</div></div>
    <div class="panel"><img src="panel_mapped.png"><div class="cap">3D Lab Palette Map ({len(res["palette_rgb"])} colors)</div></div>
    <div class="panel"><img src="panel_outliers.png"><div class="cap">3D Lab Outliers (&Delta;E &gt; {cfg.deviation_limit})</div></div>
    <div class="panel"><img src="panel_hue.png"><div class="cap">Pure Hue-Only ({len(hue_tone_res["hues"])} hues + neutral)</div></div>
    <div class="panel"><img src="panel_hue_tone.png"><div class="cap">Hue + Tone Split ({hue_tone_colors} colors)</div></div>
    <div class="panel"><img src="panel_ht_outliers.png"><div class="cap">Hue + Tone Outliers (&Delta;E &gt; {cfg.deviation_limit})</div></div>
  </div>

  <h2>&Delta;E Deviation Histograms (Shared Scale &middot; Blue = Matched, Red = Outliers &gt; {cfg.deviation_limit})</h2>
  <div class="hist-grid">
    <div><div style="font-size:13px;color:#9aa3b2;margin-bottom:6px;">3D Lab ({len(res["palette_rgb"])} colors)</div><div class="hist">{"".join(bar_divs)}</div></div>
    <div><div style="font-size:13px;color:#9aa3b2;margin-bottom:6px;">Hue + Tone Split ({hue_tone_colors} colors)</div><div class="hist">{"".join(ht_bar_divs)}</div></div>
  </div>

  <h2>3D Lab Convergence Rounds</h2>
  <table>
    <thead><tr><th>Round</th><th>Colors</th><th>Coverage</th><th>Mean &Delta;E</th><th>P95 &Delta;E</th><th>Max &Delta;E</th><th>Outliers</th></tr></thead>
    <tbody>{"".join(round_rows)}</tbody>
  </table>

  <h2 style="margin-top:24px;">Hue + Tone Split Palette ({hue_tone_colors} colors)</h2>
  <div class="swatches" style="margin-bottom:24px;">{"".join(ht_chips)}</div>

  <h2 style="margin-top:24px;">3D Lab Palette by Hue Family &amp; Tone ({len(res["palette_rgb"])} colors, Light &rarr; Dark)</h2>
  {"".join(family_blocks)}
</body>
</html>
"""
    report_path = out_dir / "step1_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    return preview_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 Palette Discovery Lab")
    parser.add_argument("image", type=Path, help="Input raster image")
    parser.add_argument("--out-dir", type=Path, default=Path("scratch/raster_lab"))
    parser.add_argument("--space", choices=("lab", "oklab"), default="oklab", help="Color space for clustering & gravity")
    parser.add_argument("--method", choices=("shift", "seed"), default="shift", help="shift = full-image histogram gravity; seed = iterative colourpicker")
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--resample", type=int, default=8)
    parser.add_argument("--merge-de", type=float, default=9.5)
    parser.add_argument("--dev-limit", type=float, default=10.0)
    parser.add_argument("--bandwidth", type=float, default=11.0, help="Gravity radius in Lab for --method shift")
    parser.add_argument("--target-cov", type=float, default=0.98)
    parser.add_argument("--max-colors", type=int, default=64)
    parser.add_argument("--denoise", action="store_true", help="Apply edge-preserving bilateral filter before clustering/mapping")
    parser.add_argument("--flat-seed", action="store_true", help="Ignore high-gradient AA edge pixels when seeding/resampling")
    args = parser.parse_args()

    image_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")

    cfg = Step1Config(
        space=args.space,
        method=args.method,
        initial_seeds=args.seeds,
        resample_seeds=args.resample,
        merge_delta_e=args.merge_de,
        deviation_limit=args.dev_limit,
        bandwidth=args.bandwidth,
        target_coverage=args.target_cov,
        max_colors=args.max_colors,
        denoise=args.denoise,
        flat_seed=args.flat_seed,
    )
    res = discover_palette(image_bgr, cfg)
    preview_path, report_path = save_outputs(image_bgr, res, cfg, args.out_dir, args.image.name)

    print(f"Image: {args.image} ({res['width']}x{res['height']})")
    for row in res["history"]:
        print(
            f"  Round {row['round']:2d}: {row['colors']:2d} colors | "
            f"cov={row['coverage']*100:6.2f}% | mean_dE={row['mean_de']:5.2f} | "
            f"p95_dE={row['p95_de']:5.2f} | max_dE={row['max_de']:5.2f} | "
            f"outliers={row['outlier_pixels']:,}"
        )
    print(f"Preview PNG: {preview_path}")
    print(f"HTML Report: {report_path}")


if __name__ == "__main__":
    main()
