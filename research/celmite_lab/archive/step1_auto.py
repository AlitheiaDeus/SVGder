"""Fixed Step 1: Auto-Calibrated Density-Peak Colour Separation + Speckle Cleanup.

Zero manual K or ΔE guessing:
1. Measures the image's own quiet-area noise floor.
2. Filters out 1-2px anti-aliased edge webs so only true flat interiors vote.
3. Finds local density peaks on a 3D CIELAB histogram (sparse 26-neighbor NMS).
4. Maps all pixels and absorbs isolated <9px JPEG/edge speckles into neighbors.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/step1_auto.py test_library/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
import html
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


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference on (..., 3) CIELAB arrays."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-12)))
    a1_p, a2_p = (1.0 + G) * a1, (1.0 + G) * a2
    C1_p, C2_p = np.hypot(a1_p, b1), np.hypot(a2_p, b2)
    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    dL_p, dC_p = L2 - L1, C2_p - C1_p
    prod_C = C1_p * C2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(prod_C < 1e-6, 0.0, np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)))
    dH_p = 2.0 * np.sqrt(np.maximum(prod_C, 0.0)) * np.sin(np.radians(0.5 * dh_p))
    L_bar_p, C_bar_p = 0.5 * (L1 + L2), 0.5 * (C1_p + C2_p)
    h_sum = h1_p + h2_p
    h_bar_p = np.where(prod_C < 1e-6, h_sum, np.where(np.abs(h1_p - h2_p) <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))))
    T = 1.0 - 0.17 * np.cos(np.radians(h_bar_p - 30.0)) + 0.24 * np.cos(np.radians(2.0 * h_bar_p)) + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0)) - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    d_theta = 30.0 * np.exp(-np.power((h_bar_p - 275.0) / 25.0, 2))
    C_bar_p7 = np.power(C_bar_p, 7)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-12))
    S_L = 1.0 + (0.015 * np.power(L_bar_p - 50.0, 2)) / np.sqrt(20.0 + np.power(L_bar_p - 50.0, 2))
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C
    return np.sqrt(np.power(dL_p / S_L, 2) + np.power(dC_p / S_C, 2) + np.power(dH_p / S_H, 2) + R_T * (dC_p / S_C) * (dH_p / S_H))


def assign_pixels(flat_lab: np.ndarray, palette_lab: np.ndarray, chunk_size: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    n = len(flat_lab)
    best_idx = np.empty(n, dtype=np.int32)
    best_dist = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        d = np.linalg.norm(flat_lab[start:end, None, :] - palette_lab[None, :, :], axis=-1)
        idx = np.argmin(d, axis=1)
        best_idx[start:end] = idx
        best_dist[start:end] = d[np.arange(end - start), idx]
    return best_idx, best_dist


def absorb_small_speckles(label_map: np.ndarray, min_speckle_px: int = 9) -> tuple[np.ndarray, int]:
    """Replace isolated connected components smaller than `min_speckle_px` with surrounding neighbor label."""
    h, w = label_map.shape
    out = label_map.copy()
    absorbed = 0

    for lbl in np.unique(label_map):
        mask = (out == lbl).astype(np.uint8)
        num, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, num):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area >= min_speckle_px:
                continue
            x, y, bw, bh, _ = (int(v) for v in stats[k])
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(w, x + bw + 1), min(h, y + bh + 1)
            sub_cc = cc[y0:y1, x0:x1] == k
            dil = cv2.dilate(sub_cc.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            border = dil & (~sub_cc)
            sub_lbl = out[y0:y1, x0:x1]
            nbrs = sub_lbl[border]
            nbrs = nbrs[nbrs != lbl]
            if len(nbrs) > 0:
                vals, cnts = np.unique(nbrs, return_counts=True)
                fill_lbl = int(vals[int(np.argmax(cnts))])
                sub_lbl[sub_cc] = fill_lbl
                absorbed += 1
    return out, absorbed


def run_step1_auto(image_bgr: np.ndarray, min_speckle_px: int = 9) -> dict:
    h, w = image_bgr.shape[:2]
    n_pix = h * w

    # 1. Measure quiet-area noise floor in CIELAB (ignore pure-black/clipped regions where diff is identically 0)
    raw_lab = bgr_to_lab_std(image_bgr)
    dx = np.linalg.norm(raw_lab[:, 1:, :] - raw_lab[:, :-1, :], axis=-1)
    dy = np.linalg.norm(raw_lab[1:, :, :] - raw_lab[:-1, :, :], axis=-1)
    jump_x = np.pad(dx, ((0, 0), (0, 1)), mode="edge")
    jump_y = np.pad(dy, ((0, 1), (0, 0)), mode="edge")
    min_jump = np.minimum(jump_x, jump_y)
    non_clipped = (raw_lab[..., 0] > 3.0) & (raw_lab[..., 0] < 98.0)
    nz_jumps = min_jump[non_clipped & (min_jump > 0.0)]
    noise_floor = float(np.percentile(nz_jumps, 25)) if len(nz_jumps) > 100 else 0.0

    # Light edge-preserving denoise only if JPEG/compression noise is present
    if noise_floor > 0.45:
        sigma_c = float(np.clip(noise_floor * 10.0, 12.0, 32.0))
        work_bgr = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=sigma_c, sigmaSpace=4)
    else:
        work_bgr = image_bgr

    work_lab = bgr_to_lab_std(work_bgr)
    flat_lab = work_lab.reshape(-1, 3)

    # Recompute edge jump on denoised image to separate flat interiors from 1-2px AA edge webs
    wdx = np.pad(np.linalg.norm(work_lab[:, 1:, :] - work_lab[:, :-1, :], axis=-1), ((0, 0), (0, 1)), mode="edge")
    wdy = np.pad(np.linalg.norm(work_lab[1:, :, :] - work_lab[:-1, :, :], axis=-1), ((0, 1), (0, 0)), mode="edge")
    # Also check left/up so both sides of a 1px edge are caught
    wdx_l = np.pad(wdx[:, :-1], ((0, 0), (1, 0)), mode="edge")
    wdy_u = np.pad(wdy[:-1, :], ((1, 0), (0, 0)), mode="edge")
    local_edge = np.maximum(np.maximum(wdx, wdy), np.maximum(wdx_l, wdy_u)).ravel()

    edge_thresh = max(3.5, noise_floor * 3.5)
    is_flat = local_edge <= edge_thresh
    if float(np.mean(is_flat)) < 0.25:
        # Very textured image fallback: keep quietest 50%
        is_flat = local_edge <= float(np.percentile(local_edge, 50))
    pool_lab = flat_lab[is_flat]

    # 2. 3D CIELAB Histogram + Sparse 26-neighbor Peak Detection
    bin_step = float(np.clip(2.2 + noise_floor * 0.8, 2.2, 4.0))
    q = np.round(pool_lab / bin_step).astype(np.int32)
    uniq_q, inv, bin_counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)

    # Exact mean Lab of pixels in each occupied bin
    bin_labs = np.zeros((len(uniq_q), 3), dtype=np.float32)
    np.add.at(bin_labs, inv, pool_lab)
    bin_labs /= bin_counts[:, None]

    # Build lookup dict for sparse 3x3x3 neighborhood smoothing & peak finding
    coord_to_idx = {tuple(c): i for i, c in enumerate(uniq_q.tolist())}
    smooth_counts = np.zeros(len(uniq_q), dtype=np.float32)
    offsets = [(dl, da, db) for dl in (-1, 0, 1) for da in (-1, 0, 1) for db in (-1, 0, 1)]

    for i, (ql, qa, qb) in enumerate(uniq_q.tolist()):
        s = 0.0
        for dl, da, db in offsets:
            j = coord_to_idx.get((ql + dl, qa + da, qb + db))
            if j is not None:
                w_off = 2.0 if (dl == 0 and da == 0 and db == 0) else 1.0
                s += float(bin_counts[j]) * w_off
        smooth_counts[i] = s

    # Non-maximum suppression: keep bins that are >= all 26 neighbors
    min_peak_support = max(25.0, len(pool_lab) * 0.00025)
    peak_indices: list[int] = []
    for i, (ql, qa, qb) in enumerate(uniq_q.tolist()):
        sc = smooth_counts[i]
        if sc < min_peak_support:
            continue
        is_peak = True
        for dl, da, db in offsets:
            if dl == 0 and da == 0 and db == 0:
                continue
            j = coord_to_idx.get((ql + dl, qa + da, qb + db))
            if j is not None and smooth_counts[j] > sc:
                is_peak = False
                break
        if is_peak:
            peak_indices.append(i)

    # Sort peaks by smoothed density descending and merge peaks closer than merge_rad in CIEDE2000
    peak_indices.sort(key=lambda idx: -smooth_counts[idx])
    merge_rad = float(np.clip(5.5 + noise_floor * 1.5, 5.5, 9.0))
    peaks: list[np.ndarray] = []
    peak_w: list[float] = []
    for idx in peak_indices:
        p = bin_labs[idx]
        w_i = float(smooth_counts[idx])
        if not peaks:
            peaks.append(p)
            peak_w.append(w_i)
            continue
        dists = ciede2000(np.array(peaks, dtype=np.float32), np.broadcast_to(p[None, :], (len(peaks), 3)))
        nearest = int(np.argmin(dists))
        if dists[nearest] <= merge_rad:
            tot = peak_w[nearest] + w_i
            peaks[nearest] = (peaks[nearest] * peak_w[nearest] + p * w_i) / tot
            peak_w[nearest] = tot
        else:
            peaks.append(p)
            peak_w.append(w_i)

    palette = np.array(peaks, dtype=np.float32)

    # 3. Safety pass: if any flat interior pixels are still far (> max(10.0, merge_rad*1.8)), add their peak
    safety_thresh = max(10.0, merge_rad * 1.8)
    pool_idx, pool_dist = assign_pixels(pool_lab, palette)
    missed = pool_dist > safety_thresh
    if np.count_nonzero(missed) > max(40, int(len(pool_lab) * 0.003)):
        missed_lab = pool_lab[missed]
        mq = np.round(missed_lab / bin_step).astype(np.int32)
        muq, minv, mcnt = np.unique(mq, axis=0, return_inverse=True, return_counts=True)
        for m_i in np.argsort(-mcnt):
            if mcnt[m_i] < max(20, int(len(pool_lab) * 0.0002)):
                break
            cand = missed_lab[minv == m_i].mean(axis=0)
            dists_c = ciede2000(palette, np.broadcast_to(cand[None, :], palette.shape))
            if float(np.min(dists_c)) > merge_rad:
                palette = np.vstack([palette, cand[None, :]])

    # Recenter each palette color to the mean of its assigned flat pixels (1 clean pass)
    pool_idx, _ = assign_pixels(pool_lab, palette)
    refined = []
    for k in range(len(palette)):
        sel = pool_idx == k
        if np.any(sel):
            refined.append(pool_lab[sel].mean(axis=0))
    palette = np.array(refined, dtype=np.float32)

    # 4. Map ALL pixels + absorb tiny <9px speckles
    best_idx, _ = assign_pixels(flat_lab, palette)
    label_map, absorbed_speckles = absorb_small_speckles(best_idx.reshape(h, w), min_speckle_px=min_speckle_px)

    # Sort palette by final pixel share descending
    final_flat_idx = label_map.ravel()
    counts = np.bincount(final_flat_idx, minlength=len(palette))
    keep = counts > 0
    palette = palette[keep]
    counts = counts[keep]
    # Remap label_map to 0..K-1 sorted by count descending
    old_to_new = np.full(len(keep), -1, dtype=np.int32)
    kept_ids = np.flatnonzero(keep)
    sort_order = np.argsort(-counts)
    palette = palette[sort_order]
    counts = counts[sort_order]
    for new_id, old_id in enumerate(kept_ids[sort_order]):
        old_to_new[old_id] = new_id
    label_map = old_to_new[label_map]

    # Measure final ΔE against denoised image AND raw original
    mapped_lab = palette[label_map]
    final_de_raw = np.linalg.norm(raw_lab - mapped_lab, axis=-1)
    palette_rgb = lab_std_to_rgb_u8(palette)
    mapped_rgb = palette_rgb[label_map]

    return {
        "width": w,
        "height": h,
        "noise_floor": noise_floor,
        "edge_thresh": edge_thresh,
        "bin_step": bin_step,
        "merge_rad": merge_rad,
        "flat_pct": 100.0 * float(np.mean(is_flat)),
        "absorbed_speckles": absorbed_speckles,
        "palette_lab": palette,
        "palette_rgb": palette_rgb,
        "counts": counts,
        "label_map": label_map,
        "mapped_rgb": mapped_rgb,
        "dist_map": final_de_raw,
        "is_flat": is_flat.reshape(h, w),
    }


def save_outputs(image_bgr: np.ndarray, res: dict, out_dir: Path, image_name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)

    dev_limit = 10.0
    dist_map = res["dist_map"]
    outlier_mask = dist_map > dev_limit
    norm_err = np.clip((dist_map - dev_limit) / dev_limit, 0.0, 1.0)
    heat = cv2.applyColorMap((np.clip(dist_map / (dev_limit * 2.5), 0.0, 1.0) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    outlier_vis = (image_bgr.astype(np.float32) * 0.25).astype(np.uint8)
    outlier_vis[outlier_mask] = heat[outlier_mask]
    outlier_vis[norm_err > 0.75] = np.array([255, 255, 0], dtype=np.uint8)

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_map = cv2.resize(mapped_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_out = cv2.resize(outlier_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)

    preview_path = out_dir / "step1_auto_preview.png"
    cv2.imwrite(str(preview_path), np.hstack([p_orig, p_map, p_out]))
    cv2.imwrite(str(out_dir / "auto_panel_orig.png"), p_orig)
    cv2.imwrite(str(out_dir / "auto_panel_mapped.png"), p_map)
    cv2.imwrite(str(out_dir / "auto_panel_outliers.png"), p_out)

    flat_dist = dist_map.ravel()
    flat_only_dist = dist_map[res["is_flat"]]
    bins = np.linspace(0.0, max(float(np.percentile(flat_dist, 99.5)), 20.0), 31)
    hist_counts, hist_edges = np.histogram(flat_dist, bins=bins)
    max_bin = max(int(hist_counts.max()), 1)
    bar_divs = []
    for c_val, e0, e1 in zip(hist_counts, hist_edges[:-1], hist_edges[1:]):
        h_pct = 100.0 * float(c_val) / max_bin
        cls = "bar out" if e0 >= dev_limit else "bar"
        bar_divs.append(f'<div class="{cls}" style="height:{h_pct:.1f}%" title="ΔE {e0:.1f}–{e1:.1f}: {int(c_val):,} px"></div>')

    total_pix = w * h
    swatches = []
    for i, (rgb, cnt) in enumerate(zip(res["palette_rgb"], res["counts"])):
        hx = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
        pct = 100.0 * float(cnt) / total_pix
        swatches.append(
            f'<div class="swatch"><div class="chip" style="background:{hx}"></div>'
            f'<div class="meta"><b>#{i+1} {hx}</b><span>{pct:.2f}% ({int(cnt):,} px)</span></div></div>'
        )

    cov_all = float(np.mean(flat_dist <= dev_limit)) * 100.0
    cov_flat = float(np.mean(flat_only_dist <= dev_limit)) * 100.0

    report_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fixed Step 1 (Auto) — {html.escape(image_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#111318; color:#e6e9ef; margin:24px; }}
  h1, h2 {{ margin: 0 0 12px; font-weight: 600; }}
  .stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:12px 14px; }}
  .card .k {{ font-size:12px; color:#9aa3b2; }}
  .card .v {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .panels {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-bottom:24px; }}
  .panel {{ background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:10px; }}
  .panel img {{ width:100%; height:auto; display:block; border-radius:4px; }}
  .panel .cap {{ font-size:13px; color:#b5bdcb; margin-top:8px; }}
  .hist {{ display:flex; align-items:flex-end; gap:3px; height:130px; background:#1a1d24; border:1px solid #2b303c; border-radius:8px; padding:12px; margin-bottom:24px; }}
  .bar {{ flex:1; background:#4ea1ff; border-radius:2px 2px 0 0; min-height:2px; }}
  .bar.out {{ background:#ff5c7a; }}
  .swatches {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap:8px; }}
  .swatch {{ display:flex; align-items:center; gap:10px; background:#1a1d24; border:1px solid #2b303c; border-radius:6px; padding:8px; }}
  .chip {{ width:28px; height:28px; border-radius:4px; border:1px solid rgba(255,255,255,0.2); flex-shrink:0; }}
  .meta {{ display:flex; flex-direction:column; font-size:12px; }}
  .meta span {{ color:#9aa3b2; }}
</style>
</head>
<body>
  <h1>Fixed Step 1 (Auto Density-Peak) — {html.escape(image_name)}</h1>
  <div class="stats">
    <div class="card"><div class="k">Auto Palette Colors</div><div class="v">{len(res["palette_rgb"])}</div></div>
    <div class="card"><div class="k">Flat-Interior Coverage</div><div class="v">{cov_flat:.2f}%</div></div>
    <div class="card"><div class="k">All-Pixel Coverage</div><div class="v">{cov_all:.2f}%</div></div>
    <div class="card"><div class="k">Mean / P95 &Delta;E</div><div class="v">{float(np.mean(flat_dist)):.2f} / {float(np.percentile(flat_dist, 95)):.2f}</div></div>
    <div class="card"><div class="k">Auto Noise Floor</div><div class="v">{res["noise_floor"]:.2f} &Delta;E</div></div>
    <div class="card"><div class="k">Auto Bin / Merge</div><div class="v">{res["bin_step"]:.1f} / {res["merge_rad"]:.1f}</div></div>
    <div class="card"><div class="k">Speckles Absorbed</div><div class="v">{res["absorbed_speckles"]:,}</div></div>
  </div>
  <div class="panels">
    <div class="panel"><img src="auto_panel_orig.png"><div class="cap">Original ({w}x{h})</div></div>
    <div class="panel"><img src="auto_panel_mapped.png"><div class="cap">Fixed Step 1 ({len(res["palette_rgb"])} colors, speckle-cleaned)</div></div>
    <div class="panel"><img src="auto_panel_outliers.png"><div class="cap">Outliers (&Delta;E &gt; 10.0 vs raw original)</div></div>
  </div>
  <h2>&Delta;E Deviation Histogram (Blue = Matched, Red = Outliers &gt; 10.0)</h2>
  <div class="hist">{"".join(bar_divs)}</div>
  <h2>Auto-Discovered Palette ({len(res["palette_rgb"])} colors)</h2>
  <div class="swatches">{"".join(swatches)}</div>
</body>
</html>
"""
    report_path = out_dir / "step1_auto_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    return preview_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed Step 1 Auto Density-Peak Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("scratch/raster_lab"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_step1_auto(img)
    preview_path, report_path = save_outputs(img, res, args.out_dir, args.image.name)

    flat_dist = res["dist_map"].ravel()
    flat_only = res["dist_map"][res["is_flat"]]
    print(f"Auto Noise Floor: {res['noise_floor']:.2f} | Flat Pixels: {res['flat_pct']:.1f}% | Bin/Merge: {res['bin_step']:.2f}/{res['merge_rad']:.2f}")
    print(f"Palette: {len(res['palette_rgb'])} colors | Speckles Absorbed: {res['absorbed_speckles']:,}")
    print(f"Flat-Interior Cov (dE<=10): {np.mean(flat_only <= 10.0)*100:.2f}% | All-Pixel Cov: {np.mean(flat_dist <= 10.0)*100:.2f}%")
    print(f"Mean dE: {np.mean(flat_dist):.2f} | P95 dE: {np.percentile(flat_dist, 95):.2f}")
    print(f"Preview PNG: {preview_path}")
    print(f"HTML Report: {report_path}")


if __name__ == "__main__":
    main()
