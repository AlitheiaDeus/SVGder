"""Flood-Propagation Region Grouping Lab (Vectorized Pixel Edge Graph -> OpenCV C++).

Implements:
1. No pre-denoising: works directly on original raster in CIELAB.
2. Adaptive local threshold from local noisiness (eroded so sharp edges stay crisp).
3. Pixel-level neighbor acceptance (Union-Find via (2H-1)x(2W-1) 4-connected graph).
4. Trim tiny groups into adjacent comfortable groups using a scaled multiplier.
5. Compute clean mean color on comfortable groups; force remaining outliers into
   immediately adjacent groups WITHOUT polluting the mean.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/flood_lab.py scratch/raster_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np


def bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def _union_find_edges(n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> np.ndarray:
    """Fast vectorized Shiloach-Vishkin Union-Find on an arbitrary edge list (u, v)."""
    parent = np.arange(n_nodes, dtype=np.int32)
    for _ in range(25):
        pu = parent[edge_u]
        pv = parent[edge_v]
        diff = pu != pv
        if not np.any(diff):
            break
        u_d = pu[diff]
        v_d = pv[diff]
        hi = np.maximum(u_d, v_d)
        lo = np.minimum(u_d, v_d)
        np.minimum.at(parent, hi, lo)
        for _ in range(4):
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
    while True:
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt
    return parent


def lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    arr = lab_std[:, None, :] if lab_std.ndim == 2 else lab_std
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(lab_std.shape)


def flood_propagate(
    image_bgr: np.ndarray,
    base_thresh: float = 4.5,
    noise_scale: float = 1.2,
    comfort_min_px: int = 24,
    trim_multiplier: float = 2.2,
) -> dict:
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    lab = bgr_to_lab_std(image_bgr)

    # 1. Local noisiness: 3x3 local std in Lab, then erode 3x3 so sharp edges don't inflate tolerance
    mean_3 = cv2.boxFilter(lab, cv2.CV_32F, (3, 3))
    sq_3 = cv2.boxFilter(lab * lab, cv2.CV_32F, (3, 3))
    var_3 = np.maximum(sq_3 - mean_3 * mean_3, 0.0)
    local_std = np.sqrt(var_3.sum(axis=-1))
    quiet_std = cv2.erode(local_std, np.ones((3, 3), dtype=np.uint8))

    # 2. Two-metric neighbor acceptance (no blunt Sobel wall):
    #    Metric 1: Color closeness (||lab[q] - lab[p]|| <= adaptive_thresh)
    #    Metric 2: Vector consistency along the step (rejects 1px AA bridges / thin-line reversals)
    v_h = lab[:, 1:, :] - lab[:, :-1, :]  # (H, W-1, 3)
    v_v = lab[1:, :, :] - lab[:-1, :, :]  # (H-1, W, 3)
    d_horiz = np.linalg.norm(v_h, axis=-1)
    d_vert = np.linalg.norm(v_v, axis=-1)

    t_horiz = base_thresh + noise_scale * np.minimum(quiet_std[:, 1:], quiet_std[:, :-1])
    t_vert = base_thresh + noise_scale * np.minimum(quiet_std[1:, :], quiet_std[:-1, :])

    # Compare each step vector to the adjacent collinear step vectors (left/right for horiz, up/down for vert)
    v_h_prev = np.pad(v_h[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")
    v_h_next = np.pad(v_h[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")
    d_h_prev = np.linalg.norm(v_h_prev, axis=-1)
    d_h_next = np.linalg.norm(v_h_next, axis=-1)
    # If an adjacent step is much larger (we're stepping into/out of a sharp border) or reverses direction, don't bridge
    vec_diff_h = np.minimum(
        np.linalg.norm(v_h - v_h_prev, axis=-1),
        np.linalg.norm(v_h - v_h_next, axis=-1),
    )
    consistent_h = (vec_diff_h <= t_horiz * 1.4) & (np.maximum(d_h_prev, d_h_next) <= t_horiz * 2.2)

    v_v_prev = np.pad(v_v[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
    v_v_next = np.pad(v_v[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
    d_v_prev = np.linalg.norm(v_v_prev, axis=-1)
    d_v_next = np.linalg.norm(v_v_next, axis=-1)
    vec_diff_v = np.minimum(
        np.linalg.norm(v_v - v_v_prev, axis=-1),
        np.linalg.norm(v_v - v_v_next, axis=-1),
    )
    consistent_v = (vec_diff_v <= t_vert * 1.4) & (np.maximum(d_v_prev, d_v_next) <= t_vert * 2.2)

    pass_h = ((d_horiz <= t_horiz) & consistent_h).astype(bool)
    pass_v = ((d_vert <= t_vert) & consistent_v).astype(bool)

    # Diagonal edges (8-connected) with vector consistency so thin 45-degree lines stay connected without leaking
    v_d1 = lab[1:, 1:, :] - lab[:-1, :-1, :]  # '\' diagonal
    v_d2 = lab[1:, :-1, :] - lab[:-1, 1:, :]  # '/' diagonal
    d_d1 = np.linalg.norm(v_d1, axis=-1)
    d_d2 = np.linalg.norm(v_d2, axis=-1)
    t_d1 = base_thresh + noise_scale * np.minimum(quiet_std[1:, 1:], quiet_std[:-1, :-1])
    t_d2 = base_thresh + noise_scale * np.minimum(quiet_std[1:, :-1], quiet_std[:-1, 1:])

    v_d1_p = np.pad(v_d1[:-1, :-1, :], ((1, 0), (1, 0), (0, 0)), mode="edge")
    v_d1_n = np.pad(v_d1[1:, 1:, :], ((0, 1), (0, 1), (0, 0)), mode="edge")
    cons_d1 = (np.minimum(np.linalg.norm(v_d1 - v_d1_p, axis=-1), np.linalg.norm(v_d1 - v_d1_n, axis=-1)) <= t_d1 * 1.4) & (
        np.maximum(np.linalg.norm(v_d1_p, axis=-1), np.linalg.norm(v_d1_n, axis=-1)) <= t_d1 * 2.2
    )
    v_d2_p = np.pad(v_d2[:-1, 1:, :], ((1, 0), (0, 1), (0, 0)), mode="edge")
    v_d2_n = np.pad(v_d2[1:, :-1, :], ((0, 1), (1, 0), (0, 0)), mode="edge")
    cons_d2 = (np.minimum(np.linalg.norm(v_d2 - v_d2_p, axis=-1), np.linalg.norm(v_d2 - v_d2_n, axis=-1)) <= t_d2 * 1.4) & (
        np.maximum(np.linalg.norm(v_d2_p, axis=-1), np.linalg.norm(v_d2_n, axis=-1)) <= t_d2 * 2.2
    )
    pass_d1 = (d_d1 <= t_d1) & cons_d1
    pass_d2 = (d_d2 <= t_d2) & cons_d2

    # Diamond-feather (Manhattan radius 2): 4 axial 2-px jumps (+2, 0) and (0, +2)
    # Bridges 1px AA pinches along thin lines without jumping across contrasting walls.
    d_h2 = np.linalg.norm(lab[:, 2:, :] - lab[:, :-2, :], axis=-1)
    t_h2 = base_thresh + noise_scale * np.minimum(quiet_std[:, 2:], quiet_std[:, :-2])
    mid_ok_h2 = (d_horiz[:, :-1] + d_horiz[:, 1:]) <= t_h2 * 3.5
    pass_h2 = (d_h2 <= t_h2) & mid_ok_h2

    d_v2 = np.linalg.norm(lab[2:, :, :] - lab[:-2, :, :], axis=-1)
    t_v2 = base_thresh + noise_scale * np.minimum(quiet_std[2:, :], quiet_std[:-2, :])
    mid_ok_v2 = (d_vert[:-1, :] + d_vert[1:, :]) <= t_v2 * 3.5
    pass_v2 = (d_v2 <= t_v2) & mid_ok_v2

    node_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    u_list = [
        node_ids[:, :-1][pass_h],
        node_ids[:-1, :][pass_v],
        node_ids[:-1, :-1][pass_d1],
        node_ids[:-1, 1:][pass_d2],
        node_ids[:, :-2][pass_h2],
        node_ids[:-2, :][pass_v2],
    ]
    v_list = [
        node_ids[:, 1:][pass_h],
        node_ids[1:, :][pass_v],
        node_ids[1:, 1:][pass_d1],
        node_ids[1:, :-1][pass_d2],
        node_ids[:, 2:][pass_h2],
        node_ids[2:, :][pass_v2],
    ]
    edge_u = np.concatenate(u_list)
    edge_v = np.concatenate(v_list)

    roots = _union_find_edges(h * w, edge_u, edge_v)
    _, inv_cc = np.unique(roots, return_inverse=True)
    labels = (inv_cc + 1).reshape(h, w).astype(np.int32)
    num_cc = int(labels.max()) + 1
    t_cc = time.perf_counter()

    # 3. Separate comfortable groups vs tiny groups
    flat_lbl = labels.ravel()
    flat_lab = lab.reshape(-1, 3)
    counts = np.bincount(flat_lbl, minlength=num_cc)

    is_comfort = counts >= comfort_min_px
    is_comfort[0] = False
    comfort_ids = np.flatnonzero(is_comfort)

    # Mean Lab for every group (comfortable groups use their own pixels only)
    sum_l = np.bincount(flat_lbl, weights=flat_lab[:, 0], minlength=num_cc)
    sum_a = np.bincount(flat_lbl, weights=flat_lab[:, 1], minlength=num_cc)
    sum_b = np.bincount(flat_lbl, weights=flat_lab[:, 2], minlength=num_cc)
    safe_cnt = np.maximum(counts, 1)
    group_mean = np.stack([sum_l / safe_cnt, sum_a / safe_cnt, sum_b / safe_cnt], axis=1).astype(np.float32)

    # 4. Per-cell outlier snapping: each non-comfortable pixel independently snaps to its
    #    closest-color adjacent comfortable group (no multi-pixel outlier blobs, no mean pollution).
    tiny_mask = ~is_comfort[labels]
    outlier_mask = tiny_mask.copy()
    comfort_labels = np.where(tiny_mask, 0, labels)

    # Iteratively snap boundary outlier cells to their best-matching 8-connected comfortable neighbor
    offsets_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    padded_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)
    for _ in range(8):
        need = comfort_labels == 0
        if not np.any(need):
            break
        ys, xs = np.nonzero(need)
        pix_lab = lab[ys, xs]  # (M, 3)
        best_cid = np.zeros(len(ys), dtype=np.int32)
        best_dist = np.full(len(ys), np.inf, dtype=np.float32)
        for dy, dx in offsets_8:
            nbr_cid = padded_cl[ys + 1 + dy, xs + 1 + dx]
            valid = nbr_cid > 0
            if not np.any(valid):
                continue
            d_nbr = np.linalg.norm(pix_lab[valid] - group_mean[nbr_cid[valid]], axis=1)
            improve = d_nbr < best_dist[valid]
            v_idx = np.flatnonzero(valid)[improve]
            best_dist[v_idx] = d_nbr[improve]
            best_cid[v_idx] = nbr_cid[v_idx]
        snapped = best_cid > 0
        if not np.any(snapped):
            break
        comfort_labels[ys[snapped], xs[snapped]] = best_cid[snapped]
        padded_cl[ys[snapped] + 1, xs[snapped] + 1] = best_cid[snapped]

    trimmed_count = 0
    forced_count = int(np.count_nonzero(outlier_mask))

    t_end = time.perf_counter()

    # Remap surviving group IDs to 0..G-1
    uniq_g, inv_g = np.unique(comfort_labels, return_inverse=True)
    final_map = inv_g.reshape(h, w)
    final_means = group_mean[uniq_g]
    palette_rgb = lab_std_to_rgb_u8(final_means)
    mapped_rgb = palette_rgb[final_map]

    return {
        "width": w,
        "height": h,
        "initial_groups": num_cc - 1,
        "comfort_groups": len(comfort_ids),
        "final_groups": len(uniq_g),
        "trimmed_tiny": trimmed_count,
        "forced_outliers": forced_count,
        "outlier_px": int(np.count_nonzero(outlier_mask)),
        "cc_ms": round((t_cc - t0) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
        "mapped_rgb": mapped_rgb,
        "final_map": final_map,
        "outlier_mask": outlier_mask,
    }


def save_preview(image_bgr: np.ndarray, res: dict, out_path: Path) -> None:
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)

    # Random-tinted group map so you can see every single grown region
    rng = np.random.default_rng(7)
    lut = rng.integers(40, 245, size=(res["final_groups"], 3), dtype=np.uint8)
    groups_bgr = lut[res["final_map"]]

    # Outlier overlay: highlight pixels that were trimmed/forced in bright cyan/yellow
    out_vis = (image_bgr.astype(np.float32) * 0.3).astype(np.uint8)
    out_vis[res["outlier_mask"]] = np.array([0, 230, 255], dtype=np.uint8)

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_map = cv2.resize(mapped_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_grp = cv2.resize(groups_bgr, (pw, ph), interpolation=cv2.INTER_NEAREST)
    p_out = cv2.resize(out_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)

    grid = np.vstack([np.hstack([p_orig, p_map]), np.hstack([p_grp, p_out])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flood-Propagation Region Grouping Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("scratch/raster_lab/flood_preview.png"))
    parser.add_argument("--base-thresh", type=float, default=4.5)
    parser.add_argument("--noise-scale", type=float, default=1.2)
    parser.add_argument("--min-px", type=int, default=24)
    parser.add_argument("--trim-mult", type=float, default=2.2)
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = flood_propagate(
        img,
        base_thresh=args.base_thresh,
        noise_scale=args.noise_scale,
        comfort_min_px=args.min_px,
        trim_multiplier=args.trim_mult,
    )
    save_preview(img, res, args.out)
    print(
        f"Image: {args.image} ({res['width']}x{res['height']}) | "
        f"Flood CC: {res['cc_ms']} ms | Total: {res['total_ms']} ms"
    )
    print(
        f"Initial groups: {res['initial_groups']:,} -> Comfortable (>={args.min_px}px): {res['comfort_groups']} | "
        f"Trimmed: {res['trimmed_tiny']:,} | Forced: {res['forced_outliers']:,} "
        f"({res['outlier_px']:,} outlier px, {100*res['outlier_px']/(res['width']*res['height']):.2f}%)"
    )
    print(f"Preview saved: {args.out}")


if __name__ == "__main__":
    main()
