"""Thin-Wall-Agnostic N-Pixel Radius Random-Sample Grouping Lab.

For every pixel, randomly samples `n_samples` neighbors inside a disk of `radius`
pixels—ignoring thin walls/outlines in between—and merges matching pairs via
vectorized Union-Find.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/radius_sample_lab.py scratch/raster_lab/cel-shading_13.jpg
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


def lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    arr = lab_std[:, None, :] if lab_std.ndim == 2 else lab_std
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(lab_std.shape)


def _union_find_edges(n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> np.ndarray:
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


def run_radius_sample(
    image_bgr: np.ndarray,
    radius: int = 6,
    n_samples: int = 12,
    thresh: float = 4.5,
    min_px: int = 16,
    rng_seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    lab = bgr_to_lab_std(image_bgr)
    rng = np.random.default_rng(rng_seed)

    # Precompute all valid (dy, dx) offsets inside disk of `radius` (excluding (0, 0))
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if 0 < (dy * dy + dx * dx) <= radius * radius
    ]
    off_arr = np.array(offsets, dtype=np.int32)  # (M, 2)

    ys_grid, xs_grid = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")
    node_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)

    u_parts = []
    v_parts = []

    # Sample `n_samples` random disk offsets per pixel (vectorized)
    for _ in range(n_samples):
        pick = rng.integers(0, len(off_arr), size=(h, w))
        dy = off_arr[pick, 0]
        dx = off_arr[pick, 1]
        ny = np.clip(ys_grid + dy, 0, h - 1)
        nx = np.clip(xs_grid + dx, 0, w - 1)
        d = np.linalg.norm(lab - lab[ny, nx], axis=-1)
        ok = (d <= thresh) & ((ny != ys_grid) | (nx != xs_grid))
        u_parts.append(node_ids[ok])
        v_parts.append(node_ids[ny[ok], nx[ok]])

    edge_u = np.concatenate(u_parts)
    edge_v = np.concatenate(v_parts)
    roots = _union_find_edges(h * w, edge_u, edge_v)
    _, inv_cc = np.unique(roots, return_inverse=True)
    labels = (inv_cc + 1).reshape(h, w).astype(np.int32)
    num_cc = int(labels.max()) + 1
    t_cc = time.perf_counter()

    flat_lbl = labels.ravel()
    flat_lab = lab.reshape(-1, 3)
    counts = np.bincount(flat_lbl, minlength=num_cc)
    is_comfort = counts >= min_px
    is_comfort[0] = False

    sum_l = np.bincount(flat_lbl, weights=flat_lab[:, 0], minlength=num_cc)
    sum_a = np.bincount(flat_lbl, weights=flat_lab[:, 1], minlength=num_cc)
    sum_b = np.bincount(flat_lbl, weights=flat_lab[:, 2], minlength=num_cc)
    safe_cnt = np.maximum(counts, 1)
    group_mean = np.stack([sum_l / safe_cnt, sum_a / safe_cnt, sum_b / safe_cnt], axis=1).astype(np.float32)

    # Per-cell outlier AA detection & absolution:
    # Check if an outlier pixel lies on the linear segment between two touching comfortable groups A and B.
    tiny_mask = ~is_comfort[labels]
    comfort_labels = np.where(tiny_mask, 0, labels)
    aa_absolved_mask = np.zeros((h, w), dtype=bool)
    offsets_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    padded_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)

    for pass_i in range(8):
        need = comfort_labels == 0
        if not np.any(need):
            break
        ys, xs = np.nonzero(need)
        pix_lab = lab[ys, xs]  # (M, 3)

        # Gather up to 2 distinct touching comfortable neighbor groups (best and second-best)
        best_cid = np.zeros(len(ys), dtype=np.int32)
        best_dist = np.full(len(ys), np.inf, dtype=np.float32)
        second_cid = np.zeros(len(ys), dtype=np.int32)
        second_dist = np.full(len(ys), np.inf, dtype=np.float32)

        for dy, dx in offsets_8:
            nbr_cid = padded_cl[ys + 1 + dy, xs + 1 + dx]
            valid = nbr_cid > 0
            if not np.any(valid):
                continue
            v_idx = np.flatnonzero(valid)
            nc = nbr_cid[v_idx]
            d_nbr = np.linalg.norm(pix_lab[v_idx] - group_mean[nc], axis=1)

            # Update best & second-best distinct neighbor groups
            better1 = d_nbr < best_dist[v_idx]
            b1_idx = v_idx[better1]
            # Demote old best to second if different cid
            diff_old = best_cid[b1_idx] != nc[better1]
            demote_idx = b1_idx[diff_old]
            second_cid[demote_idx] = best_cid[demote_idx]
            second_dist[demote_idx] = best_dist[demote_idx]
            best_cid[b1_idx] = nc[better1]
            best_dist[b1_idx] = d_nbr[better1]

            # Check second-best for non-better1 that have a different cid
            not_b1 = v_idx[~better1]
            nc_nb1 = nc[~better1]
            d_nb1 = d_nbr[~better1]
            better2 = (nc_nb1 != best_cid[not_b1]) & (d_nb1 < second_dist[not_b1])
            b2_idx = not_b1[better2]
            second_cid[b2_idx] = nc_nb1[better2]
            second_dist[b2_idx] = d_nb1[better2]

        snapped = best_cid > 0
        if not np.any(snapped):
            break

        # Do NOT melt non-AA pixels that strongly contrast with their best neighbor (keep real thin highlights/lines!)
        has_two = snapped & (second_cid > 0)
        is_aa_step = np.zeros(len(ys), dtype=bool)
        if np.any(has_two):
            idx2 = np.flatnonzero(has_two)
            A = group_mean[best_cid[idx2]]
            B = group_mean[second_cid[idx2]]
            P = pix_lab[idx2]
            AB = B - A
            ab2 = np.sum(AB * AB, axis=1) + 1e-6
            t = np.clip(np.sum((P - A) * AB, axis=1) / ab2, 0.0, 1.0)
            proj = A + t[:, None] * AB
            perp = np.linalg.norm(P - proj, axis=1)
            is_aa = (perp <= 5.0) & (t > 0.05) & (t < 0.95)
            aa_idx = idx2[is_aa]
            is_aa_step[aa_idx] = True
            aa_absolved_mask[ys[aa_idx], xs[aa_idx]] = True

        # Only snap if it's AA, OR close in color (<= 8.0), OR a 1-2px isolated dot
        orig_lbls = labels[ys, xs]
        orig_area = counts[orig_lbls]
        allow_melt = snapped & (is_aa_step | (best_dist <= 8.0) | (orig_area <= 2))
        if not np.any(allow_melt):
            break
        comfort_labels[ys[allow_melt], xs[allow_melt]] = best_cid[allow_melt]
        padded_cl[ys[allow_melt] + 1, xs[allow_melt] + 1] = best_cid[allow_melt]

    # Any remaining unmelted pixels (>= 3px non-AA high-contrast thin features) keep their original group!
    still_protected = comfort_labels == 0
    if np.any(still_protected):
        comfort_labels[still_protected] = labels[still_protected]

    t_end = time.perf_counter()
    uniq_g, inv_g = np.unique(comfort_labels, return_inverse=True)
    final_map = inv_g.reshape(h, w)
    palette_rgb = lab_std_to_rgb_u8(group_mean[uniq_g])
    mapped_rgb = palette_rgb[final_map]

    return {
        "width": w,
        "height": h,
        "initial_groups": num_cc - 1,
        "final_groups": len(uniq_g),
        "outlier_px": int(np.count_nonzero(tiny_mask)),
        "aa_px": int(np.count_nonzero(aa_absolved_mask)),
        "cc_ms": round((t_cc - t0) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
        "mapped_rgb": mapped_rgb,
        "final_map": final_map,
        "outlier_mask": tiny_mask,
        "aa_mask": aa_absolved_mask,
    }


def save_preview(image_bgr: np.ndarray, res: dict, out_path: Path) -> None:
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)

    rng = np.random.default_rng(7)
    lut = rng.integers(40, 245, size=(res["final_groups"], 3), dtype=np.uint8)
    groups_bgr = lut[res["final_map"]]

    out_vis = (image_bgr.astype(np.float32) * 0.3).astype(np.uint8)
    non_aa = res["outlier_mask"] & (~res["aa_mask"])
    out_vis[res["aa_mask"]] = np.array([255, 220, 0], dtype=np.uint8)  # Cyan = AA absolved
    out_vis[non_aa] = np.array([0, 180, 255], dtype=np.uint8)        # Orange = Non-AA real outliers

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
    parser = argparse.ArgumentParser(description="Thin-Wall-Agnostic N-Radius Random Sample Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("scratch/raster_lab/radius_sample_preview.png"))
    parser.add_argument("--radius", type=int, default=6)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--thresh", type=float, default=4.5)
    parser.add_argument("--min-px", type=int, default=16)
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_radius_sample(img, radius=args.radius, n_samples=args.samples, thresh=args.thresh, min_px=args.min_px)
    save_preview(img, res, args.out)
    print(
        f"Image: {args.image} ({res['width']}x{res['height']}) | "
        f"Radius={args.radius}px, Samples={args.samples}, Thresh={args.thresh} | "
        f"UF: {res['cc_ms']} ms | Total: {res['total_ms']} ms"
    )
    print(
        f"Initial: {res['initial_groups']:,} -> Final groups: {res['final_groups']:,} | "
        f"Outliers: {res['outlier_px']:,} ({100*res['outlier_px']/(res['width']*res['height']):.2f}%) | "
        f"AA absolved: {res['aa_px']:,}"
    )
    print(f"Preview saved: {args.out}")


if __name__ == "__main__":
    main()
