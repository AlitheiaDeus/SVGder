"""Quadtree Detail-Adaptive Flood-Propagation Lab.

1. Recursively quadsects the image until each zone has uniform detail/noise
   (or reaches min_box=4px).
2. Big zones (quiet chonk) get looser grouping & larger speckle cleanup.
   Small zones (fine detail: eyes, fingers, text, linework) get tighter grouping
   & tiny min-px so highlights and thin lines are NOT dropped or merged.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/quad_flood_lab.py scratch/raster_lab/cel-shading_13.jpg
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


def build_quadtree_maps(
    lab: np.ndarray,
    min_box: int = 4,
    max_box: int = 128,
    detail_var_thresh: float = 12.0,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Quadsect the image based on local 2nd-derivative detail/edge energy.

    Returns:
        box_size_map: (H, W) float32 with each pixel's leaf box side length (4..128).
        leaves: list of (x0, y0, x1, y1) leaf rectangles for visualization.
    """
    h, w = lab.shape[:2]
    # 2nd-derivative (Laplacian) energy: 0 on flat AND 0 on smooth gradients; high on edges & fine detail
    lap_x = np.abs(2.0 * lab[:, 1:-1, :] - lab[:, :-2, :] - lab[:, 2:, :])
    lap_y = np.abs(2.0 * lab[1:-1, :, :] - lab[:-2, :, :] - lab[2:, :, :])
    lap_e = np.zeros((h, w), dtype=np.float32)
    lap_e[:, 1:-1] += np.linalg.norm(lap_x, axis=-1)
    lap_e[1:-1, :] += np.linalg.norm(lap_y, axis=-1)

    # Integral image for O(1) per-box mean & variance of detail energy
    integ = cv2.integral(lap_e)
    integ_sq = cv2.integral(lap_e * lap_e)

    box_size_map = np.zeros((h, w), dtype=np.float32)
    leaves: list[tuple[int, int, int, int]] = []

    def rect_stats(x0: int, y0: int, x1: int, y1: int) -> tuple[float, float]:
        area = max(1, (x1 - x0) * (y1 - y0))
        s1 = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
        s2 = integ_sq[y1, x1] - integ_sq[y0, x1] - integ_sq[y1, x0] + integ_sq[y0, x0]
        mean = s1 / area
        std = float(np.sqrt(max(0.0, s2 / area - mean * mean)))
        return float(mean), std

    stack = [(0, 0, w, h)]
    while stack:
        x0, y0, x1, y1 = stack.pop()
        bw, bh = x1 - x0, y1 - y0
        side = max(bw, bh)
        mean_e, std_e = rect_stats(x0, y0, x1, y1)
        # Split if larger than max_box, OR if not at min_box and detail/variance is high
        should_split = side > max_box or (
            side > min_box and (std_e > detail_var_thresh or mean_e > detail_var_thresh * 0.85)
        )
        if should_split and bw >= 2 and bh >= 2:
            mx = x0 + bw // 2
            my = y0 + bh // 2
            if mx > x0 and my > y0:
                stack.append((x0, y0, mx, my))
            if x1 > mx and my > y0:
                stack.append((mx, y0, x1, my))
            if mx > x0 and y1 > my:
                stack.append((x0, my, mx, y1))
            if x1 > mx and y1 > my:
                stack.append((mx, my, x1, y1))
        else:
            box_size_map[y0:y1, x0:x1] = float(side)
            leaves.append((x0, y0, x1, y1))

    return box_size_map, leaves


def run_quad_flood(image_bgr: np.ndarray, min_box: int = 4, max_box: int = 128) -> dict:
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    lab = bgr_to_lab_std(image_bgr)

    # 1. Quadtree detail map
    box_map, leaves = build_quadtree_maps(lab, min_box=min_box, max_box=max_box)
    # Normalized zone scale s in [0, 1]: 0 = tiny 4x4 fine-detail zone, 1 = huge 128x128 chonk zone
    zone_scale = np.clip((np.log2(np.maximum(box_map, min_box)) - np.log2(min_box)) / max(1.0, np.log2(max_box) - np.log2(min_box)), 0.0, 1.0)

    # Smooth zone_scale slightly so boundaries between quad boxes don't create artificial seams
    zone_scale = cv2.GaussianBlur(zone_scale, (5, 5), 1.0)

    # Adaptive color threshold: 2.2 in fine-detail zones, up to 3.4 in big flat chonk
    thresh_map = 2.2 + zone_scale * 1.2

    # 2. 8-connected neighbor acceptance with vector consistency
    v_h = lab[:, 1:, :] - lab[:, :-1, :]
    v_v = lab[1:, :, :] - lab[:-1, :, :]
    d_h = np.linalg.norm(v_h, axis=-1)
    d_v = np.linalg.norm(v_v, axis=-1)
    t_h = np.minimum(thresh_map[:, 1:], thresh_map[:, :-1])
    t_v = np.minimum(thresh_map[1:, :], thresh_map[:-1, :])

    v_hp = np.pad(v_h[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")
    v_hn = np.pad(v_h[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")
    cons_h = (np.minimum(np.linalg.norm(v_h - v_hp, axis=-1), np.linalg.norm(v_h - v_hn, axis=-1)) <= t_h * 1.4) & (
        np.maximum(np.linalg.norm(v_hp, axis=-1), np.linalg.norm(v_hn, axis=-1)) <= t_h * 2.2
    )

    v_vp = np.pad(v_v[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
    v_vn = np.pad(v_v[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
    cons_v = (np.minimum(np.linalg.norm(v_v - v_vp, axis=-1), np.linalg.norm(v_v - v_vn, axis=-1)) <= t_v * 1.4) & (
        np.maximum(np.linalg.norm(v_vp, axis=-1), np.linalg.norm(v_vn, axis=-1)) <= t_v * 2.2
    )

    v_d1 = lab[1:, 1:, :] - lab[:-1, :-1, :]
    v_d2 = lab[1:, :-1, :] - lab[:-1, 1:, :]
    d_d1 = np.linalg.norm(v_d1, axis=-1)
    d_d2 = np.linalg.norm(v_d2, axis=-1)
    t_d1 = np.minimum(thresh_map[1:, 1:], thresh_map[:-1, :-1])
    t_d2 = np.minimum(thresh_map[1:, :-1], thresh_map[:-1, 1:])

    v_d1p = np.pad(v_d1[:-1, :-1, :], ((1, 0), (1, 0), (0, 0)), mode="edge")
    v_d1n = np.pad(v_d1[1:, 1:, :], ((0, 1), (0, 1), (0, 0)), mode="edge")
    cons_d1 = (np.minimum(np.linalg.norm(v_d1 - v_d1p, axis=-1), np.linalg.norm(v_d1 - v_d1n, axis=-1)) <= t_d1 * 1.4) & (
        np.maximum(np.linalg.norm(v_d1p, axis=-1), np.linalg.norm(v_d1n, axis=-1)) <= t_d1 * 2.2
    )

    v_d2p = np.pad(v_d2[:-1, 1:, :], ((1, 0), (0, 1), (0, 0)), mode="edge")
    v_d2n = np.pad(v_d2[1:, :-1, :], ((0, 1), (1, 0), (0, 0)), mode="edge")
    cons_d2 = (np.minimum(np.linalg.norm(v_d2 - v_d2p, axis=-1), np.linalg.norm(v_d2 - v_d2n, axis=-1)) <= t_d2 * 1.4) & (
        np.maximum(np.linalg.norm(v_d2p, axis=-1), np.linalg.norm(v_d2n, axis=-1)) <= t_d2 * 2.2
    )

    pass_h = (d_h <= t_h) & cons_h
    pass_v = (d_v <= t_v) & cons_v
    pass_d1 = (d_d1 <= t_d1) & cons_d1
    pass_d2 = (d_d2 <= t_d2) & cons_d2

    node_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    edge_u = np.concatenate([
        node_ids[:, :-1][pass_h],
        node_ids[:-1, :][pass_v],
        node_ids[:-1, :-1][pass_d1],
        node_ids[:-1, 1:][pass_d2],
    ])
    edge_v = np.concatenate([
        node_ids[:, 1:][pass_h],
        node_ids[1:, :][pass_v],
        node_ids[1:, 1:][pass_d1],
        node_ids[1:, :-1][pass_d2],
    ])

    roots = _union_find_edges(h * w, edge_u, edge_v)
    _, inv_cc = np.unique(roots, return_inverse=True)
    labels = (inv_cc + 1).reshape(h, w).astype(np.int32)
    num_cc = int(labels.max()) + 1

    # 3. Zone-adaptive comfort floor: tiny detail zones keep even 3px eye highlights; chonk zones absorb <20px specks
    flat_lbl = labels.ravel()
    flat_lab = lab.reshape(-1, 3)
    counts = np.bincount(flat_lbl, minlength=num_cc)
    sum_zone = np.bincount(flat_lbl, weights=zone_scale.ravel(), minlength=num_cc)
    mean_zone = sum_zone / np.maximum(counts, 1)
    # Required area scales from 2px (fine detail) up to 16px (big flat chonk)
    req_area = 2.0 + mean_zone * 14.0
    is_comfort = counts >= req_area
    is_comfort[0] = False

    sum_l = np.bincount(flat_lbl, weights=flat_lab[:, 0], minlength=num_cc)
    sum_a = np.bincount(flat_lbl, weights=flat_lab[:, 1], minlength=num_cc)
    sum_b = np.bincount(flat_lbl, weights=flat_lab[:, 2], minlength=num_cc)
    safe_cnt = np.maximum(counts, 1)
    group_mean = np.stack([sum_l / safe_cnt, sum_a / safe_cnt, sum_b / safe_cnt], axis=1).astype(np.float32)

    # 4. Per-cell outlier snapping into closest adjacent comfortable group
    tiny_mask = ~is_comfort[labels]
    comfort_labels = np.where(tiny_mask, 0, labels)
    offsets_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    padded_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)
    for _ in range(8):
        need = comfort_labels == 0
        if not np.any(need):
            break
        ys, xs = np.nonzero(need)
        pix_lab = lab[ys, xs]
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

    t_end = time.perf_counter()

    uniq_g, inv_g = np.unique(comfort_labels, return_inverse=True)
    final_map = inv_g.reshape(h, w)
    palette_rgb = lab_std_to_rgb_u8(group_mean[uniq_g])
    mapped_rgb = palette_rgb[final_map]

    return {
        "width": w,
        "height": h,
        "leaves": leaves,
        "comfort_groups": int(np.count_nonzero(is_comfort)),
        "final_groups": len(uniq_g),
        "outlier_px": int(np.count_nonzero(tiny_mask)),
        "total_ms": round((t_end - t0) * 1000.0, 1),
        "mapped_rgb": mapped_rgb,
        "final_map": final_map,
    }


def save_preview(image_bgr: np.ndarray, res: dict, out_path: Path) -> None:
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)

    rng = np.random.default_rng(7)
    lut = rng.integers(40, 245, size=(res["final_groups"], 3), dtype=np.uint8)
    groups_bgr = lut[res["final_map"]]

    quad_vis = (image_bgr.astype(np.float32) * 0.45).astype(np.uint8)
    for x0, y0, x1, y1 in res["leaves"]:
        cv2.rectangle(quad_vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 160), 1)

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_map = cv2.resize(mapped_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_quad = cv2.resize(quad_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
    p_grp = cv2.resize(groups_bgr, (pw, ph), interpolation=cv2.INTER_NEAREST)

    grid = np.vstack([np.hstack([p_orig, p_map]), np.hstack([p_quad, p_grp])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quadtree Detail-Adaptive Flood Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("scratch/raster_lab/quad_flood_preview.png"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_quad_flood(img)
    save_preview(img, res, args.out)
    print(
        f"Image: {args.image} ({res['width']}x{res['height']}) | "
        f"Quad leaves: {len(res['leaves']):,} | Groups: {res['final_groups']:,} | "
        f"Outlier px: {res['outlier_px']:,} ({100*res['outlier_px']/(res['width']*res['height']):.2f}%) | "
        f"Total: {res['total_ms']} ms"
    )
    print(f"Preview saved: {args.out}")


if __name__ == "__main__":
    main()
