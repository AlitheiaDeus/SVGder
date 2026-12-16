"""Thin-Wall-Agnostic N-Pixel Radius Random-Sample Grouping Lab.

For every pixel, randomly samples `n_samples` neighbors inside a disk of `radius`
pixels—ignoring thin walls/outlines in between—and merges matching pairs via
vectorized Union-Find.

Run:
    .venv\\Scripts\\python.exe research/celmite_lab/radius_sample_lab.py research/celmite_lab/cel-shading_13.jpg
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


def morphological_de_aa(lab: np.ndarray, edge_range_thresh: float = 12.0) -> np.ndarray:
    """Kramer-Bruckner edge De-AA: on steep edges only, snap pixel to closer 3x3 dark/bright extreme pixel."""
    h, w = lab.shape[:2]
    L = lab[..., 0]
    p_lab = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    p_L = p_lab[..., 0]

    # Gather all 8 neighbors' L and Lab
    nbr_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    nbr_L = np.stack([p_L[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] for dy, dx in nbr_offsets], axis=0)
    min_idx = np.argmin(nbr_L, axis=0)
    max_idx = np.argmax(nbr_L, axis=0)
    min_L = np.take_along_axis(nbr_L, min_idx[None, ...], axis=0)[0]
    max_L = np.take_along_axis(nbr_L, max_idx[None, ...], axis=0)[0]

    is_steep = (max_L - min_L) > edge_range_thresh
    if not np.any(is_steep):
        return lab

    nbr_Lab = np.stack([p_lab[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] for dy, dx in nbr_offsets], axis=0)  # (8, H, W, 3)
    ys, xs = np.nonzero(is_steep)
    pick_dark = (L[ys, xs] - min_L[ys, xs]) <= (max_L[ys, xs] - L[ys, xs])
    chosen_nbr = np.where(pick_dark, min_idx[ys, xs], max_idx[ys, xs])

    out = lab.copy()
    out[ys, xs] = nbr_Lab[chosen_nbr, ys, xs]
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
    radius: int = 4,
    thresh: float = 2.8,
    loose_mult: float = 2.0,
) -> dict:
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    lab = morphological_de_aa(bgr_to_lab_std(image_bgr))

    # Full half-disk offsets inside `radius` (checks 100% of the disk, each pair once, zero randomness)
    offsets = [
        (dy, dx)
        for dy in range(0, radius + 1)
        for dx in range(-radius, radius + 1)
        if (dy > 0 or dx > 0) and (dy * dy + dx * dx) <= radius * radius
    ]

    node_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    u_parts = []
    v_parts = []

    for dy, dx in offsets:
        y0_s, y1_s = 0, h - dy
        x0_s = max(0, -dx)
        x1_s = min(w, w - dx)
        d = np.linalg.norm(lab[y0_s:y1_s, x0_s:x1_s] - lab[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx], axis=-1)
        ok = d <= thresh
        if np.any(ok):
            u_parts.append(node_ids[y0_s:y1_s, x0_s:x1_s][ok])
            v_parts.append(node_ids[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx][ok])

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

    # Connectivity / edge-cleanliness check instead of pure volume threshold:
    # Count how many 8-connected neighbors share the same label (dense/straight features have high connectivity;
    # spaced-out confetti/jagged noise has low connectivity).
    padded_lbl = np.pad(labels, 1, mode="constant", constant_values=0)
    same_nbrs = np.zeros((h, w), dtype=np.float32)
    for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
        same_nbrs += (padded_lbl[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] == labels).astype(np.float32)
    mean_conn = np.bincount(flat_lbl, weights=same_nbrs.ravel(), minlength=num_cc) / np.maximum(counts, 1)

    # A group is "comfortable" if it's >= 4px AND well-connected (mean_conn >= 2.0) OR >= 16px
    is_comfort = ((counts >= 4) & (mean_conn >= 2.0)) | (counts >= 16)
    is_comfort[0] = False

    sum_l = np.bincount(flat_lbl, weights=flat_lab[:, 0], minlength=num_cc)
    sum_a = np.bincount(flat_lbl, weights=flat_lab[:, 1], minlength=num_cc)
    sum_b = np.bincount(flat_lbl, weights=flat_lab[:, 2], minlength=num_cc)
    safe_cnt = np.maximum(counts, 1)
    group_mean = np.stack([sum_l / safe_cnt, sum_a / safe_cnt, sum_b / safe_cnt], axis=1).astype(np.float32)

    # Missing step between 3 and 4:
    # Pass 3.5: Loosened threshold multiplier against touching comfortable group means
    tiny_mask = ~is_comfort[labels]
    comfort_labels = np.where(tiny_mask, 0, labels)
    offsets_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    loose_thresh = thresh * loose_mult
    padded_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)
    loosened_merged = 0
    for _ in range(4):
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
            v_idx = np.flatnonzero(valid)
            d_nbr = np.linalg.norm(pix_lab[v_idx] - group_mean[nbr_cid[v_idx]], axis=1)
            improve = d_nbr < best_dist[v_idx]
            b_idx = v_idx[improve]
            best_dist[b_idx] = d_nbr[improve]
            best_cid[b_idx] = nbr_cid[v_idx][improve]
        ok_loose = (best_cid > 0) & (best_dist <= loose_thresh)
        if not np.any(ok_loose):
            break
        loosened_merged += int(np.count_nonzero(ok_loose))
        comfort_labels[ys[ok_loose], xs[ok_loose]] = best_cid[ok_loose]
        padded_cl[ys[ok_loose] + 1, xs[ok_loose] + 1] = best_cid[ok_loose]

    # Pass 3.75a: Link broken thin-line outlier pixels to EACH OTHER (outlier <-> outlier, never merging comfort groups!)
    # This heals fragmented 1-2px dark outlines (like c3_groups) into continuous groups before Step 4.
    rem_mask = comfort_labels == 0
    if np.any(rem_mask):
        chain_thresh = thresh * 2.5
        rem_u, rem_v = [], []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            y0_s, y1_s = 0, h - dy
            x0_s = max(0, -dx)
            x1_s = min(w, w - dx)
            both_rem = rem_mask[y0_s:y1_s, x0_s:x1_s] & rem_mask[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx]
            if not np.any(both_rem):
                continue
            d_b = np.linalg.norm(
                lab[y0_s:y1_s, x0_s:x1_s][both_rem] - lab[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx][both_rem],
                axis=-1,
            )
            ok_b = d_b <= chain_thresh
            if np.any(ok_b):
                rem_u.append(node_ids[y0_s:y1_s, x0_s:x1_s][both_rem][ok_b])
                rem_v.append(node_ids[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx][both_rem][ok_b])
        if rem_u:
            b_roots = _union_find_edges(h * w, np.concatenate(rem_u), np.concatenate(rem_v))
            _, b_inv = np.unique(b_roots, return_inverse=True)
            b_flat = np.where(rem_mask, (b_inv + 1).reshape(h, w), 0).ravel()
            b_cnts = np.bincount(b_flat)
            promoted = b_cnts >= 6
            promoted[0] = False
            if np.any(promoted):
                offset_id = int(len(group_mean))
                prom_ids = np.flatnonzero(promoted)
                b_sum_l = np.bincount(b_flat, weights=flat_lab[:, 0], minlength=len(b_cnts))
                b_sum_a = np.bincount(b_flat, weights=flat_lab[:, 1], minlength=len(b_cnts))
                b_sum_b = np.bincount(b_flat, weights=flat_lab[:, 2], minlength=len(b_cnts))
                prom_means = np.stack(
                    [b_sum_l[prom_ids] / b_cnts[prom_ids], b_sum_a[prom_ids] / b_cnts[prom_ids], b_sum_b[prom_ids] / b_cnts[prom_ids]],
                    axis=1,
                ).astype(np.float32)
                group_mean = np.vstack([group_mean, prom_means])
                prom_remap = np.zeros(len(b_cnts), dtype=np.int32)
                prom_remap[prom_ids] = np.arange(offset_id, offset_id + len(prom_ids), dtype=np.int32)
                add_mask = prom_remap[b_flat].reshape(h, w)
                take_prom = add_mask > 0
                comfort_labels[take_prom] = add_mask[take_prom]

    # Pass 3.75b: Patch gaps WITHIN the same group ONLY for low-contrast interior specks (<= 1.5 * thresh)
    # Never let a big bulk group swallow a contrasting thin line sitting between two sides of the bulk!
    bridge_thresh = thresh * 1.5
    for _ in range(2):
        rem_mask = comfort_labels == 0
        if not np.any(rem_mask):
            break
        p_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)
        ys, xs = np.nonzero(rem_mask)
        pix_lab = lab[ys, xs]

        # Check 4 opposite-neighbor pairs around each outlier: (L,R), (U,D), (UL,DR), (UR,DL)
        patched_cid = np.zeros(len(ys), dtype=np.int32)
        for (dy1, dx1), (dy2, dx2) in [
            ((0, -1), (0, 1)),
            ((-1, 0), (1, 0)),
            ((-1, -1), (1, 1)),
            ((-1, 1), (1, -1)),
        ]:
            c1 = p_cl[ys + 1 + dy1, xs + 1 + dx1]
            c2 = p_cl[ys + 1 + dy2, xs + 1 + dx2]
            same_g = (c1 > 0) & (c1 == c2) & (patched_cid == 0)
            if not np.any(same_g):
                continue
            sg_idx = np.flatnonzero(same_g)
            g_ids = c1[sg_idx]
            d_g = np.linalg.norm(pix_lab[sg_idx] - group_mean[g_ids], axis=1)
            ok = d_g <= bridge_thresh
            patched_cid[sg_idx[ok]] = g_ids[ok]

        take = patched_cid > 0
        if not np.any(take):
            break
        comfort_labels[ys[take], xs[take]] = patched_cid[take]

    # Step 4: Best-first (distance-bucketed) outlier propagation + AA absolution!
    # Tight buckets propagate down dark/bright outlier branches before looser snaps touch sideways fills.
    aa_absolved_mask = np.zeros((h, w), dtype=bool)
    padded_cl = np.pad(comfort_labels, 1, mode="constant", constant_values=0)
    dist_buckets = [2.0, 3.5, 5.5, 8.5, 13.0, 20.0, 35.0, 1e6]

    for b_lim in dist_buckets:
        for _ in range(6):
            need = comfort_labels == 0
            if not np.any(need):
                break
            ys, xs = np.nonzero(need)
            pix_lab = lab[ys, xs]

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

                better1 = d_nbr < best_dist[v_idx]
                b1_idx = v_idx[better1]
                diff_old = best_cid[b1_idx] != nc[better1]
                demote_idx = b1_idx[diff_old]
                second_cid[demote_idx] = best_cid[demote_idx]
                second_dist[demote_idx] = best_dist[demote_idx]
                best_cid[b1_idx] = nc[better1]
                best_dist[b1_idx] = d_nbr[better1]

                not_b1 = v_idx[~better1]
                nc_nb1 = nc[~better1]
                d_nb1 = d_nbr[~better1]
                better2 = (nc_nb1 != best_cid[not_b1]) & (d_nb1 < second_dist[not_b1])
                b2_idx = not_b1[better2]
                second_cid[b2_idx] = nc_nb1[better2]
                second_dist[b2_idx] = d_nb1[better2]

            snapped = (best_cid > 0) & (best_dist <= b_lim)
            if not np.any(snapped):
                break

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

            # Protect >= 4px non-AA high-contrast features on loose buckets
            orig_lbls = labels[ys, xs]
            orig_area = counts[orig_lbls]
            allow_melt = snapped & (is_aa_step | (best_dist <= 8.0) | (orig_area <= 3))
            if not np.any(allow_melt):
                break
            comfort_labels[ys[allow_melt], xs[allow_melt]] = best_cid[allow_melt]
            padded_cl[ys[allow_melt] + 1, xs[allow_melt] + 1] = best_cid[allow_melt]

    still_protected = comfort_labels == 0
    if np.any(still_protected):
        comfort_labels[still_protected] = labels[still_protected]

    # Step 4.5: Pressure-Pop & AA-Sliver Absolution (3 passes)
    # 1. If a small group S (< 35px) is under high area pressure from adjacent tiles
    #    (neighbor_area / area(S) >= 15) AND is reasonably close in color (best_d <= 15.0),
    #    pop S into its closest large neighbor (spares high-contrast eye dots & dark lines!).
    # 2. If S (< 60px) sits on the linear A -> B AA segment (perp <= 6.5), snap to closer of A or B.
    rmap_s = comfort_labels.copy()
    for _ in range(3):
        u_g, inv_u = np.unique(rmap_s, return_inverse=True)
        rmap_s = inv_u.reshape(h, w).astype(np.int32)
        n_g = len(u_g)
        g_cnts = np.bincount(rmap_s.ravel(), minlength=n_g)
        safe_gc = np.maximum(g_cnts, 1)
        g_means = np.stack(
            [
                np.bincount(rmap_s.ravel(), weights=flat_lab[:, 0], minlength=n_g) / safe_gc,
                np.bincount(rmap_s.ravel(), weights=flat_lab[:, 1], minlength=n_g) / safe_gc,
                np.bincount(rmap_s.ravel(), weights=flat_lab[:, 2], minlength=n_g) / safe_gc,
            ],
            axis=1,
        ).astype(np.float32)

        edge_pairs_h = np.stack([rmap_s[:, :-1], rmap_s[:, 1:]], axis=-1)[rmap_s[:, :-1] != rmap_s[:, 1:]]
        edge_pairs_v = np.stack([rmap_s[:-1, :], rmap_s[1:, :]], axis=-1)[rmap_s[:-1, :] != rmap_s[1:, :]]
        all_pairs = np.vstack([edge_pairs_h, edge_pairs_v])
        if len(all_pairs) == 0:
            break
        lo = np.minimum(all_pairs[:, 0], all_pairs[:, 1])
        hi = np.maximum(all_pairs[:, 0], all_pairs[:, 1])
        uniq_pairs, pair_cnts = np.unique(np.stack([lo, hi], axis=1), axis=0, return_counts=True)
        nbrs_of: dict[int, list[tuple[int, int]]] = {}
        for (g1, g2), c in zip(uniq_pairs.tolist(), pair_cnts.tolist()):
            nbrs_of.setdefault(g1, []).append((g2, c))
            nbrs_of.setdefault(g2, []).append((g1, c))

        pop_direct: dict[int, int] = {}
        sliver_to_ab: dict[int, tuple[int, int]] = {}
        for s_id in range(n_g):
            if g_cnts[s_id] >= 60:
                continue
            nbrs = nbrs_of.get(s_id, [])
            if not nbrs:
                continue

            # Pressure check for < 35px specks
            if g_cnts[s_id] < 35:
                big_nbrs = [(n_id, c) for n_id, c in nbrs if g_cnts[n_id] > g_cnts[s_id] * 4]
                if big_nbrs:
                    tot_nbr_area = sum(int(g_cnts[n_id]) for n_id, _ in big_nbrs)
                    pressure = tot_nbr_area / max(1, int(g_cnts[s_id]))
                    if pressure >= 15.0:
                        # Find closest-color large neighbor
                        P = g_means[s_id]
                        best_nid = min((n_id for n_id, _ in big_nbrs), key=lambda nid: float(np.linalg.norm(P - g_means[nid])))
                        best_d = float(np.linalg.norm(P - g_means[best_nid]))
                        if best_d <= 15.0:
                            pop_direct[s_id] = best_nid
                            continue

            # Linear A -> B AA sliver check (generous perp <= 12.0 for < 25px border specks so JPEG ringing pops too)
            adj = [(n_id, c) for n_id, c in nbrs if g_cnts[n_id] >= max(30, int(g_cnts[s_id] * 2))]
            if len(adj) < 2:
                continue
            adj.sort(key=lambda x: -x[1])
            a_id, b_id = adj[0][0], adj[1][0]
            A, B, P = g_means[a_id], g_means[b_id], g_means[s_id]
            AB = B - A
            ab2 = float(np.dot(AB, AB)) + 1e-6
            t = float(np.clip(np.dot(P - A, AB) / ab2, 0.0, 1.0))
            perp = float(np.linalg.norm(P - (A + t * AB)))
            perp_lim = 12.0 if g_cnts[s_id] < 25 else 6.5
            if perp <= perp_lim and 0.02 < t < 0.98:
                sliver_to_ab[s_id] = (a_id, b_id)

        if not pop_direct and not sliver_to_ab:
            break

        if pop_direct:
            # Vectorized LUT for popped groups
            pop_lut = np.arange(n_g, dtype=np.int32)
            for s_id, target_id in pop_direct.items():
                pop_lut[s_id] = target_id
            pop_mask = np.isin(rmap_s, list(pop_direct.keys()))
            aa_absolved_mask[pop_mask] = True
            rmap_s = pop_lut[rmap_s]

        if sliver_to_ab:
            sliver_mask = np.isin(rmap_s, list(sliver_to_ab.keys()))
            sys_y, sys_x = np.nonzero(sliver_mask)
            for y_i, x_i in zip(sys_y.tolist(), sys_x.tolist()):
                s_id = int(rmap_s[y_i, x_i])
                a_id, b_id = sliver_to_ab.get(s_id, (-1, -1))
                if a_id < 0:
                    continue
                pix = lab[y_i, x_i]
                da = float(np.linalg.norm(pix - g_means[a_id]))
                db = float(np.linalg.norm(pix - g_means[b_id]))
                rmap_s[y_i, x_i] = a_id if da <= db else b_id
                aa_absolved_mask[y_i, x_i] = True

    u_g, inv_u = np.unique(rmap_s, return_inverse=True)
    rmap_s = inv_u.reshape(h, w).astype(np.int32)
    n_g = len(u_g)
    g_cnts = np.bincount(rmap_s.ravel(), minlength=n_g)
    safe_gc = np.maximum(g_cnts, 1)
    g_means = np.stack(
        [
            np.bincount(rmap_s.ravel(), weights=flat_lab[:, 0], minlength=n_g) / safe_gc,
            np.bincount(rmap_s.ravel(), weights=flat_lab[:, 1], minlength=n_g) / safe_gc,
            np.bincount(rmap_s.ravel(), weights=flat_lab[:, 2], minlength=n_g) / safe_gc,
        ],
        axis=1,
    ).astype(np.float32)
    # Step 5 (part of Step 1): Settle final grouping by merging touching small/fragmented chunks (< 80px)
    # within ΔE <= 4.0 (while keeping large >= 80px sky/gradient panels separate).
    edge_h = np.stack([rmap_s[:, :-1], rmap_s[:, 1:]], axis=-1)[rmap_s[:, :-1] != rmap_s[:, 1:]]
    edge_v = np.stack([rmap_s[:-1, :], rmap_s[1:, :]], axis=-1)[rmap_s[:-1, :] != rmap_s[1:, :]]
    all_e = np.vstack([edge_h, edge_v]) if (len(edge_h) or len(edge_v)) else np.empty((0, 2), dtype=np.int32)
    if len(all_e) > 0:
        lo_e = np.minimum(all_e[:, 0], all_e[:, 1])
        hi_e = np.maximum(all_e[:, 0], all_e[:, 1])
        u_pairs = np.unique(np.stack([lo_e, hi_e], axis=1), axis=0)
        d_pairs = np.linalg.norm(g_means[u_pairs[:, 0]] - g_means[u_pairs[:, 1]], axis=1)
        merge_pairs = u_pairs[d_pairs <= 4.0]
        if len(merge_pairs) > 0:
            p_arr = np.arange(n_g, dtype=np.int32)

            def _find(x: int) -> int:
                while p_arr[x] != x:
                    p_arr[x] = p_arr[p_arr[x]]
                    x = int(p_arr[x])
                return x

            order_m = np.argsort(d_pairs[d_pairs <= 4.0])
            for g1, g2 in merge_pairs[order_m].tolist():
                r1, r2 = _find(g1), _find(g2)
                if r1 == r2:
                    continue
                if g_cnts[r1] >= 80 and g_cnts[r2] >= 80:
                    continue
                if float(np.linalg.norm(g_means[r1] - g_means[r2])) > 5.0:
                    continue
                keep, drop = (r1, r2) if g_cnts[r1] >= g_cnts[r2] else (r2, r1)
                tot = g_cnts[keep] + g_cnts[drop]
                g_means[keep] = (g_means[keep] * g_cnts[keep] + g_means[drop] * g_cnts[drop]) / max(tot, 1)
                g_cnts[keep] = tot
                p_arr[drop] = keep
            lut_m = np.array([_find(i) for i in range(n_g)], dtype=np.int32)
            rmap_s = lut_m[rmap_s]

    comfort_labels = rmap_s

    t_end = time.perf_counter()
    uniq_g, inv_g = np.unique(comfort_labels, return_inverse=True)
    final_map = inv_g.reshape(h, w)
    # Paint each final group using its exact mean original RGB (unaffected by the L-compression curve)
    flat_rgb = image_bgr[..., ::-1].reshape(-1, 3).astype(np.float32)
    f_flat = final_map.ravel()
    f_cnt = np.maximum(np.bincount(f_flat, minlength=len(uniq_g)), 1)
    palette_rgb = np.stack(
        [
            np.bincount(f_flat, weights=flat_rgb[:, 0], minlength=len(uniq_g)) / f_cnt,
            np.bincount(f_flat, weights=flat_rgb[:, 1], minlength=len(uniq_g)) / f_cnt,
            np.bincount(f_flat, weights=flat_rgb[:, 2], minlength=len(uniq_g)) / f_cnt,
        ],
        axis=1,
    ).clip(0, 255).astype(np.uint8)
    mapped_rgb = palette_rgb[final_map]

    return {
        "width": w,
        "height": h,
        "initial_groups": num_cc - 1,
        "final_groups": len(uniq_g),
        "outlier_px": int(np.count_nonzero(tiny_mask)),
        "loosened_px": loosened_merged,
        "aa_px": int(np.count_nonzero(aa_absolved_mask)),
        "cc_ms": round((t_cc - t0) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
        "mapped_rgb": mapped_rgb,
        "pre_dissolve_map": np.where(tiny_mask, 0, labels),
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


def save_diff_overlay(image_bgr: np.ndarray, res: dict, out_path: Path) -> dict:
    """Compute perceptual & RGB diff metrics and save a visual diff overlay PNG."""
    h, w = res["height"], res["width"]
    mapped_bgr = cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR)

    diff_rgb = np.abs(image_bgr.astype(np.float32) - mapped_bgr.astype(np.float32))
    mean_rgb_diff_pct = 100.0 * float(np.mean(diff_rgb)) / 255.0

    orig_lab = bgr_to_lab_std(image_bgr)
    map_lab = bgr_to_lab_std(mapped_bgr)
    de = np.linalg.norm(orig_lab - map_lab, axis=-1)

    pct_gt_jnd = 100.0 * float(np.mean(de > 2.3))
    pct_gt_5 = 100.0 * float(np.mean(de > 5.0))
    pct_gt_10 = 100.0 * float(np.mean(de > 10.0))

    # Left: 5x amplified RGB diff; Right: perceptual ΔE heatmap overlaid on 25% dimmed original
    amp_diff = np.clip(diff_rgb * 5.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap((np.clip(de / 15.0, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    overlay = (image_bgr.astype(np.float32) * 0.25).astype(np.uint8)
    vis_mask = de > 2.3
    overlay[vis_mask] = heat[vis_mask]

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_amp = cv2.resize(amp_diff, (pw, ph), interpolation=cv2.INTER_AREA)
    p_ov = cv2.resize(overlay, (pw, ph), interpolation=cv2.INTER_NEAREST)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.hstack([p_amp, p_ov]))
    return {
        "mean_rgb_diff_pct": round(mean_rgb_diff_pct, 3),
        "mean_de": round(float(np.mean(de)), 2),
        "p95_de": round(float(np.percentile(de, 95)), 2),
        "pct_gt_jnd": round(pct_gt_jnd, 2),
        "pct_gt_5": round(pct_gt_5, 2),
        "pct_gt_10": round(pct_gt_10, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Thin-Wall-Agnostic Full-Radius Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("research/celmite_lab/outputs/radius_sample_preview.png"))
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--thresh", type=float, default=2.8)
    parser.add_argument("--loose-mult", type=float, default=2.0)
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_radius_sample(img, radius=args.radius, thresh=args.thresh, loose_mult=args.loose_mult)
    save_preview(img, res, args.out)
    diff_path = args.out.with_name(args.out.stem.replace("_preview", "") + "_diff.png")
    diff_stats = save_diff_overlay(img, res, diff_path)
    print(
        f"Image: {args.image} ({res['width']}x{res['height']}) | "
        f"Full-Disk Radius={args.radius}px, Thresh={args.thresh}, LooseMult={args.loose_mult} | "
        f"UF: {res['cc_ms']} ms | Total: {res['total_ms']} ms"
    )
    print(
        f"Initial: {res['initial_groups']:,} -> Final groups: {res['final_groups']:,} | "
        f"Outliers: {res['outlier_px']:,} ({100*res['outlier_px']/(res['width']*res['height']):.2f}%) | "
        f"Loosened merged: {res['loosened_px']:,} | AA absolved: {res['aa_px']:,}"
    )
    print(
        f"Diff: mean_RGB={diff_stats['mean_rgb_diff_pct']}% | mean_dE={diff_stats['mean_de']} | "
        f"p95_dE={diff_stats['p95_de']} | >2.3dE: {diff_stats['pct_gt_jnd']}% | "
        f">5dE: {diff_stats['pct_gt_5']}% | >10dE: {diff_stats['pct_gt_10']}%"
    )
    print(f"Preview saved: {args.out}")
    print(f"Diff saved:    {diff_path}")


if __name__ == "__main__":
    main()
