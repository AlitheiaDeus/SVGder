"""Celmite Vectorizer: Consensus Grouping -> Acyclic BBox/Volume Layering -> Constrained Infection -> Bezier SVG."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
from typing import Literal

import cv2
import numpy as np

from svgder.curves import fit_closed_contour_to_commands, rgb_to_hex


@dataclass
class CelmiteOptions:
    tight_thresh: float = 1.8
    looser_thresh: float = 5.2
    l_weight: float = 0.55
    narrow_merge_de: float = 4.5
    enclosure_ratio: float = 0.65
    infect_px: int = 2
    track: Literal["bbox", "volume"] = "bbox"
    tolerance: float = 0.85
    corner_angle_deg: float = 42.0
    min_area: float = 2.5
    upscale: int = 2
    smooth_sigma: float = 0.55
    background: Literal["auto", "transparent", "white"] = "auto"


_SRGB_U8 = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8 <= 0.04045,
    _SRGB_U8 / 12.92,
    np.power((_SRGB_U8 + 0.055) / 1.055, 2.4),
).astype(np.float32)


def _bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def _lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    arr = lab_std[:, None, :] if lab_std.ndim == 2 else lab_std
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(lab_std.shape)


def _pole_sl(l_avg: np.ndarray | float, pole_alpha: float = 0.35) -> np.ndarray | float:
    d50 = l_avg - 50.0
    s_l = 1.0 + 0.015 * (d50 * d50) / np.sqrt(20.0 + d50 * d50)
    return 1.0 + pole_alpha * (s_l - 1.0)


def _pole_dist_sq(
    p_lab: np.ndarray,
    q_lab: np.ndarray,
    pole_alpha: float = 0.35,
    l_weight: float = 1.0,
) -> np.ndarray:
    dL = (p_lab[..., 0] - q_lab[..., 0]) * l_weight
    da = p_lab[..., 1] - q_lab[..., 1]
    db = p_lab[..., 2] - q_lab[..., 2]
    s_p = _pole_sl(0.5 * (p_lab[..., 0] + q_lab[..., 0]), pole_alpha=pole_alpha)
    return (dL / s_p) ** 2 + da * da + db * db


def _union_find_edges(n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> np.ndarray:
    parent = np.arange(n_nodes, dtype=np.int32)
    if len(edge_u) == 0:
        return parent
    for _ in range(28):
        pu = parent[edge_u]
        pv = parent[edge_v]
        diff = pu != pv
        if not np.any(diff):
            break
        u_d, v_d = pu[diff], pv[diff]
        np.minimum.at(parent, np.maximum(u_d, v_d), np.minimum(u_d, v_d))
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


def _disk_half_offsets(radius: int, include_knights: bool = False) -> list[tuple[int, int]]:
    r2 = (radius * radius + 1) if include_knights else (radius * radius)
    offsets: list[tuple[int, int]] = []
    for dy in range(0, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx <= 0:
                continue
            if dy * dy + dx * dx <= r2:
                offsets.append((dy, dx))
    return offsets


def _same_8nbr_counts(label_map: np.ndarray) -> np.ndarray:
    h, w = label_map.shape
    pad = np.pad(label_map, ((1, 1), (1, 1)), mode="constant", constant_values=-1)
    same = np.zeros((h, w), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            same += (pad[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] == label_map).astype(np.uint8)
    return same


def _remap_nonzero_sequential(label_map: np.ndarray) -> tuple[np.ndarray, int]:
    pos_mask = label_map > 0
    if not np.any(pos_mask):
        return np.zeros_like(label_map, dtype=np.int32), 0
    uniq = np.unique(label_map[pos_mask])
    lut = np.zeros(int(max(int(uniq[-1]), 0)) + 1, dtype=np.int32)
    lut[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    return np.where(pos_mask, lut[np.maximum(label_map, 0)], 0).astype(np.int32), len(uniq)


def _split_8connected_islands(label_map: np.ndarray) -> tuple[np.ndarray, int]:
    h, w = label_map.shape
    pos = label_map > 0
    if not np.any(pos):
        return np.zeros((h, w), dtype=np.int32), 0
    eu, ev = [], []
    idx_grid = np.arange(h * w, dtype=np.int32).reshape(h, w)
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        y0, y1 = 0, h - dy
        x0, x1 = max(0, -dx), min(w, w - dx)
        a, b = label_map[y0:y1, x0:x1], label_map[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        same = (a > 0) & (a == b)
        if np.any(same):
            eu.append(idx_grid[y0:y1, x0:x1][same])
            ev.append(idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][same])
    parent = _union_find_edges(h * w, np.concatenate(eu), np.concatenate(ev)) if eu else np.arange(h * w, dtype=np.int32)
    return _remap_nonzero_sequential(np.where(pos, parent.reshape(h, w) + 1, 0))


def _compute_means_masked(label_map: np.ndarray, mask: np.ndarray, lab: np.ndarray, n_groups: int) -> np.ndarray:
    means = np.zeros((n_groups + 1, 3), dtype=np.float32)
    if n_groups == 0:
        return means
    flat_l = lab.reshape(-1, 3)
    all_lbl = label_map.ravel()
    all_cnt = np.bincount(all_lbl, minlength=n_groups + 1)
    m_lbl = np.where(mask.ravel(), all_lbl, 0)
    m_cnt = np.bincount(m_lbl, minlength=n_groups + 1)
    use_mask = m_cnt > 0
    for c in range(3):
        s_m = np.bincount(m_lbl, weights=flat_l[:, c], minlength=n_groups + 1)
        s_all = np.bincount(all_lbl, weights=flat_l[:, c], minlength=n_groups + 1)
        means[:, c] = np.where(use_mask, s_m / np.maximum(m_cnt, 1), s_all / np.maximum(all_cnt, 1))
    means[0] = 0.0
    return means


# ---------------------------------------------------------------------------
# Phase 1: Consensus Grouping -> Rescan -> Rescue -> Split -> Demote -> Propagate -> Narrow Merge
# ---------------------------------------------------------------------------

def _run_phase1(image_bgr: np.ndarray, opts: CelmiteOptions) -> dict:
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    lin_rgb = _SRGB_TO_LIN_LUT[rgb]
    lab = _bgr_to_lab_std(image_bgr)
    pole_alpha = 0.35

    # Step 2: Consensus-gated wide-radius grouping
    idx_grid = np.arange(h * w, dtype=np.int32).reshape(h, w)
    t2 = opts.tight_thresh * opts.tight_thresh
    agree = np.zeros(h * w, dtype=np.int16)
    eu_p, ev_p = [], []
    for dy, dx in _disk_half_offsets(5, include_knights=False):
        y0, y1 = 0, h - dy
        x0, x1 = max(0, -dx), min(w, w - dx)
        hit = _pole_dist_sq(lab[y0:y1, x0:x1], lab[y0 + dy : y1 + dy, x0 + dx : x1 + dx], pole_alpha) <= t2
        if np.any(hit):
            uh = idx_grid[y0:y1, x0:x1][hit]
            vh = idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][hit]
            eu_p.append(uh)
            ev_p.append(vh)
            if dy * dy + dx * dx <= 9:
                np.add.at(agree, uh, 1)
                np.add.at(agree, vh, 1)
    if eu_p:
        eu, ev = np.concatenate(eu_p), np.concatenate(ev_p)
        keep = (agree[eu] >= 8) & (agree[ev] >= 8)
        parent = _union_find_edges(h * w, eu[keep], ev[keep])
    else:
        parent = np.arange(h * w, dtype=np.int32)
    s2_map, n2 = _remap_nonzero_sequential((parent + 1).reshape(h, w))

    # Step 3: Clean-border peel + tighter/looser rough rescan + stray attachment
    same8 = _same_8nbr_counts(s2_map)
    cnt2 = np.bincount(s2_map.ravel(), minlength=n2 + 1)
    mean_same = np.bincount(s2_map.ravel(), weights=same8.ravel(), minlength=n2 + 1) / np.maximum(cnt2, 1)
    is_rough = np.zeros(n2 + 1, dtype=bool)
    is_rough[1:] = (mean_same[1:] < 4.2) | (cnt2[1:] < 12)
    rough_mask = is_rough[s2_map]
    clean_mask = ~rough_mask
    out_clean, n_clean = _remap_nonzero_sequential(np.where(clean_mask, s2_map, 0))

    if np.any(rough_mask):
        if n_clean > 0:
            cmeans = _compute_means_masked(out_clean, clean_mask, lab, n_clean)
            peel2 = 6.8 * 6.8
            for _ in range(2):
                bc = np.zeros((h, w), dtype=np.int32)
                bd = np.full((h, w), peel2 + 1e-6, dtype=np.float32)
                pc = np.pad(out_clean, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                    nc = pc[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                    cand = rough_mask & (nc > 0)
                    if not np.any(cand):
                        continue
                    d2c = np.where(cand, _pole_dist_sq(lab, cmeans[nc], pole_alpha), 1e18)
                    bet = cand & (d2c < bd)
                    if np.any(bet):
                        bd[bet] = d2c[bet]
                        bc[bet] = nc[bet]
                att = bc > 0
                if not np.any(att):
                    break
                out_clean[att] = bc[att]
                clean_mask |= att
                rough_mask &= ~att

        if np.any(rough_mask):
            t2_l = opts.looser_thresh * opts.looser_thresh
            span_cap = opts.looser_thresh * 1.45
            cu_p, cv_p, cd_p = [], [], []
            for dy, dx in _disk_half_offsets(2, include_knights=True):
                y0, y1 = 0, h - dy
                x0, x1 = max(0, -dx), min(w, w - dx)
                both = rough_mask[y0:y1, x0:x1] & rough_mask[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
                if not np.any(both):
                    continue
                d2 = _pole_dist_sq(lab[y0:y1, x0:x1], lab[y0 + dy : y1 + dy, x0 + dx : x1 + dx], pole_alpha)
                hit = both & (d2 <= t2_l)
                if np.any(hit):
                    cu_p.append(idx_grid[y0:y1, x0:x1][hit])
                    cv_p.append(idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][hit])
                    cd_p.append(d2[hit])
            if cu_p:
                cu, cva, cd2 = np.concatenate(cu_p), np.concatenate(cv_p), np.concatenate(cd_p)
                flat_lab = lab.reshape(-1, 3)
                rL = flat_lab[:, 0].astype(np.float32).tolist()
                ra = flat_lab[:, 1].astype(np.float32).tolist()
                rb = flat_lab[:, 2].astype(np.float32).tolist()
                wt = [1] * (h * w)
                plist = list(range(h * w))
                cap2 = span_cap * span_cap

                def find_r(x: int) -> int:
                    while plist[x] != x:
                        plist[x] = plist[plist[x]]
                        x = plist[x]
                    return x

                for idx in np.argsort(cd2).tolist():
                    r1, r2 = find_r(int(cu[idx])), find_r(int(cva[idx]))
                    if r1 == r2:
                        continue
                    mL1, ma1, mb1 = rL[r1], ra[r1], rb[r1]
                    mL2, ma2, mb2 = rL[r2], ra[r2], rb[r2]
                    sp = float(_pole_sl(0.5 * (mL1 + mL2), pole_alpha))
                    dL = (mL1 - mL2) / sp
                    da, db = ma1 - ma2, mb1 - mb2
                    if dL * dL + da * da + db * db <= cap2:
                        w1, w2 = wt[r1], wt[r2]
                        keep, drop = (r1, r2) if w1 >= w2 else (r2, r1)
                        wtot = w1 + w2
                        rL[keep] = (mL1 * w1 + mL2 * w2) / wtot
                        ra[keep] = (ma1 * w1 + ma2 * w2) / wtot
                        rb[keep] = (mb1 * w1 + mb2 * w2) / wtot
                        wt[keep] = wtot
                        plist[drop] = keep
                roots = np.array([find_r(i) for i in range(h * w)], dtype=np.int32).reshape(h, w)
            else:
                roots = idx_grid
            out_rough, n_rough = _remap_nonzero_sequential(np.where(rough_mask, roots + 1, 0))
            if n_clean > 0 and n_rough > 0:
                rcnt = np.bincount(out_rough.ravel(), minlength=n_rough + 1)
                tiny_r = (out_rough > 0) & (rcnt[out_rough] < 12)
                if np.any(tiny_r):
                    cmeans = _compute_means_masked(out_clean, clean_mask, lab, n_clean)
                    bc = np.zeros((h, w), dtype=np.int32)
                    bd = np.full((h, w), t2_l + 1e-6, dtype=np.float32)
                    pc = np.pad(out_clean, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                        nc = pc[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                        cand = tiny_r & (nc > 0)
                        if not np.any(cand):
                            continue
                        d2c = np.where(cand, _pole_dist_sq(lab, cmeans[nc], pole_alpha), 1e18)
                        bet = cand & (d2c < bd)
                        if np.any(bet):
                            bd[bet] = d2c[bet]
                            bc[bet] = nc[bet]
                    att = bc > 0
                    if np.any(att):
                        clean_mask |= att
                        out_clean = np.where(att, bc, out_clean)
                        out_rough, n_rough = _remap_nonzero_sequential(np.where(att, 0, out_rough))
            s3_map = np.where(clean_mask, out_clean, out_rough + n_clean).astype(np.int32)
            n3 = n_clean + n_rough
        else:
            s3_map, n3 = out_clean, n_clean
    else:
        s3_map, n3 = out_clean, n_clean

    # Step 4: Outlier mass filter #1 (< 6 px)
    cnt3 = np.bincount(s3_map.ravel(), minlength=n3 + 1)
    keep4 = np.zeros(n3 + 1, dtype=bool)
    keep4[1:] = cnt3[1:] >= 6
    s4_map, n4 = _remap_nonzero_sequential(np.where(keep4[s3_map], s3_map, 0))

    # Step 5: Rescue bridge pass
    s5_map = s4_map.copy()
    out_m = s4_map == 0
    if np.any(out_m) and n4 > 0:
        pad_lab = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
        max_step = np.zeros((h, w), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                max_step = np.maximum(max_step, np.sqrt(_pole_dist_sq(lab, pad_lab[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx], pole_alpha)))
        gentle = out_m & (max_step <= 6.5)
        if np.any(gentle):
            isl_map, _ = _split_8connected_islands(s4_map)
            pos4 = s4_map > 0
            pairs4 = np.unique(np.stack([s4_map[pos4], isl_map[pos4]], axis=1), axis=0)
            g_isls: dict[int, set[int]] = defaultdict(set)
            for gid, iid in pairs4.tolist():
                g_isls[gid].add(iid)
            multi = {g for g, s in g_isls.items() if len(s) >= 2}
            if multi:
                means4 = _compute_means_masked(s4_map, pos4, lab, n4)
                mlut = np.zeros(n4 + 1, dtype=bool)
                for g in multi:
                    mlut[g] = True
                ps4 = np.pad(s4_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                pisl = np.pad(isl_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
                visited: dict[int, tuple[int, int, int, int]] = {}
                q: deque[tuple[int, int, int, int, int]] = deque()
                oys, oxs = np.nonzero(gentle)
                for y, x in zip(oys.tolist(), oxs.tolist()):
                    pL, pa, pb = float(lab[y, x, 0]), float(lab[y, x, 1]), float(lab[y, x, 2])
                    bg, bi, bd2 = 0, 0, 3.6 * 3.6 + 1e-6
                    for dy, dx in nbr8:
                        ng = int(ps4[y + 1 + dy, x + 1 + dx])
                        if ng <= 0 or not mlut[ng]:
                            continue
                        mL, ma, mb = float(means4[ng, 0]), float(means4[ng, 1]), float(means4[ng, 2])
                        sp = float(_pole_sl(0.5 * (pL + mL), pole_alpha))
                        d2 = ((pL - mL) / sp) ** 2 + (pa - ma) ** 2 + (pb - mb) ** 2
                        if d2 < bd2:
                            bd2, bg, bi = d2, ng, int(pisl[y + 1 + dy, x + 1 + dx])
                    if bg > 0:
                        visited[y * w + x] = (bg, bi, 1, -1)
                        q.append((y, x, bg, bi, 1))
                meets: list[tuple[int, int, int]] = []
                while q:
                    y, x, g, isl, hop = q.popleft()
                    if hop >= 7:
                        continue
                    pidx = y * w + x
                    pL, pa, pb = float(lab[y, x, 0]), float(lab[y, x, 1]), float(lab[y, x, 2])
                    mL, ma, mb = float(means4[g, 0]), float(means4[g, 1]), float(means4[g, 2])
                    for dy, dx in nbr8:
                        ny, nx = y + dy, x + dx
                        if not (0 <= ny < h and 0 <= nx < w):
                            continue
                        ng = int(s4_map[ny, nx])
                        if ng == g:
                            if int(isl_map[ny, nx]) != isl:
                                meets.append((pidx, -1, g))
                            continue
                        if not gentle[ny, nx]:
                            continue
                        nL, na, nb = float(lab[ny, nx, 0]), float(lab[ny, nx, 1]), float(lab[ny, nx, 2])
                        if ((pL - nL) / float(_pole_sl(0.5 * (pL + nL), pole_alpha))) ** 2 + (pa - na) ** 2 + (pb - nb) ** 2 > 2.8 * 2.8:
                            continue
                        if ((nL - mL) / float(_pole_sl(0.5 * (nL + mL), pole_alpha))) ** 2 + (na - ma) ** 2 + (nb - mb) ** 2 > 3.6 * 3.6:
                            continue
                        nidx = ny * w + nx
                        prev = visited.get(nidx)
                        if prev is not None:
                            if prev[0] == g and prev[1] != isl:
                                meets.append((pidx, nidx, g))
                            continue
                        visited[nidx] = (g, isl, hop + 1, pidx)
                        q.append((ny, nx, g, isl, hop + 1))
                for pa_i, pb_i, g in meets:
                    for cur in (pa_i, pb_i):
                        while cur >= 0:
                            cy, cx = divmod(cur, w)
                            if s5_map[cy, cx] == 0:
                                s5_map[cy, cx] = g
                            info = visited.get(cur)
                            if info is None:
                                break
                            cur = info[3]

    # Step 6 & 7: Split contiguous islands & filter < 6 px
    s6_map, n6 = _split_8connected_islands(s5_map)
    cnt6 = np.bincount(s6_map.ravel(), minlength=n6 + 1)
    keep7 = np.zeros(n6 + 1, dtype=bool)
    keep7[1:] = cnt6[1:] >= 6
    s7_map, n7 = _remap_nonzero_sequential(np.where(keep7[s6_map], s6_map, 0))

    # Step 9: Demote tiny low-contrast errant seeds + linear-RGB AA border sleeves & single-parent crusts
    if n7 > 0:
        flat7 = s7_map.ravel()
        cnt7 = np.bincount(flat7, minlength=n7 + 1)
        same8_7 = _same_8nbr_counts(s7_map)
        ms7 = np.bincount(flat7, weights=same8_7.ravel(), minlength=n7 + 1) / np.maximum(cnt7, 1)
        means7 = _compute_means_masked(s7_map, s7_map > 0, lab, n7)
        tot_b = np.zeros(n7 + 1, dtype=np.int32)
        out_b = np.zeros(n7 + 1, dtype=np.int32)
        sum_de = np.zeros(n7 + 1, dtype=np.float32)
        for (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) in (((0, h, 0, w - 1), (0, h, 1, w)), ((0, h - 1, 0, w), (1, h, 0, w))):
            a, b = s7_map[ay0:ay1, ax0:ax1], s7_map[by0:by1, bx0:bx1]
            diff = a != b
            if not np.any(diff):
                continue
            la, lb = lab[ay0:ay1, ax0:ax1][diff], lab[by0:by1, bx0:bx1][diff]
            ua, ub = a[diff], b[diff]
            ma, mb = ua > 0, ub > 0
            if np.any(ma):
                np.add.at(tot_b, ua[ma], 1)
                np.add.at(out_b, ua[ma & (ub == 0)], 1)
                np.add.at(sum_de, ua[ma], np.linalg.norm(means7[ua[ma]] - lb[ma], axis=-1).astype(np.float32))
            if np.any(mb):
                np.add.at(tot_b, ub[mb], 1)
                np.add.at(out_b, ub[mb & (ua == 0)], 1)
                np.add.at(sum_de, ub[mb], np.linalg.norm(means7[ub[mb]] - la[mb], axis=-1).astype(np.float32))
        out_frac = out_b / np.maximum(tot_b, 1)
        mb_de = sum_de / np.maximum(tot_b, 1)
        lab_std = np.sqrt(np.bincount(flat7, weights=np.sum((lab - means7[s7_map]) ** 2, axis=-1).ravel(), minlength=n7 + 1) / np.maximum(cnt7, 1))
        errant = np.zeros(n7 + 1, dtype=bool)
        errant[1:] = (cnt7[1:] <= 10) & (out_frac[1:] >= 0.72) & ((ms7[1:] < 3.4) | (lab_std[1:] > 6.5)) & (mb_de[1:] < 20.0)

        fedge = np.zeros((h, w), dtype=np.uint8)
        fedge[:, :-1] |= (s7_map[:, 1:] != s7_map[:, :-1]).astype(np.uint8)
        fedge[:-1, :] |= (s7_map[1:, :] != s7_map[:-1, :]).astype(np.uint8)
        dt = cv2.distanceTransform(1 - fedge, cv2.DIST_L2, 3)
        mdt = np.zeros(n7 + 1, dtype=np.float32)
        np.maximum.at(mdt, flat7, dt.ravel())
        tf = np.bincount(flat7, weights=(dt <= 1.5).ravel(), minlength=n7 + 1) / np.maximum(cnt7, 1)
        aa_c = np.zeros(n7 + 1, dtype=bool)
        aa_c[1:] = (tf[1:] >= 0.85) & (mdt[1:] <= 1.85) & (cnt7[1:] >= 6) & (means7[1:, 0] >= 18.0)
        if np.any(aa_c):
            lin_m = _compute_means_masked(s7_map, s7_map > 0, lin_rgb, n7)
            bulky = np.zeros(n7 + 1, dtype=bool)
            bulky[1:] = (~aa_c[1:]) & ((mdt[1:] >= 2.0) | (cnt7[1:] >= 45))
            flanks: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
            for dy, dx, wt_c in ((0, 1, 3), (1, 0, 3), (0, 2, 2), (2, 0, 2), (0, 3, 1), (3, 0, 1)):
                a, b = s7_map[: h - dy, : w - dx], s7_map[dy:, dx:]
                for m_dir, f_arr, s_arr in (((a != b) & aa_c[a] & bulky[b], a, b), ((a != b) & aa_c[b] & bulky[a], b, a)):
                    if np.any(m_dir):
                        ps, pk = np.unique(np.stack([f_arr[m_dir], s_arr[m_dir]], axis=1), axis=0, return_counts=True)
                        for (sid, nid), k in zip(ps.tolist(), pk.tolist()):
                            flanks[sid][nid] += k * wt_c
            for sid, nbrs in flanks.items():
                if errant[sid]:
                    continue
                ts = sorted(nbrs.items(), key=lambda x: -x[1])
                tot_w = sum(nbrs.values())
                aid, aw = ts[0]
                if (
                    cnt7[sid] <= 55
                    and tot_w > 0
                    and (aw / tot_w) >= 0.65
                    and cnt7[aid] >= max(80, int(cnt7[sid] * 4))
                    and float(np.sqrt(_pole_dist_sq(means7[sid], means7[aid], pole_alpha))) <= 8.5
                ):
                    errant[sid] = True
                    continue
                if len(ts) < 2:
                    continue
                aid, bid = ts[0][0], ts[1][0]
                if cnt7[aid] <= cnt7[sid] or cnt7[bid] <= cnt7[sid]:
                    continue
                AB = lin_m[bid] - lin_m[aid]
                ab2 = float(np.dot(AB, AB))
                if ab2 < 0.08 * 0.08:
                    continue
                t = float(np.dot(lin_m[sid] - lin_m[aid], AB) / ab2)
                if 0.06 <= t <= 0.94 and float(np.linalg.norm(lin_m[sid] - (lin_m[aid] + t * AB))) <= 0.075:
                    errant[sid] = True
        s9_map, n9 = _remap_nonzero_sequential(np.where(errant[s7_map], 0, s7_map))
    else:
        s9_map, n9 = s7_map.copy(), 0

    # Step 10: Best-first priority propagation
    core_mask = s9_map > 0
    if n9 > 0 and np.any(s9_map == 0):
        cmeans9 = _compute_means_masked(s9_map, core_mask, lab, n9)
        h1, w1 = h + 2, w + 2
        lpad = np.full((h1, w1), -2, dtype=np.int32)
        lpad[1 : h + 1, 1 : w + 1] = s9_map
        llist = lpad.ravel().tolist()
        lab_pad = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
        Ll, al, bl = lab_pad[..., 0].ravel().tolist(), lab_pad[..., 1].ravel().tolist(), lab_pad[..., 2].ravel().tolist()
        mLl, mal, mbl = cmeans9[:, 0].tolist(), cmeans9[:, 1].tolist(), cmeans9[:, 2].tolist()
        nbr_offs = (-w1 - 1, -w1, -w1 + 1, -1, 1, w1 - 1, w1, w1 + 1)
        bdist = [1e18] * (h1 * w1)
        pq: list[tuple[float, int, int]] = []
        heappop, heappush = heapq.heappop, heapq.heappush

        def _pd(pL: float, pa: float, pb: float, qL: float, qa: float, qb: float) -> float:
            d50 = 0.5 * (pL + qL) - 50.0
            sp = 1.0 + pole_alpha * (0.015 * (d50 * d50) / ((20.0 + d50 * d50) ** 0.5))
            dL = (pL - qL) / sp
            return (dL * dL + (pa - qa) ** 2 + (pb - qb) ** 2) ** 0.5

        oys, oxs = np.nonzero(s9_map == 0)
        for y, x in zip(oys.tolist(), oxs.tolist()):
            q = (y + 1) * w1 + (x + 1)
            qL, qa, qb = Ll[q], al[q], bl[q]
            bd, bg = 1e18, 0
            for off in nbr_offs:
                p = q + off
                g = llist[p]
                if g <= 0:
                    continue
                d = _pd(qL, qa, qb, mLl[g], mal[g], mbl[g]) + 0.25 * _pd(qL, qa, qb, Ll[p], al[p], bl[p])
                if d < bd:
                    bd, bg = d, g
            if bg > 0:
                bdist[q] = bd
                heappush(pq, (bd, q, bg))
        while pq:
            _, q, g = heappop(pq)
            if llist[q] != 0:
                continue
            llist[q] = g
            qL, qa, qb = Ll[q], al[q], bl[q]
            mL, ma, mb = mLl[g], mal[g], mbl[g]
            for off in nbr_offs:
                nq = q + off
                if llist[nq] != 0:
                    continue
                nd = _pd(Ll[nq], al[nq], bl[nq], mL, ma, mb) + 0.25 * _pd(Ll[nq], al[nq], bl[nq], qL, qa, qb)
                if nd < bdist[nq]:
                    bdist[nq] = nd
                    heappush(pq, (nd, nq, g))
        s10_map = np.array(llist, dtype=np.int32).reshape(h1, w1)[1 : h + 1, 1 : w + 1].copy()
    else:
        s10_map = s9_map.copy()

    # Step 11 & 12: Core means + L-squished narrow merge + dark ink unification
    m11 = _compute_means_masked(s10_map, core_mask, lab, n9)
    if n9 <= 1:
        return {"final_map": s10_map, "final_groups": n9, "final_means_lab": m11, "mapped_rgb": _lab_std_to_rgb_u8(m11)[s10_map]}

    chunks = []
    for dy, dx in _disk_half_offsets(2, include_knights=False):
        y0, y1 = 0, h - dy
        x0, x1 = max(0, -dx), min(w, w - dx)
        a, b = s10_map[y0:y1, x0:x1], s10_map[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        df = (a != b) & (a > 0) & (b > 0)
        if np.any(df):
            chunks.append(np.unique(np.stack([np.minimum(a[df], b[df]), np.maximum(a[df], b[df])], axis=1), axis=0))
    if not chunks:
        return {"final_map": s10_map, "final_groups": n9, "final_means_lab": m11, "mapped_rgb": _lab_std_to_rgb_u8(m11)[s10_map]}

    pairs = np.unique(np.concatenate(chunks, axis=0), axis=0)
    pa, pb = pairs[:, 0], pairs[:, 1]
    d_arr = np.sqrt(_pole_dist_sq(m11[pa], m11[pb], pole_alpha, l_weight=opts.l_weight))
    chroma = np.hypot(m11[:, 1], m11[:, 2])
    is_ink = (m11[:, 0] < 18.0) & (chroma < 22.0)
    both_ink = is_ink[pa] & is_ink[pb]
    cmask = d_arr <= np.where(both_ink, 12.0, opts.narrow_merge_de)
    if not np.any(cmask):
        return {"final_map": s10_map, "final_groups": n9, "final_means_lab": m11, "mapped_rgb": _lab_std_to_rgb_u8(m11)[s10_map]}

    cp, cd, ci = pairs[cmask], d_arr[cmask], both_ink[cmask]
    par = np.arange(n9 + 1, dtype=np.int32)
    lm = m11.copy()
    wt = np.maximum(np.bincount(np.where(core_mask, s10_map, 0).ravel(), minlength=n9 + 1), 1).astype(np.float32)

    def find12(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for idx in np.argsort(cd).tolist():
        r1, r2 = find12(int(cp[idx, 0])), find12(int(cp[idx, 1]))
        if r1 == r2:
            continue
        lim = 12.0 if ci[idx] else opts.narrow_merge_de
        if float(np.sqrt(_pole_dist_sq(lm[r1], lm[r2], pole_alpha, l_weight=opts.l_weight))) <= lim:
            keep, drop = (r1, r2) if wt[r1] >= wt[r2] else (r2, r1)
            wtot = wt[keep] + wt[drop]
            lm[keep] = (lm[keep] * wt[keep] + lm[drop] * wt[drop]) / max(wtot, 1.0)
            wt[keep] = wtot
            par[drop] = keep

    lut = np.array([find12(i) for i in range(n9 + 1)], dtype=np.int32)
    final_map, final_groups = _remap_nonzero_sequential(lut[s10_map])
    final_means = _compute_means_masked(final_map, core_mask, lab, final_groups)
    return {
        "final_map": final_map,
        "final_groups": final_groups,
        "final_means_lab": final_means,
        "mapped_rgb": _lab_std_to_rgb_u8(final_means)[final_map],
    }


# ---------------------------------------------------------------------------
# Phase 2 & 3: Topological Layering + Constrained Infection + Cubic Beziers
# ---------------------------------------------------------------------------

def _build_layer_maps_and_palette(image_bgr: np.ndarray, s1: dict, opts: CelmiteOptions, fg_mask: np.ndarray | None) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    lab = _bgr_to_lab_std(image_bgr)
    h, w = lab.shape[:2]
    uniq, inv = np.unique(s1["final_map"], return_inverse=True)
    rmap = inv.reshape(h, w).astype(np.int32)
    n_g = len(uniq)
    flat_r = rmap.ravel()
    counts = np.bincount(flat_r, minlength=n_g)
    safe = np.maximum(counts, 1)
    means = np.stack(
        [
            np.bincount(flat_r, weights=lab.reshape(-1, 3)[:, c], minlength=n_g) / safe
            for c in range(3)
        ],
        axis=1,
    ).astype(np.float32)
    palette_rgb = _lab_std_to_rgb_u8(means)

    ys, xs = np.mgrid[0:h, 0:w]
    min_x, max_x = np.full(n_g, w, dtype=np.int32), np.full(n_g, -1, dtype=np.int32)
    min_y, max_y = np.full(n_g, h, dtype=np.int32), np.full(n_g, -1, dtype=np.int32)
    np.minimum.at(min_x, flat_r, xs.ravel())
    np.maximum.at(max_x, flat_r, xs.ravel())
    np.minimum.at(min_y, flat_r, ys.ravel())
    np.maximum.at(max_y, flat_r, ys.ravel())
    bmax = np.maximum(np.maximum(1, max_x - min_x + 1), np.maximum(1, max_y - min_y + 1))

    edge_px = np.zeros((h, w), dtype=np.uint8)
    edge_px[:, :-1] |= (rmap[:, 1:] != rmap[:, :-1]).astype(np.uint8)
    edge_px[:-1, :] |= (rmap[1:, :] != rmap[:-1, :]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - edge_px, cv2.DIST_L2, 3)
    order = np.lexsort((dt.ravel(), flat_r))
    s_dt = dt.ravel()[order]
    ends = np.cumsum(counts)
    p90_idx = np.minimum((ends - counts) + np.round(0.90 * np.maximum(counts - 1, 0)).astype(np.int64), len(s_dt) - 1)
    is_thin = s_dt[p90_idx] <= 2.2

    direct_edges: dict[tuple[int, int], int] = defaultdict(int)
    perim_dir = np.zeros(n_g, dtype=np.int32)
    for a, b in ((rmap[:, :-1], rmap[:, 1:]), (rmap[:-1, :], rmap[1:, :])):
        df = a != b
        if np.any(df):
            ps, pc = np.unique(np.stack([np.minimum(a[df], b[df]), np.maximum(a[df], b[df])], axis=1), axis=0, return_counts=True)
            for (g1, g2), c in zip(ps.tolist(), pc.tolist()):
                direct_edges[(g1, g2)] += c
                perim_dir[g1] += c
                perim_dir[g2] += c

    direct_adj: dict[int, list[int]] = defaultdict(list)
    for g1, g2 in direct_edges:
        direct_adj[g1].append(g2)
        direct_adj[g2].append(g1)

    look_edges: dict[tuple[int, int], int] = defaultdict(int, direct_edges)
    for dy, dx in ((0, 3), (3, 0), (0, 5), (5, 0)):
        g1_a, g2_a = rmap[: h - dy, : w - dx], rmap[dy:, dx:]
        mid_a = rmap[dy // 2 : h - dy + dy // 2, dx // 2 : w - dx + dx // 2]
        cross = (g1_a != g2_a) & is_thin[mid_a] & (mid_a != g1_a) & (mid_a != g2_a)
        if np.any(cross):
            ps, pc = np.unique(np.stack([np.minimum(g1_a[cross], g2_a[cross]), np.maximum(g1_a[cross], g2_a[cross])], axis=1), axis=0, return_counts=True)
            for (g1, g2), c in zip(ps.tolist(), pc.tolist()):
                look_edges[(g1, g2)] += c

    look_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (g1, g2), c in look_edges.items():
        look_adj[g1].append((g2, c))
        look_adj[g2].append((g1, c))

    parent_of = np.full(n_g, -1, dtype=np.int32)
    for b in range(n_g):
        non_thin_p = sum(c for a, c in look_adj[b] if not is_thin[a])
        p_tot = max(1, non_thin_p if non_thin_p > 0 else int(perim_dir[b]))
        best_a, best_c = -1, 0
        for a, c in look_adj[b]:
            if is_thin[a] and not is_thin[b]:
                continue
            if counts[a] > counts[b] and c > best_c:
                best_c, best_a = c, a
        if best_a >= 0 and (best_c / p_tot) >= opts.enclosure_ratio:
            parent_of[b] = best_a

    metric_vals = bmax if opts.track == "bbox" else counts
    ths = (384, 192, 96, 48, 24) if opts.track == "bbox" else (16384, 4096, 1024, 256, 64)
    tiers = np.full(n_g, len(ths), dtype=np.int32)
    for ti, th in enumerate(ths):
        tiers[(metric_vals >= th) & (tiers == len(ths))] = ti

    indeg = np.zeros(n_g, dtype=np.int32)
    children: dict[int, list[int]] = defaultdict(list)
    for c in range(n_g):
        if parent_of[c] >= 0:
            indeg[c] = 1
            children[int(parent_of[c])].append(c)
    pq_t: list[tuple[int, int, int, int]] = []
    for u in range(n_g):
        if indeg[u] == 0:
            heapq.heappush(pq_t, (1 if is_thin[u] else 0, -int(metric_vals[u]), -int(counts[u]), u))
    rank_order: list[int] = []
    rank_pos = np.empty(n_g, dtype=np.int32)
    while pq_t:
        _, _, _, u = heapq.heappop(pq_t)
        rank_pos[u] = len(rank_order)
        rank_order.append(u)
        for ch in children[u]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(pq_t, (1 if is_thin[ch] else 0, -int(metric_vals[ch]), -int(counts[ch]), ch))

    layers = np.zeros(n_g, dtype=np.int32)
    for u in rank_order:
        req = int(tiers[u])
        if parent_of[u] >= 0:
            req = max(req, int(layers[parent_of[u]]) + 1)
        urp = int(rank_pos[u])
        for v in direct_adj[u]:
            if int(rank_pos[v]) < urp:
                req = max(req, int(layers[v]) + 1)
        layers[u] = req

    max_l = int(layers.max()) if n_g else 0
    anc_luts = [np.zeros(n_g, dtype=np.int32) for _ in range(max_l + 1)]
    for u in range(n_g):
        anc_luts[int(layers[u])][u] = u + 1
        cur = int(parent_of[u])
        while cur >= 0:
            anc_luts[int(layers[cur])][u] = cur + 1
            cur = int(parent_of[cur])

    base_l = layers[rmap]
    thick_higher = (~is_thin)[rmap]
    nbr4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
    nbr8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    layer_maps: list[np.ndarray] = []
    fg_bool = (fg_mask > 0) if fg_mask is not None else None

    for L in range(max_l + 1):
        canvas = anc_luts[L][rmap]
        higher_any = base_l > L
        if L < max_l and np.any(canvas > 0) and np.any(higher_any):
            for step_i in range(opts.infect_px):
                allowed = higher_any if step_i == 0 else (higher_any & thick_higher)
                empty_t = (canvas == 0) & allowed
                if not np.any(empty_t):
                    break
                pad = np.pad(canvas, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                claimed = np.zeros((h, w), dtype=np.int32)
                for dy, dx in (nbr8 if step_i == 0 else nbr4):
                    src = pad[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                    take = empty_t & (claimed == 0) & (src > 0)
                    if np.any(take):
                        claimed[take] = src[take]
                hit = claimed > 0
                if not np.any(hit):
                    break
                canvas = np.where(hit, claimed, canvas)
        if fg_bool is not None:
            canvas = np.where(fg_bool, canvas, 0)
        layer_maps.append(canvas)

    return layer_maps, palette_rgb, rmap


def _crop_mask_to_svg_paths(crop_u8: np.ndarray, x0: int, y0: int, fw: int, fh: int, opts: CelmiteOptions) -> list[str]:
    if np.count_nonzero(crop_u8) == 0:
        return []
    ch, cw = crop_u8.shape[:2]
    pad = 2
    if opts.upscale > 1:
        padded = cv2.copyMakeBorder(crop_u8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        if y0 == 0:
            padded[:pad, :] = padded[pad : pad + 1, :]
        if y0 + ch >= fh:
            padded[-pad:, :] = padded[-pad - 1 : -pad, :]
        if x0 == 0:
            padded[:, :pad] = padded[:, pad : pad + 1]
        if x0 + cw >= fw:
            padded[:, -pad:] = padded[:, -pad - 1 : -pad]
        up = cv2.resize(padded, ((cw + 2 * pad) * opts.upscale, (ch + 2 * pad) * opts.upscale), interpolation=cv2.INTER_LINEAR)
        if opts.smooth_sigma > 0:
            up = cv2.GaussianBlur(up, (0, 0), opts.smooth_sigma * opts.upscale)
        _, binary = cv2.threshold(up, 127, 255, cv2.THRESH_BINARY)
        offset = float(pad)
    else:
        binary = cv2.copyMakeBorder(crop_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        offset = 1.0

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]
    sf = float(opts.upscale)
    min_a = opts.min_area * (sf * sf)
    outers: dict[int, list[int]] = {}
    for idx, c in enumerate(contours):
        p = int(hier[idx][3])
        area = cv2.contourArea(c)
        if p == -1:
            if area >= min_a:
                outers[idx] = []
        elif p in outers and area >= max(3.0, min_a * 0.35):
            outers[p].append(idx)

    paths: list[str] = []
    for o_idx, holes in outers.items():
        subs: list[str] = []
        for ci in (o_idx, *holes):
            raw = contours[ci].reshape(-1, 2).astype(np.float64)
            pts = (raw + 0.5) / sf - offset
            pts[:, 0] = np.clip(pts[:, 0] + float(x0), 0.0, float(fw))
            pts[:, 1] = np.clip(pts[:, 1] + float(y0), 0.0, float(fh))
            d = fit_closed_contour_to_commands(pts, tolerance=opts.tolerance, corner_angle_deg=opts.corner_angle_deg, closed=True)
            if d:
                subs.append(d)
        if subs:
            paths.append(" ".join(subs))
    return paths


def preview_celmite(image_bgr: np.ndarray, options: CelmiteOptions | None = None) -> np.ndarray:
    """Fast Phase 1 settled raster preview for Studio UI sliders."""
    opts = options or CelmiteOptions()
    s1 = _run_phase1(image_bgr, opts)
    return cv2.cvtColor(s1["mapped_rgb"], cv2.COLOR_RGB2BGR)


def vectorize_celmite(
    image_bgr: np.ndarray,
    options: CelmiteOptions | None = None,
    fg_mask: np.ndarray | None = None,
) -> tuple[str, dict]:
    """Run full Celmite Phases 1–3 and return `(svg_text, stats)`."""
    opts = options or CelmiteOptions()
    h, w = image_bgr.shape[:2]
    s1 = _run_phase1(image_bgr, opts)
    layer_maps, palette_rgb, rmap = _build_layer_maps_and_palette(image_bgr, s1, opts, fg_mask)

    bg_hex: str | None = None
    if opts.background == "white":
        bg_hex = "#ffffff"
    elif opts.background == "auto" and fg_mask is None:
        bids = np.concatenate([rmap[0, :], rmap[-1, :], rmap[:, 0], rmap[:, -1]])
        bu, bc = np.unique(bids, return_counts=True)
        bg_id = int(bu[np.argmax(bc)])
        bg_hex = rgb_to_hex(palette_rgb[bg_id])

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
    ]
    if bg_hex:
        svg_lines.append(f'  <rect width="{w}" height="{h}" fill="{bg_hex}"/>')

    path_count = 0
    colors_used: set[str] = set()
    layer_count = 0
    pad_crop = 4

    for L_idx, c_map in enumerate(layer_maps):
        ys, xs = np.nonzero(c_map > 0)
        if len(ys) == 0:
            continue
        vals = c_map[ys, xs]
        order = np.argsort(vals, kind="mergesort")
        s_vals, s_ys, s_xs = vals[order], ys[order], xs[order]
        uniq, starts = np.unique(s_vals, return_index=True)
        ends = np.append(starts[1:], len(s_vals))

        layer_elems: list[str] = []
        for v, st, en in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
            tid = v - 1
            hex_c = rgb_to_hex(palette_rgb[tid])
            cy0, cy1 = max(0, int(s_ys[st:en].min()) - pad_crop), min(h, int(s_ys[st:en].max()) + 1 + pad_crop)
            cx0, cx1 = max(0, int(s_xs[st:en].min()) - pad_crop), min(w, int(s_xs[st:en].max()) + 1 + pad_crop)
            sub_u8 = np.where(c_map[cy0:cy1, cx0:cx1] == v, 255, 0).astype(np.uint8)
            for d_str in _crop_mask_to_svg_paths(sub_u8, cx0, cy0, w, h, opts):
                layer_elems.append(f'    <path d="{d_str}" fill="{hex_c}" fill-rule="evenodd"/>')
                colors_used.add(hex_c)
                path_count += 1
        if layer_elems:
            layer_count += 1
            svg_lines.append(f'  <g id="layer-{L_idx}">')
            svg_lines.extend(layer_elems)
            svg_lines.append("  </g>")

    svg_lines.append("</svg>")
    stats = {
        "engine": "celmite",
        "width": w,
        "height": h,
        "colors": len(colors_used),
        "paths": path_count,
        "layers": layer_count,
        "track": opts.track,
        "background": bg_hex or "transparent",
    }
    return "\n".join(svg_lines), stats
