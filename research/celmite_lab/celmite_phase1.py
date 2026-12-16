"""Celmite Phase 1: 12-Step Explicit Color Tile Grouping Engine.

Implements the locked 12-step Phase 1 specification from `research/celmite_lab/README.md`
with zero folded or skipped stages and per-step intermediate outputs:

 1. Load image & convert into RGB / HSV / CIELAB / OKLCH (+ mild pole scaling)
 2. Wide-radius tight grouping (non-contiguous, no skipping already-grouped pixels)
 3. Roughness check & tighter-radius looser rescan on rough groups
 4. Filter outliers pass 1 (whole group mass < min_mass_1)
 5. Rescue pass (gentle chain bridges across broken grouped islands)
 6. Split non-contiguous groups into contiguous 8-connected islands
 7. Filter outliers pass 2 (island mass < min_mass_2)
 8. Combine all remaining outliers into unified outlier pool / clusterfucks
 9. Demote errant isolated seeds back into outlier pool
10. Best-first priority propagation from edges of outlier pool (closest snap first)
11. Calculate core group means & paint Step-11 raster
12. Fresh narrow-radius / adjacency merge over settled means -> final Celmite tiles

Run standalone:
    .venv\\Scripts\\python.exe research/celmite_lab/celmite_phase1.py research/celmite_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import heapq
from pathlib import Path
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Color conversions & pole-scaled perceptual metric
# ---------------------------------------------------------------------------

def bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 CIELAB (L in [0, 100], a/b centered at 0)."""
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    """Convert float32 CIELAB array (..., 3) to uint8 RGB."""
    arr = lab_std[:, None, :] if lab_std.ndim == 2 else lab_std
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(lab_std.shape)


def rgb_to_oklch(rgb_u8: np.ndarray) -> np.ndarray:
    """Vectorized sRGB uint8 -> OKLCH float32 (L in [0,1], C >= 0, h in [-pi, pi])."""
    srgb = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power(np.maximum(srgb + 0.055, 0.0) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m_ = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s_ = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    C = np.sqrt(A * A + B * B)
    H = np.arctan2(B, A)
    return np.stack([L, C, H], axis=-1).astype(np.float32)


def _pole_sl(L_avg: np.ndarray | float, pole_alpha: float = 0.35) -> np.ndarray | float:
    """Mild CIEDE2000-style pole damping weight (>1 near L=0 and L=100, 1.0 at L=50)."""
    d50 = L_avg - 50.0
    s_l = 1.0 + 0.015 * (d50 * d50) / np.sqrt(20.0 + d50 * d50)
    return 1.0 + pole_alpha * (s_l - 1.0)


def _pole_dist_sq(p_lab: np.ndarray, q_lab: np.ndarray, pole_alpha: float = 0.35) -> np.ndarray:
    """Squared pole-scaled Lab distance between aligned arrays (..., 3)."""
    dL = p_lab[..., 0] - q_lab[..., 0]
    da = p_lab[..., 1] - q_lab[..., 1]
    db = p_lab[..., 2] - q_lab[..., 2]
    L_avg = 0.5 * (p_lab[..., 0] + q_lab[..., 0])
    s_p = _pole_sl(L_avg, pole_alpha=pole_alpha)
    return (dL / s_p) ** 2 + da * da + db * db


# ---------------------------------------------------------------------------
# Fast Vectorized Shiloach-Vishkin Union-Find & Morphological / Stat Helpers
# ---------------------------------------------------------------------------

def _union_find_edges(n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> np.ndarray:
    """Resolve connected components over node indices 0..n_nodes-1 via vectorized pointer jumping."""
    parent = np.arange(n_nodes, dtype=np.int32)
    if len(edge_u) == 0:
        return parent
    for _ in range(28):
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


def _disk_half_offsets(radius: int, include_knights: bool = False) -> list[tuple[int, int]]:
    """Return half-disk (dy, dx) offsets to scan every unordered pair once."""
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
    """Count for every pixel how many of its 8 spatial neighbors share its exact label."""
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
    """Keep 0 as 0 (outlier) and remap positive IDs cleanly to 1..K."""
    pos_mask = label_map > 0
    if not np.any(pos_mask):
        return np.zeros_like(label_map, dtype=np.int32), 0
    uniq = np.unique(label_map[pos_mask])
    max_id = int(max(int(uniq[-1]), 0))
    lut = np.zeros(max_id + 1, dtype=np.int32)
    lut[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    out = np.where(pos_mask, lut[np.maximum(label_map, 0)], 0).astype(np.int32)
    return out, len(uniq)


def _split_8connected_islands(label_map: np.ndarray) -> tuple[np.ndarray, int]:
    """Split every non-zero group into strictly 8-connected contiguous islands (0 stays 0)."""
    h, w = label_map.shape
    pos = label_map > 0
    if not np.any(pos):
        return np.zeros((h, w), dtype=np.int32), 0

    edge_u_parts: list[np.ndarray] = []
    edge_v_parts: list[np.ndarray] = []
    idx_grid = np.arange(h * w, dtype=np.int32).reshape(h, w)

    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        y0, y1 = 0, h - dy
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        a = label_map[y0:y1, x0:x1]
        b = label_map[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        same = (a > 0) & (a == b)
        if np.any(same):
            edge_u_parts.append(idx_grid[y0:y1, x0:x1][same])
            edge_v_parts.append(idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][same])

    if edge_u_parts:
        parent = _union_find_edges(h * w, np.concatenate(edge_u_parts), np.concatenate(edge_v_parts))
    else:
        parent = np.arange(h * w, dtype=np.int32)

    roots = parent.reshape(h, w)
    island_raw = np.where(pos, roots + 1, 0)
    return _remap_nonzero_sequential(island_raw)


def _compute_means_masked(label_map: np.ndarray, mask: np.ndarray, lab: np.ndarray, n_groups: int) -> np.ndarray:
    """Compute float32 mean Lab per group 1..n_groups using `mask` pixels (fallback to all group pixels)."""
    means = np.zeros((n_groups + 1, 3), dtype=np.float32)
    if n_groups == 0:
        return means
    flat_l = lab.reshape(-1, 3)

    all_lbl = label_map.ravel()
    all_cnt = np.bincount(all_lbl, minlength=n_groups + 1)

    m_flat = mask.ravel()
    m_lbl = np.where(m_flat, all_lbl, 0)
    m_cnt = np.bincount(m_lbl, minlength=n_groups + 1)

    use_mask = m_cnt > 0
    for c in range(3):
        s_m = np.bincount(m_lbl, weights=flat_l[:, c], minlength=n_groups + 1)
        s_all = np.bincount(all_lbl, weights=flat_l[:, c], minlength=n_groups + 1)
        means[:, c] = np.where(use_mask, s_m / np.maximum(m_cnt, 1), s_all / np.maximum(all_cnt, 1))
    means[0] = 0.0
    return means


# ---------------------------------------------------------------------------
# Step-by-Step Celmite Phase 1 Functions
# ---------------------------------------------------------------------------

_SRGB_U8 = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8 <= 0.04045,
    _SRGB_U8 / 12.92,
    np.power((_SRGB_U8 + 0.055) / 1.055, 2.4),
).astype(np.float32)


def step_01_convert(image_bgr: np.ndarray, pole_alpha: float = 0.35) -> dict:
    """Step 1: Convert input BGR into RGB / Linear-RGB / HSV / CIELAB / OKLCH (+ mild pole scaling)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    lin_rgb = _SRGB_TO_LIN_LUT[rgb]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = bgr_to_lab_std(image_bgr)
    oklch = rgb_to_oklch(rgb)
    return {
        "bgr": image_bgr,
        "rgb": rgb,
        "lin_rgb": lin_rgb,
        "hsv": hsv,
        "lab": lab,
        "oklch": oklch,
        "pole_alpha": pole_alpha,
    }


def step_02_wide_grouping(
    lab: np.ndarray,
    wide_radius: int = 5,
    tight_thresh: float = 1.8,
    pole_alpha: float = 0.35,
    consensus_radius: int = 3,
    min_agree: int = 8,
) -> tuple[np.ndarray, int]:
    """Step 2: Consensus-gated wide-radius scan without skipping already-grouped pixels.

    Pixels inside flat regions/bands share strong local agreement (>= min_agree neighbors
    within consensus_radius), preventing 1-px soft ramps at band corners from chaining
    distinct shallow bands together while still grouping non-contiguous plateaus across R.
    """
    h, w = lab.shape[:2]
    idx_grid = np.arange(h * w, dtype=np.int32).reshape(h, w)
    t2 = tight_thresh * tight_thresh
    cr2 = consensus_radius * consensus_radius
    agree = np.zeros(h * w, dtype=np.int16)
    edge_u_parts: list[np.ndarray] = []
    edge_v_parts: list[np.ndarray] = []

    for dy, dx in _disk_half_offsets(wide_radius, include_knights=False):
        y0, y1 = 0, h - dy
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        p_lab = lab[y0:y1, x0:x1]
        q_lab = lab[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        d2 = _pole_dist_sq(p_lab, q_lab, pole_alpha=pole_alpha)
        hit = d2 <= t2
        if np.any(hit):
            u_hit = idx_grid[y0:y1, x0:x1][hit]
            v_hit = idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][hit]
            edge_u_parts.append(u_hit)
            edge_v_parts.append(v_hit)
            if dy * dy + dx * dx <= cr2:
                np.add.at(agree, u_hit, 1)
                np.add.at(agree, v_hit, 1)

    if edge_u_parts:
        eu = np.concatenate(edge_u_parts)
        ev = np.concatenate(edge_v_parts)
        if min_agree > 0:
            keep = (agree[eu] >= min_agree) & (agree[ev] >= min_agree)
            eu = eu[keep]
            ev = ev[keep]
        parent = _union_find_edges(h * w, eu, ev)
    else:
        parent = np.arange(h * w, dtype=np.int32)

    raw = (parent + 1).reshape(h, w)
    return _remap_nonzero_sequential(raw)


def step_03_rough_rescan(
    step2_map: np.ndarray,
    n_groups_2: int,
    lab: np.ndarray,
    rough_nbr_thresh: float = 4.2,
    tighter_radius: int = 2,
    looser_thresh: float = 5.2,
    pole_alpha: float = 0.35,
    attach_clean_max_px: int = 12,
    border_peel_de: float = 6.8,
) -> tuple[np.ndarray, int, int]:
    """Step 3: Heal rough/stray pools without forming AA border crusts or linking clean groups.

    1) Clean cohesive groups remain locked (never merged with each other).
    2) Peel up to 2px of clean-adjacent rough border (JPEG 4:2:0 crust) onto its single
       closest touching clean group within `border_peel_de` so edge halos don't weld into
       fake ribbons in 3b.
    3) Remaining rough pixels link to each other at tighter radius + looser threshold
       (capped by live merged-mean span <= looser_thresh * 1.45) to heal lines, irises,
       and catchlights.
    4) Any still-tiny strays touching a clean group within looser_thresh attach individually.
    """
    h, w = step2_map.shape
    same8 = _same_8nbr_counts(step2_map)
    flat_lbl = step2_map.ravel()
    counts = np.bincount(flat_lbl, minlength=n_groups_2 + 1)
    sum_same = np.bincount(flat_lbl, weights=same8.ravel(), minlength=n_groups_2 + 1)
    mean_same = sum_same / np.maximum(counts, 1)

    is_rough_grp = np.zeros(n_groups_2 + 1, dtype=bool)
    is_rough_grp[1:] = (mean_same[1:] < rough_nbr_thresh) | (counts[1:] < attach_clean_max_px)
    n_rough_groups = int(np.sum(is_rough_grp[1:]))

    rough_mask = is_rough_grp[step2_map]
    clean_mask = ~rough_mask

    out_clean, n_clean = _remap_nonzero_sequential(np.where(clean_mask, step2_map, 0))
    if not np.any(rough_mask):
        return out_clean, n_clean, 0

    # 3a. Peel 1-2px JPEG border crusts onto closest touching clean plateau (never linking clean groups)
    if n_clean > 0:
        clean_means = _compute_means_masked(out_clean, clean_mask, lab, n_clean)
        peel2 = border_peel_de * border_peel_de
        for _ in range(2):
            best_c = np.zeros((h, w), dtype=np.int32)
            best_d2 = np.full((h, w), peel2 + 1e-6, dtype=np.float32)
            pad_c = np.pad(out_clean, ((1, 1), (1, 1)), mode="constant", constant_values=0)
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                nc = pad_c[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                cand = rough_mask & (nc > 0)
                if not np.any(cand):
                    continue
                d2_c = np.where(cand, _pole_dist_sq(lab, clean_means[nc], pole_alpha=pole_alpha), 1e18)
                better = cand & (d2_c < best_d2)
                if np.any(better):
                    best_d2[better] = d2_c[better]
                    best_c[better] = nc[better]
            attached = best_c > 0
            if not np.any(attached):
                break
            out_clean[attached] = best_c[attached]
            clean_mask |= attached
            rough_mask &= ~attached

    if not np.any(rough_mask):
        return out_clean, n_clean, n_rough_groups

    # 3b. Bounded rough-to-rough rescan at tighter_radius + looser_thresh (shortest-edge-first)
    idx_grid = np.arange(h * w, dtype=np.int32).reshape(h, w)
    t2 = looser_thresh * looser_thresh
    span_cap = looser_thresh * 1.45
    cand_u_parts: list[np.ndarray] = []
    cand_v_parts: list[np.ndarray] = []
    cand_d2_parts: list[np.ndarray] = []

    for dy, dx in _disk_half_offsets(tighter_radius, include_knights=True):
        y0, y1 = 0, h - dy
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        both = rough_mask[y0:y1, x0:x1] & rough_mask[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        if not np.any(both):
            continue
        p_lab = lab[y0:y1, x0:x1]
        q_lab = lab[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        d2 = _pole_dist_sq(p_lab, q_lab, pole_alpha=pole_alpha)
        hit = both & (d2 <= t2)
        if np.any(hit):
            cand_u_parts.append(idx_grid[y0:y1, x0:x1][hit])
            cand_v_parts.append(idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx][hit])
            cand_d2_parts.append(d2[hit])

    # Span-capped union on rough pixels prevents steep AA halos from chaining whole borders
    parent_r = np.arange(h * w, dtype=np.int32)
    if cand_u_parts:
        cu = np.concatenate(cand_u_parts)
        cv_arr = np.concatenate(cand_v_parts)
        cd2 = np.concatenate(cand_d2_parts)
        order = np.argsort(cd2)
        flat_lab = lab.reshape(-1, 3)
        rL = flat_lab[:, 0].astype(np.float32).tolist()
        ra = flat_lab[:, 1].astype(np.float32).tolist()
        rb = flat_lab[:, 2].astype(np.float32).tolist()
        wt = [1] * (h * w)
        plist = parent_r.tolist()
        cap2 = span_cap * span_cap

        def find_r(x: int) -> int:
            while plist[x] != x:
                plist[x] = plist[plist[x]]
                x = plist[x]
            return x

        for idx in order.tolist():
            r1 = find_r(int(cu[idx]))
            r2 = find_r(int(cv_arr[idx]))
            if r1 == r2:
                continue
            mL1, ma1, mb1 = rL[r1], ra[r1], rb[r1]
            mL2, ma2, mb2 = rL[r2], ra[r2], rb[r2]
            d50 = 0.5 * (mL1 + mL2) - 50.0
            s_l = 1.0 + 0.015 * (d50 * d50) / ((20.0 + d50 * d50) ** 0.5)
            sp = 1.0 + pole_alpha * (s_l - 1.0)
            dL = (mL1 - mL2) / sp
            da = ma1 - ma2
            db = mb1 - mb2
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
        roots = parent_r.reshape(h, w)

    rough_raw = np.where(rough_mask, roots + 1, 0)
    out_rough, n_rough_out = _remap_nonzero_sequential(rough_raw)

    # 3c. Attach tiny surviving strays (< attach_clean_max_px) to closest touching clean group
    if n_clean > 0 and n_rough_out > 0:
        r_cnts = np.bincount(out_rough.ravel(), minlength=n_rough_out + 1)
        tiny_rough = (out_rough > 0) & (r_cnts[out_rough] < attach_clean_max_px)
        if np.any(tiny_rough):
            clean_means = _compute_means_masked(out_clean, clean_mask, lab, n_clean)
            best_c = np.zeros((h, w), dtype=np.int32)
            best_d2 = np.full((h, w), t2 + 1e-6, dtype=np.float32)
            pad_c = np.pad(out_clean, ((1, 1), (1, 1)), mode="constant", constant_values=0)
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                nc = pad_c[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                cand = tiny_rough & (nc > 0)
                if not np.any(cand):
                    continue
                d2_c = np.where(cand, _pole_dist_sq(lab, clean_means[nc], pole_alpha=pole_alpha), 1e18)
                better = cand & (d2_c < best_d2)
                if np.any(better):
                    best_d2[better] = d2_c[better]
                    best_c[better] = nc[better]
            attached = best_c > 0
            if np.any(attached):
                clean_mask = clean_mask | attached
                out_clean = np.where(attached, best_c, out_clean)
                out_rough = np.where(attached, 0, out_rough)
                out_rough, n_rough_out = _remap_nonzero_sequential(out_rough)

    combined = np.where(clean_mask, out_clean, out_rough + n_clean).astype(np.int32)
    return combined, n_clean + n_rough_out, n_rough_groups


def step_04_filter_outliers(label_map: np.ndarray, n_groups: int, min_mass: int = 12) -> tuple[np.ndarray, int]:
    """Step 4: Any whole group with pixel mass < min_mass becomes outlier (0)."""
    counts = np.bincount(label_map.ravel(), minlength=n_groups + 1)
    keep = np.zeros(n_groups + 1, dtype=bool)
    keep[1:] = counts[1:] >= min_mass
    filtered = np.where(keep[label_map], label_map, 0).astype(np.int32)
    return _remap_nonzero_sequential(filtered)


def step_05_rescue_bridge(
    step4_map: np.ndarray,
    n_groups_4: int,
    lab: np.ndarray,
    rescue_thresh: float = 3.6,
    rescue_jump: float = 2.8,
    rescue_steep_max: float = 6.5,
    max_hops: int = 7,
    pole_alpha: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Step 5: Rescue non-steep outlier chains bridging disconnected pieces of the same Step-4 group."""
    h, w = step4_map.shape
    out = step4_map.copy()
    outlier_mask = step4_map == 0
    if not np.any(outlier_mask) or n_groups_4 == 0:
        return out, 0

    # Local max 8-neighbor steepness per pixel (hard ink / sharp edges won't act as bridge)
    pad_lab = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    max_step = np.zeros((h, w), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            d = np.sqrt(_pole_dist_sq(lab, pad_lab[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx], pole_alpha=pole_alpha))
            max_step = np.maximum(max_step, d)

    gentle_outlier = outlier_mask & (max_step <= rescue_steep_max)
    if not np.any(gentle_outlier):
        return out, 0

    # Identify spatial islands inside each Step-4 group BEFORE Step 6 splits them globally
    island_map, _ = _split_8connected_islands(step4_map)

    # Which Step-4 groups have >= 2 spatially disconnected islands?
    grp_islands: dict[int, set[int]] = defaultdict(set)
    # Sample unique (step4, island) pairs cleanly via vectorized unique
    pos = step4_map > 0
    pairs = np.unique(np.stack([step4_map[pos], island_map[pos]], axis=1), axis=0)
    for g_id, isl_id in pairs.tolist():
        grp_islands[g_id].add(isl_id)

    multi_island_groups = {g for g, s in grp_islands.items() if len(s) >= 2}
    if not multi_island_groups:
        return out, 0

    means = _compute_means_masked(step4_map, pos, lab, n_groups_4)

    # Find gentle outlier pixels 8-adjacent to any multi-island group pixel
    multi_lut = np.zeros(n_groups_4 + 1, dtype=bool)
    for g in multi_island_groups:
        multi_lut[g] = True

    pad_s4 = np.pad(step4_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    pad_isl = np.pad(island_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    oys, oxs = np.nonzero(gentle_outlier)

    # Bounded Python BFS over gentle outliers bordering multi-island groups
    nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    # Map pixel idx -> (group, island_origin, hop, parent_idx)
    visited: dict[int, tuple[int, int, int, int]] = {}
    q: deque[tuple[int, int, int, int, int]] = deque()  # (y, x, g, isl, hop)

    L_arr = lab[..., 0]
    a_arr = lab[..., 1]
    b_arr = lab[..., 2]
    r_thresh2 = rescue_thresh * rescue_thresh
    r_jump2 = rescue_jump * rescue_jump

    for y, x in zip(oys.tolist(), oxs.tolist()):
        py, px = y + 1, x + 1
        pL, pa, pb = float(L_arr[y, x]), float(a_arr[y, x]), float(b_arr[y, x])
        best_g = 0
        best_isl = 0
        best_d2 = r_thresh2 + 1e-6
        for dy, dx in nbr8:
            ng = int(pad_s4[py + dy, px + dx])
            if ng <= 0 or not multi_lut[ng]:
                continue
            mL, ma, mb = float(means[ng, 0]), float(means[ng, 1]), float(means[ng, 2])
            s_p = float(_pole_sl(0.5 * (pL + mL), pole_alpha))
            d2 = ((pL - mL) / s_p) ** 2 + (pa - ma) ** 2 + (pb - mb) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_g = ng
                best_isl = int(pad_isl[py + dy, px + dx])
        if best_g > 0:
            pidx = y * w + x
            visited[pidx] = (best_g, best_isl, 1, -1)
            q.append((y, x, best_g, best_isl, 1))

    bridge_meet_pairs: list[tuple[int, int, int]] = []  # (pidx_a, pidx_b, group_id)

    while q:
        y, x, g, isl, hop = q.popleft()
        if hop >= max_hops:
            continue
        pidx = y * w + x
        pL, pa, pb = float(L_arr[y, x]), float(a_arr[y, x]), float(b_arr[y, x])
        mL, ma, mb = float(means[g, 0]), float(means[g, 1]), float(means[g, 2])

        for dy, dx in nbr8:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            nidx = ny * w + nx
            ng = int(step4_map[ny, nx])
            if ng == g:
                nisl = int(island_map[ny, nx])
                if nisl != isl:
                    bridge_meet_pairs.append((pidx, -1, g))
                continue
            if not gentle_outlier[ny, nx]:
                continue

            nL, na, nb = float(L_arr[ny, nx]), float(a_arr[ny, nx]), float(b_arr[ny, nx])
            s_step = float(_pole_sl(0.5 * (pL + nL), pole_alpha))
            step_d2 = ((pL - nL) / s_step) ** 2 + (pa - na) ** 2 + (pb - nb) ** 2
            if step_d2 > r_jump2:
                continue

            s_m = float(_pole_sl(0.5 * (nL + mL), pole_alpha))
            mean_d2 = ((nL - mL) / s_m) ** 2 + (na - ma) ** 2 + (nb - mb) ** 2
            if mean_d2 > r_thresh2:
                continue

            prev = visited.get(nidx)
            if prev is not None:
                pg, pisl, _, _ = prev
                if pg == g and pisl != isl:
                    bridge_meet_pairs.append((pidx, nidx, g))
                continue

            visited[nidx] = (g, isl, hop + 1, pidx)
            q.append((ny, nx, g, isl, hop + 1))

    # Trace back exact bridge paths between met islands of the same group
    rescued = 0
    for pidx_a, pidx_b, g in bridge_meet_pairs:
        for cur in (pidx_a, pidx_b):
            while cur >= 0:
                cy, cx = divmod(cur, w)
                if out[cy, cx] == 0:
                    out[cy, cx] = g
                    rescued += 1
                info = visited.get(cur)
                if info is None:
                    break
                cur = info[3]

    return out, rescued


def step_06_split_contiguous(step5_map: np.ndarray) -> tuple[np.ndarray, int]:
    """Step 6: Split every non-contiguous group into strictly 8-connected islands."""
    return _split_8connected_islands(step5_map)


def step_07_filter_outliers_islands(step6_map: np.ndarray, n_islands_6: int, min_mass_2: int = 12) -> tuple[np.ndarray, int]:
    """Step 7: Any contiguous island smaller than min_mass_2 becomes outlier (0)."""
    return step_04_filter_outliers(step6_map, n_islands_6, min_mass=min_mass_2)


def step_08_combine_outliers(step7_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Step 8: Combine all contiguous outlier pixels into clusterfucks (`outlier_pool`, `cluster_map`)."""
    outlier_pool = step7_map == 0
    n_cc, cc_map = cv2.connectedComponents(outlier_pool.astype(np.uint8), connectivity=8)
    return outlier_pool, cc_map.astype(np.int32), max(0, n_cc - 1)


def step_09_demote_errant_seeds(
    step7_map: np.ndarray,
    n_seeds_7: int,
    lab: np.ndarray,
    lin_rgb: np.ndarray | None = None,
    errant_max_px: int = 10,
    outlier_border_frac: float = 0.72,
    rough_nbr_thresh: float = 3.4,
    max_lab_std: float = 6.5,
    contrast_protect_de: float = 20.0,
    aa_perp_lin_max: float = 0.075,
    aa_dark_l_floor: float = 18.0,
    crust_max_px: int = 55,
    crust_de_max: float = 8.5,
) -> tuple[np.ndarray, int, int]:
    """Step 9: Demote tiny low-contrast rogue border seeds AND collinear linear-RGB AA ribbons back to 0."""
    if n_seeds_7 == 0:
        return step7_map.copy(), 0, 0

    h, w = step7_map.shape
    flat_lbl = step7_map.ravel()
    counts = np.bincount(flat_lbl, minlength=n_seeds_7 + 1)

    same8 = _same_8nbr_counts(step7_map)
    sum_same = np.bincount(flat_lbl, weights=same8.ravel(), minlength=n_seeds_7 + 1)
    mean_same = sum_same / np.maximum(counts, 1)

    # Compute 4-connected foreign border contacts, outlier border contacts & min neighbor contrast
    total_border = np.zeros(n_seeds_7 + 1, dtype=np.int32)
    out_border = np.zeros(n_seeds_7 + 1, dtype=np.int32)
    sum_nbr_de = np.zeros(n_seeds_7 + 1, dtype=np.float32)

    means = _compute_means_masked(step7_map, step7_map > 0, lab, n_seeds_7)

    for (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) in (
        ((0, h, 0, w - 1), (0, h, 1, w)),
        ((0, h - 1, 0, w), (1, h, 0, w)),
    ):
        a = step7_map[ay0:ay1, ax0:ax1]
        b = step7_map[by0:by1, bx0:bx1]
        diff = a != b
        if not np.any(diff):
            continue
        la = lab[ay0:ay1, ax0:ax1][diff]
        lb = lab[by0:by1, bx0:bx1][diff]
        ua = a[diff]
        ub = b[diff]
        ma = ua > 0
        mb = ub > 0
        if np.any(ma):
            np.add.at(total_border, ua[ma], 1)
            np.add.at(out_border, ua[ma & (ub == 0)], 1)
            de_a = np.linalg.norm(means[ua[ma]] - lb[ma], axis=-1).astype(np.float32)
            np.add.at(sum_nbr_de, ua[ma], de_a)
        if np.any(mb):
            np.add.at(total_border, ub[mb], 1)
            np.add.at(out_border, ub[mb & (ua == 0)], 1)
            de_b = np.linalg.norm(means[ub[mb]] - la[mb], axis=-1).astype(np.float32)
            np.add.at(sum_nbr_de, ub[mb], de_b)

    out_frac = out_border / np.maximum(total_border, 1)
    mean_border_de = sum_nbr_de / np.maximum(total_border, 1)

    # Per-group Lab std
    pix_diff2 = np.sum((lab - means[step7_map]) ** 2, axis=-1).ravel()
    sum_diff2 = np.bincount(flat_lbl, weights=pix_diff2, minlength=n_seeds_7 + 1)
    lab_std = np.sqrt(sum_diff2 / np.maximum(counts, 1))

    errant = np.zeros(n_seeds_7 + 1, dtype=bool)
    errant[1:] = (
        (counts[1:] <= errant_max_px)
        & (out_frac[1:] >= outlier_border_frac)
        & ((mean_same[1:] < rough_nbr_thresh) | (lab_std[1:] > max_lab_std))
        & (mean_border_de[1:] < contrast_protect_de)
    )

    # Collinear Linear-RGB AA Border-Sleeve Demotion (global single DT + look-across for 2px ramps)
    if lin_rgb is not None:
        foreign_edge = np.zeros((h, w), dtype=np.uint8)
        foreign_edge[:, :-1] |= (step7_map[:, 1:] != step7_map[:, :-1]).astype(np.uint8)
        foreign_edge[:-1, :] |= (step7_map[1:, :] != step7_map[:-1, :]).astype(np.uint8)
        dt = cv2.distanceTransform(1 - foreign_edge, cv2.DIST_L2, 3)

        max_dt = np.zeros(n_seeds_7 + 1, dtype=np.float32)
        np.maximum.at(max_dt, flat_lbl, dt.ravel())
        thin_frac = np.bincount(flat_lbl, weights=(dt <= 1.5).ravel(), minlength=n_seeds_7 + 1) / np.maximum(counts, 1)

        is_aa_cand = np.zeros(n_seeds_7 + 1, dtype=bool)
        is_aa_cand[1:] = (
            (thin_frac[1:] >= 0.85)
            & (max_dt[1:] <= 1.85)
            & (counts[1:] >= 6)
            & (means[1:, 0] >= aa_dark_l_floor)
        )
        if np.any(is_aa_cand):
            lin_means = _compute_means_masked(step7_map, step7_map > 0, lin_rgb, n_seeds_7)
            is_bulky = np.zeros(n_seeds_7 + 1, dtype=bool)
            is_bulky[1:] = (~is_aa_cand[1:]) & ((max_dt[1:] >= 2.0) | (counts[1:] >= 45))

            flanks: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
            for dy, dx, wt in ((0, 1, 3), (1, 0, 3), (0, 2, 2), (2, 0, 2), (0, 3, 1), (3, 0, 1)):
                a = step7_map[: h - dy, : w - dx]
                b = step7_map[dy:, dx:]
                # Candidate touching a bulky neighbor
                c_ab = (a != b) & is_aa_cand[a] & is_bulky[b]
                if np.any(c_ab):
                    pairs, pcnt = np.unique(np.stack([a[c_ab], b[c_ab]], axis=1), axis=0, return_counts=True)
                    for (s_id, n_id), k in zip(pairs.tolist(), pcnt.tolist()):
                        flanks[s_id][n_id] += k * wt
                c_ba = (a != b) & is_aa_cand[b] & is_bulky[a]
                if np.any(c_ba):
                    pairs, pcnt = np.unique(np.stack([b[c_ba], a[c_ba]], axis=1), axis=0, return_counts=True)
                    for (s_id, n_id), k in zip(pairs.tolist(), pcnt.tolist()):
                        flanks[s_id][n_id] += k * wt

            for s_id, nbrs in flanks.items():
                if errant[s_id]:
                    continue
                top_sorted = sorted(nbrs.items(), key=lambda x: -x[1])
                # Single-parent thin JPEG crust (<= crust_max_px, >=65% contact with >=4x bulky parent within crust_de_max)
                tot_w = sum(nbrs.values())
                a_id, a_w = top_sorted[0]
                if (
                    counts[s_id] <= crust_max_px
                    and tot_w > 0
                    and (a_w / tot_w) >= 0.65
                    and counts[a_id] >= max(80, int(counts[s_id] * 4))
                    and float(np.sqrt(_pole_dist_sq(means[s_id], means[a_id]))) <= crust_de_max
                ):
                    errant[s_id] = True
                    continue
                if len(top_sorted) < 2:
                    continue
                a_id, b_id = top_sorted[0][0], top_sorted[1][0]
                if counts[a_id] <= counts[s_id] or counts[b_id] <= counts[s_id]:
                    continue
                lA = lin_means[a_id]
                lB = lin_means[b_id]
                lS = lin_means[s_id]
                AB = lB - lA
                ab2 = float(np.dot(AB, AB))
                if ab2 < 0.08 * 0.08:
                    continue
                t = float(np.dot(lS - lA, AB) / ab2)
                if not (0.06 <= t <= 0.94):
                    continue
                perp = float(np.linalg.norm(lS - (lA + t * AB)))
                if perp <= aa_perp_lin_max:
                    errant[s_id] = True

    n_demoted = int(np.sum(errant[1:]))
    cleaned = np.where(errant[step7_map], 0, step7_map).astype(np.int32)
    out_map, n_kept = _remap_nonzero_sequential(cleaned)
    return out_map, n_kept, n_demoted


def step_10_best_first_propagate(
    step9_map: np.ndarray,
    n_seeds_9: int,
    lab: np.ndarray,
    pole_alpha: float = 0.35,
    step_tie_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Step 10: Globally best-first propagation from clean island edges into outlier pool."""
    h, w = step9_map.shape
    core_mask = step9_map > 0
    if n_seeds_9 == 0 or not np.any(step9_map == 0):
        return step9_map.copy(), core_mask

    core_means = _compute_means_masked(step9_map, core_mask, lab, n_seeds_9)

    # 1-px padded layout eliminates all boundary checks inside the priority queue loop
    h1, w1 = h + 2, w + 2
    lbl_pad = np.full((h1, w1), -2, dtype=np.int32)
    lbl_pad[1 : h + 1, 1 : w + 1] = step9_map
    lbl_list = lbl_pad.ravel().tolist()

    lab_pad = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    L_list = lab_pad[..., 0].ravel().tolist()
    a_list = lab_pad[..., 1].ravel().tolist()
    b_list = lab_pad[..., 2].ravel().tolist()

    mL_list = core_means[:, 0].tolist()
    ma_list = core_means[:, 1].tolist()
    mb_list = core_means[:, 2].tolist()

    def _pdist(pL: float, pa: float, pb: float, qL: float, qa: float, qb: float) -> float:
        d50 = 0.5 * (pL + qL) - 50.0
        s_l = 1.0 + 0.015 * (d50 * d50) / ((20.0 + d50 * d50) ** 0.5)
        sp = 1.0 + pole_alpha * (s_l - 1.0)
        dL = (pL - qL) / sp
        da = pa - qa
        db = pb - qb
        return (dL * dL + da * da + db * db) ** 0.5

    nbr_offs = (-w1 - 1, -w1, -w1 + 1, -1, 1, w1 - 1, w1, w1 + 1)
    best_dist = [1e18] * (h1 * w1)
    pq: list[tuple[float, int, int]] = []

    # Seed frontier: outlier pixels (lbl == 0) 8-adjacent to any seed pixel (lbl > 0)
    oys, oxs = np.nonzero(step9_map == 0)
    for y, x in zip(oys.tolist(), oxs.tolist()):
        q = (y + 1) * w1 + (x + 1)
        qL, qa, qb = L_list[q], a_list[q], b_list[q]
        best_d = 1e18
        best_g = 0
        for off in nbr_offs:
            p = q + off
            g = lbl_list[p]
            if g <= 0:
                continue
            d = _pdist(qL, qa, qb, mL_list[g], ma_list[g], mb_list[g]) + step_tie_weight * _pdist(
                qL, qa, qb, L_list[p], a_list[p], b_list[p]
            )
            if d < best_d:
                best_d = d
                best_g = g
        if best_g > 0:
            best_dist[q] = best_d
            heapq.heappush(pq, (best_d, q, best_g))

    heappop = heapq.heappop
    heappush = heapq.heappush
    while pq:
        d, q, g = heappop(pq)
        if lbl_list[q] != 0:
            continue
        lbl_list[q] = g
        qL, qa, qb = L_list[q], a_list[q], b_list[q]
        mL, ma, mb = mL_list[g], ma_list[g], mb_list[g]
        for off in nbr_offs:
            nq = q + off
            if lbl_list[nq] != 0:
                continue
            nL, na, nb = L_list[nq], a_list[nq], b_list[nq]
            nd = _pdist(nL, na, nb, mL, ma, mb) + step_tie_weight * _pdist(nL, na, nb, qL, qa, qb)
            if nd < best_dist[nq]:
                best_dist[nq] = nd
                heappush(pq, (nd, nq, g))

    out_pad = np.array(lbl_list, dtype=np.int32).reshape(h1, w1)
    out = out_pad[1 : h + 1, 1 : w + 1].copy()
    return out, core_mask


def step_11_compute_means(
    step10_map: np.ndarray,
    core_mask: np.ndarray,
    lab: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Step 11: Calculate group means from core interior pixels and paint settled RGB."""
    means = _compute_means_masked(step10_map, core_mask, lab, n_groups)
    mean_rgb_lut = lab_std_to_rgb_u8(means)
    painted_rgb = mean_rgb_lut[step10_map]
    return painted_rgb, means


def step_12_narrow_merge(
    step10_map: np.ndarray,
    core_mask: np.ndarray,
    step11_means: np.ndarray,
    lab: np.ndarray,
    n_groups: int,
    narrow_radius: int = 2,
    narrow_merge_de: float = 3.0,
    pole_alpha: float = 0.35,
    dark_ink_l_max: float = 18.0,
    dark_ink_c_max: float = 22.0,
    dark_ink_de: float = 12.0,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Step 12: Fresh narrow-radius / adjacency merge on settled means + dark ink unification."""
    if n_groups <= 1:
        rgb_lut = lab_std_to_rgb_u8(step11_means)
        return step10_map.copy(), n_groups, step11_means, rgb_lut[step10_map]

    h, w = step10_map.shape
    # Gather unique candidate group pairs within narrow_radius
    pair_chunks: list[np.ndarray] = []
    for dy, dx in _disk_half_offsets(narrow_radius, include_knights=False):
        y0, y1 = 0, h - dy
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        a = step10_map[y0:y1, x0:x1]
        b = step10_map[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        diff = (a != b) & (a > 0) & (b > 0)
        if np.any(diff):
            ua = a[diff]
            ub = b[diff]
            lo = np.minimum(ua, ub)
            hi = np.maximum(ua, ub)
            pair_chunks.append(np.unique(np.stack([lo, hi], axis=1), axis=0))

    if not pair_chunks:
        rgb_lut = lab_std_to_rgb_u8(step11_means)
        return step10_map.copy(), n_groups, step11_means, rgb_lut[step10_map]

    all_pairs = np.unique(np.concatenate(pair_chunks, axis=0), axis=0)
    pa = all_pairs[:, 0]
    pb = all_pairs[:, 1]
    d_arr = np.sqrt(_pole_dist_sq(step11_means[pa], step11_means[pb], pole_alpha=pole_alpha))
    chroma = np.hypot(step11_means[:, 1], step11_means[:, 2])
    is_dark_ink = (step11_means[:, 0] < dark_ink_l_max) & (chroma < dark_ink_c_max)
    both_ink = is_dark_ink[pa] & is_dark_ink[pb]
    pair_thresh = np.where(both_ink, dark_ink_de, narrow_merge_de)
    cand_mask = d_arr <= pair_thresh
    if not np.any(cand_mask):
        rgb_lut = lab_std_to_rgb_u8(step11_means)
        return step10_map.copy(), n_groups, step11_means, rgb_lut[step10_map]

    cand_pairs = all_pairs[cand_mask]
    cand_d = d_arr[cand_mask]
    cand_ink = both_ink[cand_mask]
    order = np.argsort(cand_d)

    # Shortest-distance-first union checking live merged-mean distance to stop gradient chains
    parent = np.arange(n_groups + 1, dtype=np.int32)
    live_means = step11_means.copy()
    core_lbl = np.where(core_mask, step10_map, 0)
    core_cnt = np.bincount(core_lbl.ravel(), minlength=n_groups + 1).astype(np.float32)
    fallback_cnt = np.bincount(step10_map.ravel(), minlength=n_groups + 1).astype(np.float32)
    weights = np.where(core_cnt > 0, core_cnt, np.maximum(fallback_cnt, 1.0))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx in order.tolist():
        g1 = int(cand_pairs[idx, 0])
        g2 = int(cand_pairs[idx, 1])
        r1, r2 = find(g1), find(g2)
        if r1 == r2:
            continue
        limit = dark_ink_de if cand_ink[idx] else narrow_merge_de
        cur_d = float(np.sqrt(_pole_dist_sq(live_means[r1], live_means[r2], pole_alpha=pole_alpha)))
        if cur_d <= limit:
            keep, drop = (r1, r2) if weights[r1] >= weights[r2] else (r2, r1)
            w_tot = weights[keep] + weights[drop]
            live_means[keep] = (live_means[keep] * weights[keep] + live_means[drop] * weights[drop]) / max(w_tot, 1.0)
            weights[keep] = w_tot
            parent[drop] = keep

    lut = np.array([find(i) for i in range(n_groups + 1)], dtype=np.int32)
    merged_raw = lut[step10_map]
    final_map, final_groups = _remap_nonzero_sequential(merged_raw)
    final_means = _compute_means_masked(final_map, core_mask, lab, final_groups)
    final_rgb = lab_std_to_rgb_u8(final_means)[final_map]
    return final_map, final_groups, final_means, final_rgb


# ---------------------------------------------------------------------------
# Public Pipeline Entrypoint
# ---------------------------------------------------------------------------

def run_celmite_phase1(
    image_bgr: np.ndarray,
    pole_alpha: float = 0.35,
    wide_radius: int = 5,
    tight_thresh: float = 1.8,
    min_agree: int = 8,
    rough_nbr_thresh: float = 4.2,
    tighter_radius: int = 2,
    looser_thresh: float = 5.2,
    min_mass_1: int = 6,
    min_mass_2: int = 6,
    rescue_thresh: float = 3.6,
    errant_max_px: int = 10,
    narrow_radius: int = 2,
    narrow_merge_de: float = 3.0,
) -> dict:
    """Execute Steps 1–12 of Celmite Phase 1 explicitly and return all intermediate maps & timings."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    # Step 1
    t = time.perf_counter()
    s1 = step_01_convert(image_bgr, pole_alpha=pole_alpha)
    lab = s1["lab"]
    timings["step_01"] = time.perf_counter() - t

    # Step 2
    t = time.perf_counter()
    s2_map, n2 = step_02_wide_grouping(
        lab, wide_radius=wide_radius, tight_thresh=tight_thresh, pole_alpha=pole_alpha, min_agree=min_agree
    )
    timings["step_02"] = time.perf_counter() - t

    # Step 3
    t = time.perf_counter()
    s3_map, n3, n_rough = step_03_rough_rescan(
        s2_map, n2, lab,
        rough_nbr_thresh=rough_nbr_thresh,
        tighter_radius=tighter_radius,
        looser_thresh=looser_thresh,
        pole_alpha=pole_alpha,
    )
    timings["step_03"] = time.perf_counter() - t

    # Step 4
    t = time.perf_counter()
    s4_map, n4 = step_04_filter_outliers(s3_map, n3, min_mass=min_mass_1)
    timings["step_04"] = time.perf_counter() - t

    # Step 5
    t = time.perf_counter()
    s5_map, n_rescued = step_05_rescue_bridge(s4_map, n4, lab, rescue_thresh=rescue_thresh, pole_alpha=pole_alpha)
    timings["step_05"] = time.perf_counter() - t

    # Step 6
    t = time.perf_counter()
    s6_map, n6 = step_06_split_contiguous(s5_map)
    timings["step_06"] = time.perf_counter() - t

    # Step 7
    t = time.perf_counter()
    s7_map, n7 = step_07_filter_outliers_islands(s6_map, n6, min_mass_2=min_mass_2)
    timings["step_07"] = time.perf_counter() - t

    # Step 8
    t = time.perf_counter()
    s8_pool, s8_cluster_map, n_clusters = step_08_combine_outliers(s7_map)
    timings["step_08"] = time.perf_counter() - t

    # Step 9
    t = time.perf_counter()
    s9_map, n9, n_demoted = step_09_demote_errant_seeds(
        s7_map, n7, lab, lin_rgb=s1["lin_rgb"], errant_max_px=errant_max_px
    )
    timings["step_09"] = time.perf_counter() - t

    # Step 10
    t = time.perf_counter()
    s10_map, core_mask = step_10_best_first_propagate(s9_map, n9, lab, pole_alpha=pole_alpha)
    timings["step_10"] = time.perf_counter() - t

    # Step 11
    t = time.perf_counter()
    s11_rgb, s11_means = step_11_compute_means(s10_map, core_mask, lab, n9)
    timings["step_11"] = time.perf_counter() - t

    # Step 12
    t = time.perf_counter()
    s12_map, n12, s12_means, s13_rgb = step_12_narrow_merge(
        s10_map, core_mask, s11_means, lab, n9,
        narrow_radius=narrow_radius,
        narrow_merge_de=narrow_merge_de,
        pole_alpha=pole_alpha,
    )
    timings["step_12"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0

    return {
        "final_map": s12_map,
        "mapped_rgb": s13_rgb,
        "final_groups": n12,
        "final_means_lab": s12_means,
        "step_01": s1,
        "step_02_map": s2_map,
        "step_03_map": s3_map,
        "step_04_map": s4_map,
        "step_05_map": s5_map,
        "step_06_map": s6_map,
        "step_07_map": s7_map,
        "step_08_outlier_pool": s8_pool,
        "step_08_cluster_map": s8_cluster_map,
        "step_09_map": s9_map,
        "step_10_map": s10_map,
        "step_11_rgb": s11_rgb,
        "step_12_map": s12_map,
        "core_mask": core_mask,
        "counts": {
            "step_02_groups": n2,
            "step_03_rough_flagged": n_rough,
            "step_03_groups": n3,
            "step_04_groups": n4,
            "step_05_rescued_px": n_rescued,
            "step_06_islands": n6,
            "step_07_islands": n7,
            "step_08_outlier_px": int(np.sum(s8_pool)),
            "step_08_clusters": n_clusters,
            "step_09_seeds": n9,
            "step_09_demoted_seeds": n_demoted,
            "step_09_outlier_px": int(np.sum(s9_map == 0)),
            "step_10_remaining_outliers": int(np.sum(s10_map == 0)),
            "step_12_final_groups": n12,
        },
        "timings": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Celmite Phase 1 (12 explicit steps)")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("research/celmite_lab/outputs"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_celmite_phase1(img)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_png = args.out_dir / "celmite_phase1_final.png"
    cv2.imwrite(str(out_png), cv2.cvtColor(res["mapped_rgb"], cv2.COLOR_RGB2BGR))

    c = res["counts"]
    tm = res["timings"]
    print(f"Celmite Phase 1 completed in {tm['total']:.2f}s -> {out_png}")
    print(f"  Step 1 Convert     : {tm['step_01']:.2f}s (BGR/RGB/HSV/CIELAB/OKLCH)")
    print(f"  Step 2 Wide Group  : {tm['step_02']:.2f}s -> {c['step_02_groups']:,} groups")
    print(f"  Step 3 Rough Rescan: {tm['step_03']:.2f}s -> {c['step_03_rough_flagged']:,} rough flagged -> {c['step_03_groups']:,} groups")
    print(f"  Step 4 Outliers #1 : {tm['step_04']:.2f}s -> {c['step_04_groups']:,} groups kept")
    print(f"  Step 5 Rescue Pass : {tm['step_05']:.2f}s -> {c['step_05_rescued_px']:,} bridge px rescued")
    print(f"  Step 6 Split Island: {tm['step_06']:.2f}s -> {c['step_06_islands']:,} contiguous islands")
    print(f"  Step 7 Outliers #2 : {tm['step_07']:.2f}s -> {c['step_07_islands']:,} islands kept")
    print(f"  Step 8 Clusterfuck : {tm['step_08']:.2f}s -> {c['step_08_outlier_px']:,} outlier px in {c['step_08_clusters']:,} blobs")
    print(f"  Step 9 Errant Seed : {tm['step_09']:.2f}s -> demoted {c['step_09_demoted_seeds']:,} -> {c['step_09_seeds']:,} clean seeds ({c['step_09_outlier_px']:,} outlier px)")
    print(f"  Step 10 Best-First : {tm['step_10']:.2f}s -> remaining outliers: {c['step_10_remaining_outliers']}")
    print(f"  Step 11 Core Means : {tm['step_11']:.2f}s -> {c['step_09_seeds']:,} groups painted")
    print(f"  Step 12 Narrow Mrg : {tm['step_12']:.2f}s -> {c['step_12_final_groups']:,} final groups")


if __name__ == "__main__":
    main()
