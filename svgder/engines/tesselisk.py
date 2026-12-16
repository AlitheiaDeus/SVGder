"""Tesselisk Vectorizer: Scale-aware RGF -> Zero-shift Watershed RAG -> Law-Kang Depth & Amodal Bridging -> Crack-Edge Beziers -> Closed-Loop Residual QA."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import re
from typing import Literal

import cv2
import numpy as np

from svgder.curves import fit_closed_contour_to_commands, mask_to_svg_paths, rgb_to_hex
from svgder.engines.gremlin import _detect_background_mask

_CMD_TOKEN_RE = re.compile(r"[MLCZ]|-?\d+(?:\.\d+)?")


@dataclass
class TesseliskOptions:
    merge_delta_e: float = 4.5
    min_area: float = 14.0
    rgf_sigma: float = 0.75
    bridge_radius: int = 4
    residual_passes: int = 1
    residual_delta_e: float = 8.5
    tolerance: float = 0.85
    corner_angle_deg: float = 42.0
    background: Literal["auto", "transparent", "white"] = "auto"
    ink_on_top: bool = True
    cutout: bool = False


# ---------------------------------------------------------------------------
# Stage 0: Color-space math (OKLab & CIEDE2000) + Rolling Guidance Conditioning
# ---------------------------------------------------------------------------

def _srgb_u8_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to float32 OKLab (L in [0,1], a/b in ~[-0.4,0.4])."""
    srgb = rgb_u8.astype(np.float32) / 255.0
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
    return np.stack((L, a, b_ok), axis=-1)


def _rgb_u8_to_cielab_std(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image or (N, 3) array to standard CIELAB (L in [0,100], a/b centered at 0)."""
    reshaped = False
    orig_shape = rgb_u8.shape
    if rgb_u8.ndim == 2:
        arr = rgb_u8[:, None, :]
        reshaped = True
    else:
        arr = rgb_u8
    lab_cv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_std = np.empty_like(lab_cv)
    lab_std[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    lab_std[..., 1] = lab_cv[..., 1] - 128.0
    lab_std[..., 2] = lab_cv[..., 2] - 128.0
    if reshaped:
        return lab_std.reshape(orig_shape)
    return lab_std


def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference on (..., 3) CIELAB arrays."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-12)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    dh_raw = h2_p - h1_p
    prod_C = C1_p * C2_p
    dh_p = np.where(
        prod_C < 1e-6,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dH_p = 2.0 * np.sqrt(np.maximum(prod_C, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        prod_C < 1e-6,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = np.power(C_bar_p, 7)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-12))

    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    dL_term = dL_p / S_L
    dC_term = dC_p / S_C
    dH_term = dH_p / S_H

    return np.sqrt(
        np.maximum(
            0.0,
            dL_term * dL_term + dC_term * dC_term + dH_term * dH_term + R_T * dC_term * dH_term,
        )
    )


def _guided_filter_bgr(src_f: np.ndarray, guide_f: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast O(N) channel-wise Guided Image Filter using cv2.boxFilter (He et al. 2010)."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide_f, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src_f, cv2.CV_32F, k)
    mean_Ip = cv2.boxFilter(guide_f * src_f, cv2.CV_32F, k)
    mean_II = cv2.boxFilter(guide_f * guide_f, cv2.CV_32F, k)

    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    cov_Ip = mean_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * guide_f + mean_b, 0.0, 1.0)


def _condition_image(image_bgr: np.ndarray, rgf_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Stage 0: 3x3 median dust removal + crisp O(N) Rolling Guidance Filter."""
    denoised = cv2.medianBlur(image_bgr, 3)
    if rgf_sigma <= 0.25:
        return denoised, denoised

    # Skip heavy bilateral pre-blur when rgf_sigma <= 1.0 so tiny high-contrast details survive
    base = denoised if rgf_sigma <= 1.0 else cv2.bilateralFilter(denoised, d=5, sigmaColor=20, sigmaSpace=10)
    src_f = base.astype(np.float32) / 255.0
    guide_f = cv2.GaussianBlur(src_f, (0, 0), rgf_sigma)
    radius = max(1, int(round(rgf_sigma * 1.4)))
    for _ in range(3):
        guide_f = _guided_filter_bgr(src_f, guide_f, radius=radius, eps=0.0025)

    conditioned = np.clip(np.round(guide_f * 255.0), 0, 255).astype(np.uint8)
    return denoised, conditioned


def _resolve_silhouette_and_bg(
    image_bgr: np.ndarray,
    conditioned_bgr: np.ndarray,
    background: str,
    fg_mask: np.ndarray | None,
) -> tuple[np.ndarray, str | None]:
    """Stage 0 Silhouette Lock (M_sil): strictly clamps all downstream expansions."""
    h, w = image_bgr.shape[:2]
    if fg_mask is not None:
        sil = np.asarray(fg_mask, dtype=bool)
        if sil.shape != (h, w):
            raise ValueError(f"fg_mask shape {sil.shape} does not match image {(h, w)}")
        return sil, None

    lab = cv2.cvtColor(conditioned_bgr, cv2.COLOR_BGR2LAB)
    bg_mask, bg_lab = _detect_background_mask(lab)
    sil = ~bg_mask
    if background == "transparent":
        bg_hex = None
    elif background == "white":
        bg_hex = "#ffffff"
    elif background.startswith("#"):
        bg_hex = background
    else:  # auto
        if bg_lab is not None and np.any(bg_mask):
            orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            bg_hex = rgb_to_hex(np.median(orig_rgb[bg_mask], axis=0))
        else:
            bg_hex = None

    if float(np.mean(sil)) < 0.01:
        sil = np.ones((h, w), dtype=bool)
        bg_hex = None
    return sil, bg_hex


# ---------------------------------------------------------------------------
# Stage 1: Zero-Shift Watershed Basins + Vectorized RAG Merging
# ---------------------------------------------------------------------------

def _build_scale_hierarchy(
    conditioned_bgr: np.ndarray,
    orig_rgb: np.ndarray,
    sil_mask: np.ndarray,
    merge_delta_e: float,
    min_area: float,
) -> np.ndarray:
    """Build zero-shift watershed basins and greedily merge by CIEDE2000 & area gain."""
    h, w = conditioned_bgr.shape[:2]
    if not np.any(sil_mask):
        return np.zeros((h, w), dtype=np.int32)

    cond_rgb = cv2.cvtColor(conditioned_bgr, cv2.COLOR_BGR2RGB)
    oklab = _srgb_u8_to_oklab(cond_rgb) * 100.0

    grad_sq = np.zeros((h, w), dtype=np.float32)
    for ch in range(3):
        gx = cv2.Scharr(oklab[:, :, ch], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(oklab[:, :, ch], cv2.CV_32F, 0, 1)
        grad_sq += gx * gx + gy * gy
    grad = np.sqrt(grad_sq) * 0.25

    sil_grad = grad[sil_mask]
    low_thr = max(1.4, float(np.percentile(sil_grad, 52.0)))
    interior = sil_mask & (grad <= low_thr)

    # Capture local gradient minima in interiors plus isolated high-contrast salience cores (glints, pupils, studs)
    eroded_g = cv2.erode(grad, np.ones((3, 3), np.uint8))
    local_min = sil_mask & (grad <= eroded_g + 1e-4) & (grad <= float(np.percentile(sil_grad, 74.0)))
    oklab_blur = cv2.boxFilter(oklab.astype(np.float32), cv2.CV_32F, (5, 5))
    salience_diff = np.linalg.norm(oklab.astype(np.float32) - oklab_blur, axis=2)
    salience_seeds = sil_mask & (grad <= eroded_g + 1e-4) & (salience_diff > 10.0)
    seeds_mask = (interior | local_min | salience_seeds).astype(np.uint8)

    num_fg, fg_labels = cv2.connectedComponents(seeds_mask, connectivity=4)
    if num_fg <= 1:
        # Uniform region fallback: whole silhouette is a single basin
        out = np.zeros((h, w), dtype=np.int32)
        out[sil_mask] = 1
        return out

    markers = fg_labels.astype(np.int32)
    has_bg = not np.all(sil_mask)
    bg_marker = num_fg
    if has_bg:
        markers[~sil_mask] = bg_marker

    cv2.watershed(conditioned_bgr, markers)

    labels = np.where(sil_mask & (markers > 0) & (markers < bg_marker if has_bg else True), markers, 0)

    # Assign watershed ridges (-1) and unlabeled silhouette pixels to nearest-color neighbor basin
    oklab_f = oklab.astype(np.float32)
    for _ in range(16):
        unclaimed = sil_mask & (labels == 0)
        if not np.any(unclaimed):
            break
        best_lbl = np.zeros((h, w), dtype=np.int32)
        best_diff = np.full((h, w), 1e9, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, -dy), h - max(0, dy))
            xs = slice(max(0, -dx), w - max(0, dx))
            yd = slice(max(0, dy), h - max(0, -dy))
            xd = slice(max(0, dx), w - max(0, -dx))

            nl = np.zeros((h, w), dtype=np.int32)
            nl[yd, xd] = labels[ys, xs]
            nc = np.zeros((h, w, 3), dtype=np.float32)
            nc[yd, xd] = oklab_f[ys, xs]

            diff = np.linalg.norm(oklab_f - nc, axis=2)
            valid = unclaimed & (nl > 0) & (diff < best_diff)
            best_diff[valid] = diff[valid]
            best_lbl[valid] = nl[valid]
        changed = unclaimed & (best_lbl > 0)
        if not np.any(changed):
            break
        labels[changed] = best_lbl[changed]

    # Compress label IDs to 1..N
    uniq = np.unique(labels[sil_mask])
    uniq = uniq[uniq > 0]
    if len(uniq) == 0:
        out = np.zeros((h, w), dtype=np.int32)
        out[sil_mask] = 1
        return out

    max_id = int(uniq.max())
    remap = np.zeros(max_id + 1, dtype=np.int32)
    remap[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    labels = remap[labels]
    n_basins = len(uniq)
    if n_basins == 1:
        return labels

    # Vectorized per-basin stats (using conditioned CIELAB for stable basin clustering)
    lab_std = _rgb_u8_to_cielab_std(cond_rgb)
    flat_lbl = labels.ravel()
    valid_px = flat_lbl > 0
    v_lbl = flat_lbl[valid_px]
    v_lab = lab_std.reshape(-1, 3)[valid_px]

    areas = np.bincount(v_lbl, minlength=n_basins + 1).astype(np.float64)
    lab_sums = np.zeros((n_basins + 1, 3), dtype=np.float64)
    for ch in range(3):
        lab_sums[:, ch] = np.bincount(v_lbl, weights=v_lab[:, ch], minlength=n_basins + 1)

    # Extract unique 4-connected neighbor edges (u < v)
    pairs_v = np.stack([labels[:-1, :], labels[1:, :]], axis=-1).reshape(-1, 2)
    pairs_h = np.stack([labels[:, :-1], labels[:, 1:]], axis=-1).reshape(-1, 2)
    all_pairs = np.vstack([pairs_v, pairs_h])
    fg_pairs = all_pairs[(all_pairs[:, 0] > 0) & (all_pairs[:, 1] > 0) & (all_pairs[:, 0] != all_pairs[:, 1])]
    if len(fg_pairs) == 0:
        return labels

    sorted_pairs = np.sort(fg_pairs, axis=1)
    unique_edges = np.unique(sorted_pairs, axis=0)

    # Union-Find + priority queue merging
    parent = np.arange(n_basins + 1, dtype=np.int32)
    alive = np.ones(n_basins + 1, dtype=bool)
    alive[0] = False
    mean_lab = np.zeros((n_basins + 1, 3), dtype=np.float32)
    nz = areas > 0
    mean_lab[nz] = (lab_sums[nz] / areas[nz, None]).astype(np.float32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    adj: list[set[int]] = [set() for _ in range(n_basins + 1)]
    for u_i, v_i in unique_edges:
        u, v = int(u_i), int(v_i)
        adj[u].add(v)
        adj[v].add(u)

    # Initial edge costs in CIEDE2000
    u_arr = unique_edges[:, 0]
    v_arr = unique_edges[:, 1]
    edge_de = _ciede2000(mean_lab[u_arr], mean_lab[v_arr])

    heap: list[tuple[float, int, int]] = []
    for idx in range(len(unique_edges)):
        de = float(edge_de[idx])
        if de <= merge_delta_e:
            u, v = int(u_arr[idx]), int(v_arr[idx])
            a_min = min(areas[u], areas[v])
            # Prefer merging tiny fragments and lowest Delta-E pairs first
            score = de * math.sqrt(max(1.0, a_min))
            heapq.heappush(heap, (score, u, v))

    while heap:
        _, u0, v0 = heapq.heappop(heap)
        ru, rv = find(u0), find(v0)
        if ru == rv or not alive[ru] or not alive[rv]:
            continue
        de_now = float(_ciede2000(mean_lab[ru], mean_lab[rv]))
        if de_now > merge_delta_e:
            continue

        # Merge smaller into larger for stable adjacency sets
        if areas[ru] < areas[rv]:
            ru, rv = rv, ru
        total_a = areas[ru] + areas[rv]
        lab_sums[ru] += lab_sums[rv]
        areas[ru] = total_a
        mean_lab[ru] = (lab_sums[ru] / max(1.0, total_a)).astype(np.float32)
        parent[rv] = ru
        alive[rv] = False

        # Rewire rv neighbors to ru
        nbrs = list(adj[rv])
        adj[rv].clear()
        for w_raw in nbrs:
            rw = find(w_raw)
            if rw == ru or not alive[rw]:
                continue
            adj[ru].add(rw)
            adj[rw].discard(rv)
            adj[rw].add(ru)
            de_nbr = float(_ciede2000(mean_lab[ru], mean_lab[rw]))
            if de_nbr <= merge_delta_e:
                a_min = min(areas[ru], areas[rw])
                heapq.heappush(heap, (de_nbr * math.sqrt(max(1.0, a_min)), min(ru, rw), max(ru, rw)))

    # Absorb any remaining tiny basins (< min_area) into closest-color neighbor
    small_roots = [r for r in range(1, n_basins + 1) if alive[r] and areas[r] < min_area]
    small_roots.sort(key=lambda r: areas[r])
    for r in small_roots:
        rr = find(r)
        if not alive[rr] or areas[rr] >= min_area:
            continue
        best_nbr = -1
        best_de = 1e9
        for w_raw in list(adj[rr]):
            rw = find(w_raw)
            if rw == rr or not alive[rw]:
                continue
            de_nbr = float(_ciede2000(mean_lab[rr], mean_lab[rw]))
            if de_nbr < best_de:
                best_de = de_nbr
                best_nbr = rw
        if best_nbr != -1:
            lab_sums[best_nbr] += lab_sums[rr]
            areas[best_nbr] += areas[rr]
            mean_lab[best_nbr] = (lab_sums[best_nbr] / max(1.0, areas[best_nbr])).astype(np.float32)
            parent[rr] = best_nbr
            alive[rr] = False
            for w_raw in list(adj[rr]):
                rw = find(w_raw)
                if rw != best_nbr and alive[rw]:
                    adj[best_nbr].add(rw)
                    adj[rw].add(best_nbr)
                adj[rw].discard(rr)
            adj[rr].clear()

    # Path-compress and renumber final basins 1..K
    final_map = np.zeros(n_basins + 1, dtype=np.int32)
    next_id = 1
    root_to_id: dict[int, int] = {}
    for i in range(1, n_basins + 1):
        ri = find(i)
        if ri not in root_to_id:
            root_to_id[ri] = next_id
            next_id += 1
        final_map[i] = root_to_id[ri]

    return final_map[labels]


# ---------------------------------------------------------------------------
# Stage 2: DT-Core Color, Law-Kang Depth Graph & Amodal Occlusion Bridging
# ---------------------------------------------------------------------------

def _sample_dt_core_color(orig_rgb: np.ndarray, local_mask: np.ndarray) -> tuple[int, int, int]:
    """Sample median RGB from Euclidean distance-transform core (>= 75% max inscribed radius)."""
    if not np.any(local_mask):
        return (0, 0, 0)
    padded = cv2.copyMakeBorder((local_mask > 0).astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    d_max = float(dist.max())
    if d_max > 0.0:
        core = dist >= (0.75 * d_max)
        if not np.any(core):
            core = local_mask > 0
    else:
        core = local_mask > 0
    med = np.median(orig_rgb[core], axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


@dataclass
class _Component:
    cid: int
    area: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    local_mask: np.ndarray  # uint8 0/255 inside bbox
    rgb: tuple[int, int, int]
    lab_std: np.ndarray
    is_ink: bool = False


def _extract_components(
    label_map: np.ndarray,
    orig_rgb: np.ndarray,
    min_area: float,
    ink_on_top: bool,
) -> list[_Component]:
    """Split each label into 8-connected components and sample DT-core colors."""
    comps: list[_Component] = []
    uniq = np.unique(label_map)
    uniq = uniq[uniq > 0]
    cid_counter = 0

    for lbl in uniq:
        mask = (label_map == lbl).astype(np.uint8)
        if np.count_nonzero(mask) < min_area:
            continue
        num, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, num):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x, y, bw, bh, _ = (int(v) for v in stats[k])
            local = (cc[y : y + bh, x : x + bw] == k).astype(np.uint8) * 255
            rgb = _sample_dt_core_color(orig_rgb[y : y + bh, x : x + bw], local)
            lab = _rgb_u8_to_cielab_std(np.array([rgb], dtype=np.uint8))[0]
            comps.append(
                _Component(
                    cid=cid_counter,
                    area=area,
                    bbox=(x, y, bw, bh),
                    local_mask=local,
                    rgb=rgb,
                    lab_std=lab,
                )
            )
            cid_counter += 1

    if comps and ink_on_top:
        med_l = float(np.median([c.lab_std[0] for c in comps]))
        for c in comps:
            if c.lab_std[0] < 32.0 and (med_l - c.lab_std[0]) > 22.0:
                c.is_ink = True
    return comps


def _order_depth_law_kang(comps: list[_Component]) -> list[int]:
    """Order components back-to-front using Law-Kang convex-hull pairwise depth graph.

    Returns indices into `comps` ordered from bottom (drawn first) to top (drawn last).
    """
    n = len(comps)
    if n <= 1:
        return list(range(n))

    # Precompute component convex hull masks inside their own bounding boxes
    hull_masks: list[np.ndarray] = []
    hull_areas: list[int] = []
    for c in comps:
        _, _, bw, bh = c.bbox
        ys, xs = np.nonzero(c.local_mask)
        pts = np.column_stack((xs, ys)).astype(np.int32)
        hmask = np.zeros((bh, bw), dtype=np.uint8)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(hmask, hull, 1)
        else:
            hmask[ys, xs] = 1
        hull_masks.append(hmask)
        hull_areas.append(max(1, int(np.count_nonzero(hmask))))

    # Directed edges u -> v means u is ABOVE v (so v must be drawn BEFORE u)
    # Build edges in painter draw-order: drawn_before[v] contains u? No: draw_before -> draw_after!
    # So edge (below -> above) allows topological sort directly in draw order.
    adj: dict[int, dict[int, float]] = {i: {} for i in range(n)}

    for i in range(n):
        xi, yi, wi, hi = comps[i].bbox
        xi1, yi1 = xi + wi, yi + hi
        for j in range(i + 1, n):
            xj, yj, wj, hj = comps[j].bbox
            xj1, yj1 = xj + wj, yj + hj
            ox0, oy0 = max(xi, xj), max(yi, yj)
            ox1, oy1 = min(xi1, xj1), min(yi1, yj1)
            if ox1 <= ox0 or oy1 <= oy0:
                continue

            si_sub = comps[i].local_mask[oy0 - yi : oy1 - yi, ox0 - xi : ox1 - xi] > 0
            sj_sub = comps[j].local_mask[oy0 - yj : oy1 - yj, ox0 - xj : ox1 - xj] > 0
            hi_sub = hull_masks[i][oy0 - yi : oy1 - yi, ox0 - xi : ox1 - xi] > 0
            hj_sub = hull_masks[j][oy0 - yj : oy1 - yj, ox0 - xj : ox1 - xj] > 0

            a_ij = float(np.count_nonzero(si_sub & hj_sub)) / max(1, comps[i].area)
            a_ji = float(np.count_nonzero(sj_sub & hi_sub)) / max(1, comps[j].area)
            d_ij = a_ij - a_ji
            if abs(d_ij) <= 0.02:
                continue

            # Law-Kang symmetric difference V(i, j) = |Conv(i) xor Conv(j)|
            inter_h = int(np.count_nonzero(hi_sub & hj_sub))
            sym_diff = float(hull_areas[i] + hull_areas[j] - 2 * inter_h)
            if d_ij > 0.0:
                # i intrudes into Conv(j) -> i is ABOVE j -> draw j before i
                adj[j][i] = sym_diff
            else:
                # j intrudes into Conv(i) -> j is ABOVE i -> draw i before j
                adj[i][j] = sym_diff

    # Cycle-free topological ordering: break any cycle by dropping the edge with largest V(i, j)
    def kahn_sort() -> tuple[list[int], set[int]]:
        indeg = [0] * n
        for u in range(n):
            for v in adj[u]:
                indeg[v] += 1
        # Deterministic tie-breaker: non-ink before ink, larger area before smaller
        pq: list[tuple[int, int, int]] = []
        for i in range(n):
            if indeg[i] == 0:
                heapq.heappush(pq, (1 if comps[i].is_ink else 0, -comps[i].area, i))
        order: list[int] = []
        while pq:
            _, _, u = heapq.heappop(pq)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(pq, (1 if comps[v].is_ink else 0, -comps[v].area, v))
        remaining = {i for i in range(n) if indeg[i] > 0}
        return order, remaining

    order, remaining = kahn_sort()
    while remaining:
        # Remove the edge inside `remaining` with the largest symmetric difference V(u, v)
        best_edge: tuple[int, int] | None = None
        best_v = -1.0
        for u in remaining:
            for v, sym_v in adj[u].items():
                if v in remaining and sym_v > best_v:
                    best_v = sym_v
                    best_edge = (u, v)
        if best_edge is None:
            # Fallback: emit remaining by area descending
            rest = sorted(remaining, key=lambda idx: (1 if comps[idx].is_ink else 0, -comps[idx].area))
            order.extend(rest)
            break
        del adj[best_edge[0]][best_edge[1]]
        order, remaining = kahn_sort()

    # Keep dark ink strokes cleanly above colored fills when ink_on_top=True
    if any(c.is_ink for c in comps):
        fills = [idx for idx in order if not comps[idx].is_ink]
        inks = [idx for idx in order if comps[idx].is_ink]
        order = fills + inks
    return order


def _bridge_amodal_occlusions(
    comps: list[_Component],
    draw_order: list[int],
    sil_mask: np.ndarray,
    merge_delta_e: float,
    bridge_radius: int,
) -> tuple[list[_Component], list[int]]:
    """Bridge split same-color base fragments strictly inside upper occluder domain O_i & M_sil."""
    if bridge_radius <= 0 or len(comps) <= 1:
        return comps, draw_order

    h, w = sil_mask.shape
    total_sil_area = max(1, int(np.count_nonzero(sil_mask)))
    thin_occ_max_area = max(400, int(total_sil_area * 0.008))
    rank_of = {cid: pos for pos, cid in enumerate(draw_order)}
    n = len(comps)

    # Group components with perceptual color match that could bridge across upper occluders
    used = [False] * n
    merged_comps: list[_Component] = []
    max_gap = bridge_radius * 2 + 2

    # Build quick spatial index: iterate in draw_order so base shapes aggregate naturally
    for base_pos, idx in enumerate(draw_order):
        if used[idx]:
            continue
        base = comps[idx]
        group = [idx]
        used[idx] = True

        # Find nearby ungrouped components with close color (excluding ink unless same ink)
        changed = True
        gx0, gy0, gw, gh = base.bbox
        gx1, gy1 = gx0 + gw, gy0 + gh
        while changed:
            changed = False
            for j in draw_order[base_pos + 1 :]:
                if used[j]:
                    continue
                cand = comps[j]
                if cand.is_ink != base.is_ink:
                    continue
                cx, cy, cw, ch = cand.bbox
                if cx > gx1 + max_gap or cx + cw < gx0 - max_gap or cy > gy1 + max_gap or cy + ch < gy0 - max_gap:
                    continue
                if float(_ciede2000(base.lab_std, cand.lab_std)) <= merge_delta_e * 1.2:
                    group.append(j)
                    used[j] = True
                    gx0 = min(gx0, cx)
                    gy0 = min(gy0, cy)
                    gx1 = max(gx1, cx + cw)
                    gy1 = max(gy1, cy + ch)
                    changed = True

        if len(group) == 1:
            # Even a single component may have interior holes caused by thin/small upper occluders (e.g. dots/straps)
            bx, by, bw, bh = base.bbox
            upper_mask = np.zeros((bh, bw), dtype=np.uint8)
            for up_idx in draw_order[base_pos + 1 :]:
                uc = comps[up_idx]
                if not uc.is_ink and uc.area > thin_occ_max_area:
                    continue
                ux, uy, uw, uh = uc.bbox
                ox0, oy0 = max(bx, ux), max(by, uy)
                ox1, oy1 = min(bx + bw, ux + uw), min(by + bh, uy + uh)
                if ox1 > ox0 and oy1 > oy0:
                    upper_mask[oy0 - by : oy1 - by, ox0 - bx : ox1 - bx] |= (
                        uc.local_mask[oy0 - uy : oy1 - uy, ox0 - ux : ox1 - ux] > 0
                    ).astype(np.uint8)
            if np.any(upper_mask):
                sil_sub = sil_mask[by : by + bh, bx : bx + bw]
                allowed = ((base.local_mask > 0) | ((upper_mask > 0) & sil_sub)).astype(np.uint8) * 255
                ksize = 2 * bridge_radius + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
                closed = cv2.morphologyEx(base.local_mask, cv2.MORPH_CLOSE, kernel)
                bridged = np.where((base.local_mask > 0) | ((closed > 0) & (allowed > 0)), 255, 0).astype(np.uint8)
                base.local_mask = bridged
                base.area = int(np.count_nonzero(bridged))
            merged_comps.append(base)
            continue

        # Multi-fragment bridging: combine group masks and bridge strictly inside O_i & M_sil
        pad = bridge_radius + 2
        px0 = max(0, gx0 - pad)
        py0 = max(0, gy0 - pad)
        px1 = min(w, gx1 + pad)
        py1 = min(h, gy1 + pad)
        pw, ph = px1 - px0, py1 - py0

        group_mask = np.zeros((ph, pw), dtype=np.uint8)
        group_set = set(group)
        min_rank = min(rank_of[g] for g in group)
        for g in group:
            gc = comps[g]
            x, y, bw, bh = gc.bbox
            group_mask[y - py0 : y - py0 + bh, x - px0 : x - px0 + bw] |= gc.local_mask

        # Permitted occlusion domain O_i: union of thin/small occluders ranked ABOVE the group base, clamped to M_sil
        upper_mask = np.zeros((ph, pw), dtype=np.uint8)
        for up_idx in draw_order[min_rank + 1 :]:
            if up_idx in group_set:
                continue
            uc = comps[up_idx]
            if not uc.is_ink and uc.area > thin_occ_max_area:
                continue
            ux, uy, uw, uh = uc.bbox
            ox0, oy0 = max(px0, ux), max(py0, uy)
            ox1, oy1 = min(px1, ux + uw), min(py1, uy + uh)
            if ox1 > ox0 and oy1 > oy0:
                upper_mask[oy0 - py0 : oy1 - py0, ox0 - px0 : ox1 - px0] |= (
                    uc.local_mask[oy0 - uy : oy1 - uy, ox0 - ux : ox1 - ux] > 0
                ).astype(np.uint8)

        sil_sub = sil_mask[py0:py1, px0:px1]
        allowed = (group_mask > 0) | ((upper_mask > 0) & sil_sub)

        ksize = 2 * bridge_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        closed = cv2.morphologyEx(group_mask, cv2.MORPH_CLOSE, kernel)
        bridged = np.where((group_mask > 0) | ((closed > 0) & allowed), 255, 0).astype(np.uint8)

        # Split back into connected components in case some fragments were beyond bridge_radius
        num_b, cc_b, stats_b, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
        for k in range(1, num_b):
            area_k = int(stats_b[k, cv2.CC_STAT_AREA])
            if area_k <= 0:
                continue
            bx, by, bw, bh, _ = (int(v) for v in stats_b[k])
            sub = (cc_b[by : by + bh, bx : bx + bw] == k).astype(np.uint8) * 255
            # Pick representative RGB from largest original fragment overlapping this bridged component
            best_rgb = base.rgb
            best_lab = base.lab_std
            best_ov = -1
            for g in group:
                gc = comps[g]
                gx, gy, gbw, gbh = gc.bbox
                ox0, oy0 = max(px0 + bx, gx), max(py0 + by, gy)
                ox1, oy1 = min(px0 + bx + bw, gx + gbw), min(py0 + by + bh, gy + gbh)
                if ox1 > ox0 and oy1 > oy0:
                    ov = int(
                        np.count_nonzero(
                            (sub[oy0 - (py0 + by) : oy1 - (py0 + by), ox0 - (px0 + bx) : ox1 - (px0 + bx)] > 0)
                            & (gc.local_mask[oy0 - gy : oy1 - gy, ox0 - gx : ox1 - gx] > 0)
                        )
                    )
                    if ov > best_ov:
                        best_ov = ov
                        best_rgb = gc.rgb
                        best_lab = gc.lab_std
            merged_comps.append(
                _Component(
                    cid=len(merged_comps),
                    area=area_k,
                    bbox=(px0 + bx, py0 + by, bw, bh),
                    local_mask=sub,
                    rgb=best_rgb,
                    lab_std=best_lab,
                    is_ink=base.is_ink,
                )
            )

    for idx, c in enumerate(merged_comps):
        c.cid = idx
    new_order = _order_depth_law_kang(merged_comps)
    return merged_comps, new_order


# ---------------------------------------------------------------------------
# Stage 3: Inter-Pixel Crack-Edge Contour Tracing (Zero Pixel-Center Shrinkage)
# ---------------------------------------------------------------------------

def _extract_crack_edge_contours(mask_u8: np.ndarray) -> list[np.ndarray]:
    """Trace closed inter-pixel boundary loops on the (W+1)x(H+1) grid.

    Returns Nx2 float64 point loops keeping exact pixel area (no 0.5px inward shrinkage).
    Foreground is kept on the LEFT of each directed edge (negative shoelace area for outer
    contours, positive shoelace area for interior holes).
    """
    fg = mask_u8 > 0
    if not np.any(fg):
        return []

    h, w = fg.shape
    # Pad by 1px background border so boundary edges never clip out of range
    p = np.zeros((h + 2, w + 2), dtype=bool)
    p[1:-1, 1:-1] = fg

    # Directed unit crack-edges on padded grid (coordinates offset by -1 at the end).
    # Directions: 0=Right(+x), 1=Down(+y), 2=Left(-x), 3=Up(-y)
    # Edges keeping foreground on the LEFT:
    # - dir 0 (Right): (x, y) -> (x+1, y) when p[y-1, x] is True and p[y, x] is False (bottom edge of p[y-1,x])
    # - dir 1 (Down):  (x, y) -> (x, y+1) when p[y, x] is True and p[y, x-1] is False (left edge of p[y,x])
    # - dir 2 (Left):  (x, y) -> (x-1, y) when p[y, x-1] is True and p[y-1, x-1] is False (top edge of p[y,x-1])
    # - dir 3 (Up):    (x, y) -> (x, y-1) when p[y-1, x-1] is True and p[y-1, x] is False (right edge of p[y-1,x-1])
    out_edges: dict[tuple[int, int], list[int]] = {}

    # Top edges (dir 2: Left, (px+1, py) -> (px, py)) where py=y+1, px=x+1
    ys, xs = np.nonzero(p[1:, 1:] & ~p[:-1, 1:])
    for y, x in zip(ys.tolist(), xs.tolist()):
        out_edges.setdefault((x + 2, y + 1), []).append(2)

    # Bottom edges (dir 0: Right, (px, py+1) -> (px+1, py+1)) where py=y, px=x+1
    ys, xs = np.nonzero(p[:-1, 1:] & ~p[1:, 1:])
    for y, x in zip(ys.tolist(), xs.tolist()):
        out_edges.setdefault((x + 1, y + 1), []).append(0)

    # Left edges (dir 1: Down, (px, py) -> (px, py+1)) where py=y+1, px=x+1
    ys, xs = np.nonzero(p[1:, 1:] & ~p[1:, :-1])
    for y, x in zip(ys.tolist(), xs.tolist()):
        out_edges.setdefault((x + 1, y + 1), []).append(1)

    # Right edges (dir 3: Up, (px+1, py+1) -> (px+1, py)) where py=y+1, px=x
    ys, xs = np.nonzero(p[1:, :-1] & ~p[1:, 1:])
    for y, x in zip(ys.tolist(), xs.tolist()):
        out_edges.setdefault((x + 1, y + 2), []).append(3)

    if not out_edges:
        return []

    dx_dy = ((1, 0), (0, 1), (-1, 0), (0, -1))
    loops: list[np.ndarray] = []

    while out_edges:
        start_v = next(iter(out_edges))
        dirs = out_edges[start_v]
        cur_dir = dirs.pop()
        if not dirs:
            del out_edges[start_v]

        vx, vy = start_v
        pts: list[tuple[int, int]] = [(vx - 1, vy - 1)]
        dx, dy = dx_dy[cur_dir]
        vx += dx
        vy += dy

        while (vx, vy) != start_v:
            pts.append((vx - 1, vy - 1))
            avail = out_edges.get((vx, vy))
            if not avail:
                break
            if len(avail) == 1:
                next_dir = avail.pop()
                del out_edges[(vx, vy)]
            else:
                # Saddle point: prefer turning right (8-connected foreground preservation), then straight, then left
                preferred = ((cur_dir + 1) % 4, cur_dir, (cur_dir + 3) % 4, (cur_dir + 2) % 4)
                next_dir = avail[0]
                for cand in preferred:
                    if cand in avail:
                        next_dir = cand
                        break
                avail.remove(next_dir)
                if not avail:
                    del out_edges[(vx, vy)]
            cur_dir = next_dir
            dx, dy = dx_dy[cur_dir]
            vx += dx
            vy += dy

        if len(pts) >= 4:
            loops.append(np.array(pts, dtype=np.float64))

    return loops


def _mask_to_crack_svg_path(
    mask_u8: np.ndarray,
    tolerance: float,
    corner_angle_deg: float,
) -> str:
    """Extract compound SVG path: exact crack-edge for small features, fast 2x C++ contours for large shapes."""
    mh, mw = mask_u8.shape[:2]
    fg_area = int(np.count_nonzero(mask_u8))
    if fg_area == 0:
        return ""

    # For larger shapes, C++ 2x upscaled findContours + (raw+0.5)/2 mapping is ~50x faster than Python crack-edge
    if fg_area >= 48 and mh >= 12 and mw >= 12:
        paths = mask_to_svg_paths(
            mask_u8,
            tolerance=tolerance,
            corner_angle_deg=corner_angle_deg,
            min_area=6.0,
            upscale=2,
            smooth_sigma=0.55,
        )
        if paths:
            return " ".join(paths)

    loops = _extract_crack_edge_contours(mask_u8)
    if not loops:
        return ""

    scored: list[tuple[float, np.ndarray]] = []
    for pts in loops:
        x = pts[:, 0]
        y = pts[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        scored.append((abs(signed_area), pts))
    scored.sort(key=lambda item: item[0], reverse=True)

    subpaths: list[str] = []
    for area, pts in scored:
        if area < 0.5:
            continue
        perim = float(len(pts))
        local_tol = min(tolerance, 0.45) if perim < 18.0 else tolerance
        local_angle = min(corner_angle_deg, 32.0) if perim < 18.0 else corner_angle_deg
        d = fit_closed_contour_to_commands(
            pts,
            tolerance=local_tol,
            corner_angle_deg=local_angle,
            closed=True,
        )
        if d:
            subpaths.append(d)
    return " ".join(subpaths)


def _offset_svg_path(d: str, dx: int, dy: int) -> str:
    """Shift all numeric coordinate pairs in an M/L/C/Z SVG path string by (dx, dy)."""
    tokens = d.replace(",", " ").split()
    out: list[str] = []
    coord_idx = 0
    for tok in tokens:
        if tok in ("M", "L", "C", "Z"):
            out.append(tok)
            coord_idx = 0
        else:
            val = float(tok) + (dx if coord_idx % 2 == 0 else dy)
            s = f"{val:.2f}".rstrip("0").rstrip(".")
            out.append("0" if s in ("-0", "") else s)
            coord_idx += 1
    return " ".join(out)


# ---------------------------------------------------------------------------
# Stage 4: 4x Supersampled sRGB Rasterizer + Linear-Blend AA Halo Rejection
# ---------------------------------------------------------------------------

def _flatten_svg_path_subpaths(d: str, scale: float, curve_steps: int = 8) -> list[np.ndarray]:
    """Flatten M/L/C/Z SVG path into scaled integer polygon arrays for cv2.fillPoly."""
    tokens = _CMD_TOKEN_RE.findall(d)
    subpaths: list[np.ndarray] = []
    cur_pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    i = 0
    cmd = "M"
    ts = np.linspace(0.0, 1.0, curve_steps + 1, dtype=np.float64)[1:]
    om = 1.0 - ts

    while i < len(tokens):
        tok = tokens[i]
        if tok in ("M", "L", "C", "Z"):
            cmd = tok
            i += 1
            if cmd == "Z":
                if len(cur_pts) >= 3:
                    arr = np.round(np.array(cur_pts, dtype=np.float64) * scale).astype(np.int32)
                    subpaths.append(arr)
                cur_pts = []
            continue

        if cmd == "M":
            if len(cur_pts) >= 3:
                arr = np.round(np.array(cur_pts, dtype=np.float64) * scale).astype(np.int32)
                subpaths.append(arr)
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            cur_pts = [(cx, cy)]
            i += 2
            cmd = "L"
        elif cmd == "L":
            nx, ny = float(tokens[i]), float(tokens[i + 1])
            cur_pts.append((nx, ny))
            cx, cy = nx, ny
            i += 2
        elif cmd == "C":
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            px = (om ** 3) * cx + 3.0 * (om ** 2) * ts * x1 + 3.0 * om * (ts ** 2) * x2 + (ts ** 3) * x3
            py = (om ** 3) * cy + 3.0 * (om ** 2) * ts * y1 + 3.0 * om * (ts ** 2) * y2 + (ts ** 3) * y3
            for xk, yk in zip(px.tolist(), py.tolist()):
                cur_pts.append((xk, yk))
            cx, cy = x3, y3
            i += 6
        else:
            i += 1

    if len(cur_pts) >= 3:
        arr = np.round(np.array(cur_pts, dtype=np.float64) * scale).astype(np.int32)
        subpaths.append(arr)
    return subpaths


def _rasterize_paths_srgb(
    w: int,
    h: int,
    emitted: list[tuple[str, tuple[int, int, int]]],
    bg_rgb: tuple[int, int, int],
    ss: int = 3,
) -> np.ndarray:
    """Rasterize emitted SVG paths in sRGB using supersampled cv2.fillPoly + box downsample."""
    canvas = np.empty((h * ss, w * ss, 3), dtype=np.uint8)
    canvas[:] = bg_rgb
    for d, rgb in emitted:
        polys = _flatten_svg_path_subpaths(d, scale=float(ss))
        if polys:
            cv2.fillPoly(canvas, polys, rgb, lineType=cv2.LINE_8)
    if ss > 1:
        return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


def _fill_covered_holes(mask_u8: np.ndarray, later_sub: np.ndarray, sil_sub: np.ndarray) -> np.ndarray:
    """Fill interior holes of a lower layer when >= 70% of the hole is covered by upper layers."""
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return mask_u8
    hier = hierarchy[0]
    out = mask_u8.copy()
    for idx, c in enumerate(contours):
        if int(hier[idx][3]) == -1:
            continue
        hole = np.zeros_like(mask_u8)
        cv2.drawContours(hole, [c], -1, 255, -1)
        hole_px = (hole > 0) & sil_sub
        if np.any(hole_px) and float(np.mean(later_sub[hole_px] > 0)) >= 0.70:
            out[hole_px] = 255
    return out


def _reject_aa_halos(
    orig_rgb: np.ndarray,
    rendered_rgb: np.ndarray,
    residual_mask: np.ndarray,
    aa_tol_rgb: float = 22.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Chakraborty-Batra linear blend consistency test on a 3px boundary band.

    Returns (cleaned_residual_mask, edge_band) so downstream filtering can also drop
    thin boundary-hugging edge-drift slivers.
    """
    if not np.any(residual_mask):
        return residual_mask, np.zeros_like(residual_mask)

    r_f = rendered_rgb.astype(np.float32)
    o_f = orig_rgb.astype(np.float32)

    # Detect rendered boundary transitions and expand to a 3px band to catch curve-fit drift
    max_nbr = cv2.dilate(rendered_rgb, np.ones((3, 3), np.uint8)).astype(np.float32)
    min_nbr = cv2.erode(rendered_rgb, np.ones((3, 3), np.uint8)).astype(np.float32)
    edge_core = np.max(max_nbr - min_nbr, axis=2) > 8.0
    edge_band = cv2.dilate(edge_core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    check = residual_mask & edge_band
    if not np.any(check):
        return residual_mask, edge_band

    h, w = orig_rgb.shape[:2]
    best_dist_sq = np.full((h, w), 1e9, dtype=np.float32)

    # Check opposite and adjacent 1-2px neighbor pairs as local layer color bases (f1, f2)
    neighbor_pairs = (
        ((-1, 0), (1, 0)),
        ((0, -1), (0, 1)),
        ((-2, 0), (2, 0)),
        ((0, -2), (0, 2)),
        ((-1, -1), (1, 1)),
        ((-1, 1), (1, -1)),
        ((0, 0), (1, 0)),
        ((0, 0), (0, 1)),
        ((0, 0), (-1, 0)),
        ((0, 0), (0, -1)),
    )

    def shift_img(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
        out = arr.copy()
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[yd, xd] = arr[ys, xs]
        return out

    for (dy1, dx1), (dy2, dx2) in neighbor_pairs:
        f1 = r_f if (dy1 == 0 and dx1 == 0) else shift_img(r_f, dy1, dx1)
        f2 = shift_img(r_f, dy2, dx2)
        seg = f2 - f1
        seg_len_sq = np.sum(seg * seg, axis=2)
        diff = o_f - f1
        t = np.where(seg_len_sq > 1.0, np.sum(diff * seg, axis=2) / np.maximum(seg_len_sq, 1.0), 0.0)
        t = np.clip(t, 0.0, 1.0)
        proj = f1 + t[:, :, None] * seg
        d_sq = np.sum((o_f - proj) ** 2, axis=2)
        best_dist_sq = np.minimum(best_dist_sq, d_sq)

    is_aa_halo = check & (best_dist_sq <= (aa_tol_rgb * aa_tol_rgb))
    return residual_mask & (~is_aa_halo), edge_band


# ---------------------------------------------------------------------------
# Public Entrypoints: Preview & Vectorize
# ---------------------------------------------------------------------------

def _snap_component_palette(comps: list[_Component], snap_delta_e: float) -> None:
    """Snap perceptually close component RGBs onto shared palette colors (reduces color bloat)."""
    if snap_delta_e <= 0.0 or len(comps) <= 1:
        return
    # Process largest/ink components first so dominant colors anchor the palette
    order = sorted(range(len(comps)), key=lambda i: comps[i].area, reverse=True)
    palette_rgb: list[tuple[int, int, int]] = []
    palette_lab: list[np.ndarray] = []

    for idx in order:
        c = comps[idx]
        if not palette_lab:
            palette_rgb.append(c.rgb)
            palette_lab.append(c.lab_std)
            continue
        p_arr = np.array(palette_lab, dtype=np.float32)
        c_arr = np.broadcast_to(c.lab_std, p_arr.shape)
        des = _ciede2000(p_arr, c_arr)
        best_i = int(np.argmin(des))
        if float(des[best_i]) <= snap_delta_e:
            c.rgb = palette_rgb[best_i]
            c.lab_std = palette_lab[best_i]
        else:
            palette_rgb.append(c.rgb)
            palette_lab.append(c.lab_std)


def _run_stages_0_to_2(
    image_bgr: np.ndarray,
    opts: TesseliskOptions,
    fg_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None, list[_Component], list[int]]:
    denoised_bgr, conditioned_bgr = _condition_image(image_bgr, opts.rgf_sigma)
    orig_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
    sil_mask, bg_hex = _resolve_silhouette_and_bg(image_bgr, conditioned_bgr, opts.background, fg_mask)
    total_sil_area = max(1, int(np.count_nonzero(sil_mask)))
    eff_min_area = min(opts.min_area, max(6.0, total_sil_area * 0.00012))

    label_map = _build_scale_hierarchy(
        conditioned_bgr,
        orig_rgb,
        sil_mask,
        merge_delta_e=opts.merge_delta_e,
        min_area=eff_min_area,
    )
    comps = _extract_components(label_map, orig_rgb, min_area=eff_min_area, ink_on_top=opts.ink_on_top)
    draw_order = _order_depth_law_kang(comps)
    if not opts.cutout and opts.bridge_radius > 0:
        comps, draw_order = _bridge_amodal_occlusions(
            comps,
            draw_order,
            sil_mask=sil_mask,
            merge_delta_e=opts.merge_delta_e,
            bridge_radius=opts.bridge_radius,
        )
    _snap_component_palette(comps, snap_delta_e=opts.merge_delta_e * 0.75)
    return orig_rgb, conditioned_bgr, sil_mask, bg_hex, comps, draw_order


def preview_tesselisk(
    image_bgr: np.ndarray,
    options: TesseliskOptions | None = None,
) -> np.ndarray:
    """Fast raster preview of Tesselisk Stages 0-2 without Bezier curve fitting."""
    opts = options or TesseliskOptions()
    h, w = image_bgr.shape[:2]
    _, _, _, bg_hex, comps, draw_order = _run_stages_0_to_2(image_bgr, opts)

    if bg_hex and bg_hex.startswith("#") and len(bg_hex) == 7:
        hv = bg_hex.lstrip("#")
        bg_rgb = (int(hv[0:2], 16), int(hv[2:4], 16), int(hv[4:6], 16))
    else:
        bg_rgb = (255, 255, 255)

    out_rgb = np.empty((h, w, 3), dtype=np.uint8)
    out_rgb[:] = bg_rgb
    for idx in draw_order:
        c = comps[idx]
        x, y, bw, bh = c.bbox
        sub = out_rgb[y : y + bh, x : x + bw]
        sub[c.local_mask > 0] = c.rgb
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def vectorize_tesselisk(
    image_bgr: np.ndarray,
    options: TesseliskOptions | None = None,
    fg_mask: np.ndarray | None = None,
) -> tuple[str, dict]:
    """Convert an image into a layered painter's-order SVG via the 5-stage Tesselisk pipeline."""
    opts = options or TesseliskOptions()
    h, w = image_bgr.shape[:2]

    if fg_mask is not None and not np.any(np.asarray(fg_mask, dtype=bool)):
        empty_svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'shape-rendering="geometricPrecision">\n</svg>'
        )
        return empty_svg, {
            "engine": "tesselisk",
            "width": w,
            "height": h,
            "colors": 0,
            "paths": 0,
            "residual_paths": 0,
            "background": "transparent",
        }

    orig_rgb, _, sil_mask, bg_hex, comps, draw_order = _run_stages_0_to_2(image_bgr, opts, fg_mask=fg_mask)
    total_sil_area = max(1, int(np.count_nonzero(sil_mask)))
    base_area_thresh = max(opts.min_area * 4.0, total_sil_area * 0.015)

    # Track pixels belonging to components drawn AFTER the current one (permitted overlap domain)
    later_mask = np.zeros((h, w), dtype=np.uint8)
    for idx in draw_order:
        c = comps[idx]
        x, y, bw, bh = c.bbox
        later_mask[y : y + bh, x : x + bw][c.local_mask > 0] = 255

    # Bounded 1-2px seam tuck prevents conflation seams without bleeding across thin outlines
    base_tuck_px = 2
    detail_tuck_px = 1
    base_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * base_tuck_px + 1, 2 * base_tuck_px + 1))
    detail_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * detail_tuck_px + 1, 2 * detail_tuck_px + 1))

    layer_groups: dict[str, list[str]] = {
        "layer-1-base": [],
        "layer-2-detail": [],
        "layer-3-residual": [],
    }
    emitted_for_qa: list[tuple[str, tuple[int, int, int]]] = []
    colors_used: set[str] = set()
    path_count = 0

    for idx in draw_order:
        c = comps[idx]
        x, y, bw, bh = c.bbox
        later_mask[y : y + bh, x : x + bw][c.local_mask > 0] = 0

        is_base = (not c.is_ink) and c.area >= base_area_thresh
        tuck_px = base_tuck_px if is_base else detail_tuck_px
        tuck_kernel = base_kernel if is_base else detail_kernel

        pad = tuck_px + 2
        px0 = max(0, x - pad)
        py0 = max(0, y - pad)
        px1 = min(w, x + bw + pad)
        py1 = min(h, y + bh + pad)
        pw, ph = px1 - px0, py1 - py0

        padded_local = np.zeros((ph, pw), dtype=np.uint8)
        padded_local[y - py0 : y - py0 + bh, x - px0 : x - px0 + bw] = c.local_mask

        if opts.cutout:
            # Disjoint fabrication export: subtract any upper shapes
            later_sub = later_mask[py0:py1, px0:px1]
            traced_mask = np.where((padded_local > 0) & (later_sub == 0), 255, 0).astype(np.uint8)
        else:
            # Silhouette-clamped interior seam tuck + fill holes covered by upper layers
            later_sub = later_mask[py0:py1, px0:px1]
            sil_sub = sil_mask[py0:py1, px0:px1]
            filled_local = _fill_covered_holes(padded_local, later_sub, sil_sub) if not c.is_ink else padded_local
            dilated = cv2.dilate(filled_local, tuck_kernel)
            traced_mask = np.where(
                (filled_local > 0) | ((dilated > 0) & (later_sub > 0) & sil_sub),
                255,
                0,
            ).astype(np.uint8)

        d = _mask_to_crack_svg_path(traced_mask, tolerance=opts.tolerance, corner_angle_deg=opts.corner_angle_deg)
        if not d:
            continue
        d_shifted = _offset_svg_path(d, px0, py0) if (px0 or py0) else d
        hex_col = rgb_to_hex(c.rgb)
        colors_used.add(hex_col)
        tier_id = "layer-1-base" if is_base else "layer-2-detail"
        layer_groups[tier_id].append(f'    <path d="{d_shifted}" fill="{hex_col}" fill-rule="evenodd"/>')
        emitted_for_qa.append((d_shifted, c.rgb))
        path_count += 1

    # Stage 4: Closed-loop perceptual residual extraction with linear-blend AA halo rejection
    residual_paths = 0
    if not opts.cutout and opts.residual_passes > 0 and emitted_for_qa:
        if bg_hex and bg_hex.startswith("#") and len(bg_hex) == 7:
            hv = bg_hex.lstrip("#")
            qa_bg = (int(hv[0:2], 16), int(hv[2:4], 16), int(hv[4:6], 16))
        else:
            qa_bg = (255, 255, 255)

        orig_lab = _rgb_u8_to_cielab_std(orig_rgb)
        orig_gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Scale residual area floor mildly with canvas area so 1024px JPEGs don't emit micro-speckles
        res_min_area = max(4.0, min(opts.min_area * 0.6, total_sil_area * 0.00004))
        palette_list = [(c.rgb, c.lab_std) for c in comps]

        for pass_idx in range(opts.residual_passes):
            rendered_rgb = _rasterize_paths_srgb(w, h, emitted_for_qa, qa_bg, ss=2)
            ren_lab = _rgb_u8_to_cielab_std(rendered_rgb)
            ren_gray = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            # Fast CIELAB gate before exact CIEDE2000 on candidate pixels
            coarse_de = np.linalg.norm(orig_lab - ren_lab, axis=2)
            thresh = max(1.8, opts.residual_delta_e - pass_idx * 0.6)
            cand = sil_mask & (coarse_de > thresh * 0.55)
            if not np.any(cand):
                break

            de00 = np.zeros((h, w), dtype=np.float32)
            de00[cand] = _ciede2000(orig_lab[cand], ren_lab[cand])
            res_mask = cand & (de00 > thresh)
            res_mask, edge_band = _reject_aa_halos(orig_rgb, rendered_rgb, res_mask)
            if float(np.count_nonzero(res_mask)) / total_sil_area < 0.0008:
                break

            num_r, cc_r, stats_r, _ = cv2.connectedComponentsWithStats(res_mask.astype(np.uint8), connectivity=8)
            candidates: list[tuple[float, int]] = []
            for k in range(1, num_r):
                area_k = int(stats_r[k, cv2.CC_STAT_AREA])
                if area_k >= res_min_area:
                    candidates.append((float(area_k), k))
            candidates.sort(reverse=True)
            added_this_pass = 0
            for _, k in candidates[:120]:
                rx, ry, rw, rh, _ = (int(v) for v in stats_r[k])
                sub = (cc_r[ry : ry + rh, rx : rx + rw] == k).astype(np.uint8) * 255
                # Drop thin boundary-hugging edge-drift slivers (>= 65% in edge_band & thin)
                sub_bool = sub > 0
                edge_frac = float(np.mean(edge_band[ry : ry + rh, rx : rx + rw][sub_bool]))
                if edge_frac >= 0.65:
                    pad_dt = cv2.copyMakeBorder(sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    max_r = float(cv2.distanceTransform(pad_dt, cv2.DIST_L2, 3)[1:-1, 1:-1].max())
                    if max_r < 2.2:
                        continue

                col_rgb = _sample_dt_core_color(orig_rgb[ry : ry + rh, rx : rx + rw], sub)
                col_lab = _rgb_u8_to_cielab_std(np.array([col_rgb], dtype=np.uint8))[0]
                ren_core_lab = _rgb_u8_to_cielab_std(
                    np.array([_sample_dt_core_color(rendered_rgb[ry : ry + rh, rx : rx + rw], sub)], dtype=np.uint8)
                )[0]
                if float(_ciede2000(col_lab, ren_core_lab)) < thresh * 0.85:
                    continue

                # Noise gate: verify patch reduces RGB MAE and doesn't push local Laplacian chatter above original
                px0, py0 = max(0, rx - 1), max(0, ry - 1)
                px1, py1 = min(w, rx + rw + 1), min(h, ry + rh + 1)
                orig_patch = orig_rgb[py0:py1, px0:px1].astype(np.float32)
                ren_patch = rendered_rgb[py0:py1, px0:px1].astype(np.float32)
                err_before = float(np.mean(np.abs(orig_patch - ren_patch)))
                after_patch = ren_patch.copy()
                after_patch[ry - py0 : ry - py0 + rh, rx - px0 : rx - px0 + rw][sub_bool] = col_rgb
                err_after = float(np.mean(np.abs(orig_patch - after_patch)))
                if err_after >= err_before * 0.96:
                    continue

                after_gray = ren_gray[py0:py1, px0:px1].copy()
                col_luma = 0.299 * col_rgb[0] + 0.587 * col_rgb[1] + 0.114 * col_rgb[2]
                after_gray[ry - py0 : ry - py0 + rh, rx - px0 : rx - px0 + rw][sub_bool] = col_luma
                orig_lap = float(np.mean(np.abs(cv2.Laplacian(orig_gray[py0:py1, px0:px1], cv2.CV_32F))))
                after_lap = float(np.mean(np.abs(cv2.Laplacian(after_gray, cv2.CV_32F))))
                if after_lap > max(orig_lap * 1.15, orig_lap + 4.0):
                    continue

                # Snap residual fill to existing palette if perceptually close
                if palette_list:
                    p_labs = np.array([pl for _, pl in palette_list], dtype=np.float32)
                    p_des = _ciede2000(p_labs, np.broadcast_to(col_lab, p_labs.shape))
                    best_pi = int(np.argmin(p_des))
                    if float(p_des[best_pi]) <= opts.merge_delta_e * 0.75:
                        col_rgb = palette_list[best_pi][0]
                    else:
                        palette_list.append((col_rgb, col_lab))

                d_res = _mask_to_crack_svg_path(sub, tolerance=min(opts.tolerance, 0.7), corner_angle_deg=opts.corner_angle_deg)
                if not d_res:
                    continue
                d_shifted = _offset_svg_path(d_res, rx, ry) if (rx or ry) else d_res
                hex_col = rgb_to_hex(col_rgb)
                colors_used.add(hex_col)
                layer_groups["layer-3-residual"].append(
                    f'    <path d="{d_shifted}" fill="{hex_col}" fill-rule="evenodd"/>'
                )
                emitted_for_qa.append((d_shifted, col_rgb))
                path_count += 1
                residual_paths += 1
                added_this_pass += 1

            if added_this_pass == 0:
                break

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'shape-rendering="geometricPrecision">',
        f"  <!-- Generated by SVGder (Tesselisk engine: {len(colors_used)} colors, {path_count} paths, "
        f"{residual_paths} residual, cutout={opts.cutout}) -->",
    ]
    if bg_hex:
        lines.append(f'  <rect width="100%" height="100%" fill="{bg_hex}"/>')

    for gid, elems in layer_groups.items():
        if not elems:
            continue
        lines.append(f'  <g id="{gid}">')
        lines.extend(elems)
        lines.append("  </g>")
    lines.append("</svg>")

    stats = {
        "engine": "tesselisk",
        "width": w,
        "height": h,
        "colors": len(colors_used),
        "paths": path_count,
        "residual_paths": residual_paths,
        "cutout": opts.cutout,
        "background": bg_hex or "transparent",
    }
    return "\n".join(lines), stats
