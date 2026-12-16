"""Celmite Phase 2: Acyclic Depth Layering & Neighbor-Constrained Infection.

Consumes settled Phase 1 color tiles from `celmite_phase1.py` and builds overlap-sealed,
z-ordered vectorization layers:

1. Global RAG, bounding-box/volume stats, 90th-percentile half-width (`is_thin`),
   and look-through parent-child enclosure DAG (`enclosure_ratio = 0.65`).
2. Independent Base Layer orderings (`larger = lower`):
   - Track A: Element Volume (`area`)
   - Track B: Bounding Box (`max(w, h)`)
3. Cycle-free Topological Layer Adjustment (Kahn's topo sort over `parent_of` +
   `is_thin` prioritized above bulky tiles, placing every tile strictly above
   lower-ranked touching neighbors -> 0 same-layer seams, 0 Penrose-stairs cycles).
4. Neighbor-Constrained Infection (`1 int32 label canvas per layer`):
   - Recursively fills nested enclosed descendants solid on ancestor layers.
   - Grows lower tiles up to `infect_px` deep strictly inside adjacent higher tiles
     (stopping at 1 px under `is_thin` outlines so opposite sides never bleed through).
5. Simulated Vectorization Pothole Check (1 px contour-shrinkage stress test).

Run standalone:
    .venv\\Scripts\\python.exe research/celmite_lab/celmite_phase2.py research/celmite_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import heapq
from pathlib import Path
import time

import cv2
import numpy as np

from celmite_phase1 import bgr_to_lab_std, lab_std_to_rgb_u8, run_celmite_phase1


# ---------------------------------------------------------------------------
# Tile Geometry, RAG & Topological Analysis
# ---------------------------------------------------------------------------

def _remap_sequential(label_map: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remap labels to 0..G-1 and return (rmap, counts, mean_lab)."""
    uniq, inv = np.unique(label_map, return_inverse=True)
    h, w = label_map.shape
    rmap = inv.reshape(h, w).astype(np.int32)
    g = len(uniq)
    flat_r = rmap.ravel()
    flat_l = lab.reshape(-1, 3)
    counts = np.bincount(flat_r, minlength=g)
    safe = np.maximum(counts, 1)
    means = np.stack(
        [
            np.bincount(flat_r, weights=flat_l[:, 0], minlength=g) / safe,
            np.bincount(flat_r, weights=flat_l[:, 1], minlength=g) / safe,
            np.bincount(flat_r, weights=flat_l[:, 2], minlength=g) / safe,
        ],
        axis=1,
    ).astype(np.float32)
    return rmap, counts, means


def _analyze_tiles(
    rmap: np.ndarray,
    counts: np.ndarray,
    enclosure_ratio: float = 0.65,
    thin_p90_dt: float = 2.2,
) -> dict:
    """Compute per-tile bbox, 90th-pct half-width thinness, direct RAG, and enclosure parent DAG."""
    h, w = rmap.shape
    n_g = len(counts)
    flat_r = rmap.ravel()

    # Bounding boxes
    ys, xs = np.mgrid[0:h, 0:w]
    min_x = np.full(n_g, w, dtype=np.int32)
    max_x = np.full(n_g, -1, dtype=np.int32)
    min_y = np.full(n_g, h, dtype=np.int32)
    max_y = np.full(n_g, -1, dtype=np.int32)
    np.minimum.at(min_x, flat_r, xs.ravel())
    np.maximum.at(max_x, flat_r, xs.ravel())
    np.minimum.at(min_y, flat_r, ys.ravel())
    np.maximum.at(max_y, flat_r, ys.ravel())
    bw = np.maximum(1, max_x - min_x + 1)
    bh = np.maximum(1, max_y - min_y + 1)
    bmax = np.maximum(bw, bh)

    # Single global Euclidean distance transform from tile seams -> 90th-pct thickness per tile
    edge_px = np.zeros((h, w), dtype=np.uint8)
    edge_px[:, :-1] |= (rmap[:, 1:] != rmap[:, :-1]).astype(np.uint8)
    edge_px[:-1, :] |= (rmap[1:, :] != rmap[:-1, :]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - edge_px, cv2.DIST_L2, 3)

    order = np.lexsort((dt.ravel(), flat_r))
    sorted_dt = dt.ravel()[order]
    ends = np.cumsum(counts)
    starts = ends - counts
    p90_idx = np.minimum(starts + np.round(0.90 * np.maximum(counts - 1, 0)).astype(np.int64), len(sorted_dt) - 1)
    p90_dt = sorted_dt[p90_idx].astype(np.float32)
    is_thin = p90_dt <= thin_p90_dt

    # Direct 4-connected RAG
    direct_edges: dict[tuple[int, int], int] = defaultdict(int)
    perim_direct = np.zeros(n_g, dtype=np.int32)
    for a, b in ((rmap[:, :-1], rmap[:, 1:]), (rmap[:-1, :], rmap[1:, :])):
        diff = a != b
        if not np.any(diff):
            continue
        u = a[diff]
        v = b[diff]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        pairs, pcnt = np.unique(np.stack([lo, hi], axis=1), axis=0, return_counts=True)
        for (g1, g2), c in zip(pairs.tolist(), pcnt.tolist()):
            direct_edges[(g1, g2)] += c
            perim_direct[g1] += c
            perim_direct[g2] += c

    direct_adj: dict[int, list[int]] = defaultdict(list)
    for (g1, g2) in direct_edges:
        direct_adj[g1].append(g2)
        direct_adj[g2].append(g1)

    # Look-through contacts across thin ink lines (3px & 5px) for enclosure inference
    look_edges: dict[tuple[int, int], int] = defaultdict(int, direct_edges)
    for dy, dx in ((0, 3), (3, 0), (0, 5), (5, 0)):
        g1_a = rmap[: h - dy, : w - dx]
        g2_a = rmap[dy:, dx:]
        mid_a = rmap[dy // 2 : h - dy + dy // 2, dx // 2 : w - dx + dx // 2]
        cross = (g1_a != g2_a) & is_thin[mid_a] & (mid_a != g1_a) & (mid_a != g2_a)
        if np.any(cross):
            u = g1_a[cross]
            v = g2_a[cross]
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            pairs, pcnt = np.unique(np.stack([lo, hi], axis=1), axis=0, return_counts=True)
            for (g1, g2), c in zip(pairs.tolist(), pcnt.tolist()):
                look_edges[(g1, g2)] += c

    look_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (g1, g2), c in look_edges.items():
        look_adj[g1].append((g2, c))
        look_adj[g2].append((g1, c))

    # Build strict acyclic parent_of DAG (area[parent] > area[child], thin never parents bulky)
    parent_of = np.full(n_g, -1, dtype=np.int32)
    for b in range(n_g):
        non_thin_p = sum(c for a, c in look_adj[b] if not is_thin[a])
        p_tot = max(1, non_thin_p if non_thin_p > 0 else int(perim_direct[b]))
        best_a = -1
        best_c = 0
        for a, c in look_adj[b]:
            if is_thin[a] and not is_thin[b]:
                continue
            if counts[a] > counts[b] and c > best_c:
                best_c = c
                best_a = a
        if best_a >= 0 and (best_c / p_tot) >= enclosure_ratio:
            parent_of[b] = best_a

    return {
        "n_groups": n_g,
        "area": counts,
        "bw": bw,
        "bh": bh,
        "bmax": bmax,
        "dt": dt,
        "p90_dt": p90_dt,
        "is_thin": is_thin,
        "direct_edges": direct_edges,
        "direct_adj": direct_adj,
        "parent_of": parent_of,
    }


# ---------------------------------------------------------------------------
# Base Metric Ordering, Topological Sort & Strict DAG Layer Adjustment
# ---------------------------------------------------------------------------

def _compute_base_tiers(metric_vals: np.ndarray, thresholds: tuple[int, ...]) -> np.ndarray:
    """Bucket metric values descending into coarse base tiers (largest -> L0)."""
    tiers = np.full(len(metric_vals), len(thresholds), dtype=np.int32)
    for t_idx, th in enumerate(thresholds):
        mask = (metric_vals >= th) & (tiers == len(thresholds))
        tiers[mask] = t_idx
    return tiers


def _kahn_topo_order(
    metric_vals: np.ndarray,
    area: np.ndarray,
    is_thin: np.ndarray,
    parent_of: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Topological sort over `parent_of` DAG using (bool(is_thin), -metric, -area, id) priority."""
    n_g = len(area)
    indeg = np.zeros(n_g, dtype=np.int32)
    children: dict[int, list[int]] = defaultdict(list)
    for c in range(n_g):
        p = int(parent_of[c])
        if p >= 0:
            indeg[c] = 1
            children[p].append(c)

    pq: list[tuple[int, int, int, int]] = []
    for u in range(n_g):
        if indeg[u] == 0:
            heapq.heappush(pq, (1 if is_thin[u] else 0, -int(metric_vals[u]), -int(area[u]), u))

    rank_order: list[int] = []
    rank_pos = np.empty(n_g, dtype=np.int32)
    heappop = heapq.heappop
    heappush = heapq.heappush

    while pq:
        _, _, _, u = heappop(pq)
        rank_pos[u] = len(rank_order)
        rank_order.append(u)
        for ch in children[u]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heappush(pq, (1 if is_thin[ch] else 0, -int(metric_vals[ch]), -int(area[ch]), ch))

    if len(rank_order) != n_g:
        raise RuntimeError(f"Cycle detected in parent_of DAG: placed {len(rank_order)}/{n_g}")
    return rank_order, rank_pos


def _adjust_layers_strict_dag(
    rank_order: list[int],
    rank_pos: np.ndarray,
    base_tiers: np.ndarray,
    direct_adj: dict[int, list[int]],
    parent_of: np.ndarray,
    direct_edges: dict[tuple[int, int], int],
) -> tuple[np.ndarray, int, int]:
    """Assign layers strictly above every lower-ranked touching neighbor and parent."""
    n_g = len(rank_pos)
    layers = np.zeros(n_g, dtype=np.int32)

    for u in rank_order:
        req = int(base_tiers[u])
        u_rp = int(rank_pos[u])
        p = int(parent_of[u])
        if p >= 0:
            req = max(req, int(layers[p]) + 1)
        for v in direct_adj[u]:
            if int(rank_pos[v]) < u_rp:
                req = max(req, int(layers[v]) + 1)
        layers[u] = req

    same_edges = 0
    order_inversions = 0
    for (g1, g2) in direct_edges:
        if layers[g1] == layers[g2]:
            same_edges += 1
        elif (rank_pos[g1] < rank_pos[g2] and layers[g1] > layers[g2]) or (
            rank_pos[g2] < rank_pos[g1] and layers[g2] > layers[g1]
        ):
            order_inversions += 1

    return layers, same_edges, order_inversions


# ---------------------------------------------------------------------------
# Neighbor-Constrained Infection & Recursive Nested Absorption
# ---------------------------------------------------------------------------

def _build_per_layer_infection(
    rmap: np.ndarray,
    layers: np.ndarray,
    parent_of: np.ndarray,
    is_thin: np.ndarray,
    infect_px: int = 2,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Build one `int32` (H, W) canvas per layer with recursive nested fills + constrained Infection.

    Returns:
      - layer_maps: list where `layer_maps[L]` stores `tile_id + 1` (0 = absent on layer L)
      - nested_fill_mask: boolean (H, W) where at least one ancestor tile filled a nested child hole
      - seam_infect_mask: boolean (H, W) where at least one lower tile infected an adjacent higher tile
    """
    h, w = rmap.shape
    n_g = len(layers)
    max_l = int(layers.max()) if n_g > 0 else 0

    # Precompute for each tile its ancestor tile ID per layer index (direct + recursive parent_of)
    anc_luts = [np.zeros(n_g, dtype=np.int32) for _ in range(max_l + 1)]
    for u in range(n_g):
        lu = int(layers[u])
        anc_luts[lu][u] = u + 1
        cur = int(parent_of[u])
        while cur >= 0:
            lc = int(layers[cur])
            anc_luts[lc][u] = cur + 1
            cur = int(parent_of[cur])

    base_l = layers[rmap]
    thick_higher_mask = (~is_thin)[rmap]
    nested_fill_mask = np.zeros((h, w), dtype=bool)
    seam_infect_mask = np.zeros((h, w), dtype=bool)

    nbr_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
    nbr_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    layer_maps: list[np.ndarray] = []
    for L in range(max_l + 1):
        canvas = anc_luts[L][rmap]
        # Track pixels filled by ancestor absorption (excluding native owners on layer L)
        nested_here = (canvas > 0) & (base_l != L)
        nested_fill_mask |= nested_here

        # Step-by-step Infection strictly into higher-layer pixels (`base_l > L`)
        higher_any = base_l > L
        if L < max_l and np.any(canvas > 0) and np.any(higher_any):
            for step_i in range(infect_px):
                allowed = higher_any if step_i == 0 else (higher_any & thick_higher_mask)
                empty_target = (canvas == 0) & allowed
                if not np.any(empty_target):
                    break
                pad = np.pad(canvas, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                claimed = np.zeros((h, w), dtype=np.int32)
                # Prefer orthogonal 4-neighbors before diagonals
                offsets = nbr_8 if step_i == 0 else nbr_4
                for dy, dx in offsets:
                    src = pad[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                    take = empty_target & (claimed == 0) & (src > 0)
                    if np.any(take):
                        claimed[take] = src[take]
                hit = claimed > 0
                if not np.any(hit):
                    break
                canvas = np.where(hit, claimed, canvas)
                seam_infect_mask |= hit

        layer_maps.append(canvas)

    return layer_maps, nested_fill_mask, seam_infect_mask


def _simulate_pothole_check(
    rmap: np.ndarray,
    layer_maps: list[np.ndarray],
    is_thin: np.ndarray,
) -> dict:
    """Compare 1-px contour erosion without Phase 2 vs with Phase 2 per-layer Infection."""
    h, w = rmap.shape

    def _erode_same_id(m: np.ndarray, ignore_zero: bool) -> np.ndarray:
        keep = m > 0 if ignore_zero else np.ones((h, w), dtype=bool)
        if not np.any(keep):
            return keep
        # Edge-pad image boundaries because SVG viewBox clips paths flush at x=0/W, y=0/H
        pad = np.pad(m, ((1, 1), (1, 1)), mode="edge")
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            keep &= pad[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] == m
        return keep

    raw_covered = _erode_same_id(rmap, ignore_zero=False)
    unsealed_potholes = int(np.sum(~raw_covered))

    phase2_covered = np.zeros((h, w), dtype=bool)
    for canvas in layer_maps:
        if np.any(canvas > 0):
            phase2_covered |= _erode_same_id(canvas, ignore_zero=True)

    exposed = ~phase2_covered
    thin_px = is_thin[rmap]
    non_hairline_potholes = int(np.sum(exposed & (~thin_px)))
    hairline_potholes = int(np.sum(exposed & thin_px))

    return {
        "unsealed_potholes": unsealed_potholes,
        "non_hairline_potholes": non_hairline_potholes,
        "hairline_potholes": hairline_potholes,
        "raw_exposed_mask": ~raw_covered,
        "phase2_exposed_mask": exposed,
    }


# ---------------------------------------------------------------------------
# Colorize Depth Layers Helper
# ---------------------------------------------------------------------------

def colorize_layer_map(layer_grid: np.ndarray) -> np.ndarray:
    """High-contrast perceptually ordered depth palette (L0 deep indigo -> warm bright highs)."""
    palette = np.array(
        [
            [70, 32, 22],     # L0: Deep Navy (lowest/largest)
            [135, 75, 25],    # L1: Cobalt Blue
            [165, 145, 35],   # L2: Teal
            [115, 195, 75],   # L3: Emerald
            [55, 215, 195],   # L4: Chartreuse/Gold
            [45, 175, 250],   # L5: Amber
            [75, 105, 255],   # L6: Coral
            [165, 70, 245],   # L7: Magenta
            [235, 130, 255],  # L8: Pink
            [245, 220, 255],  # L9+: Pale highlight
        ],
        dtype=np.uint8,
    )
    idx = np.clip(layer_grid, 0, len(palette) - 1)
    return palette[idx]


# ---------------------------------------------------------------------------
# Public Pipeline Entrypoint
# ---------------------------------------------------------------------------

def run_celmite_phase2(
    image_bgr: np.ndarray,
    s1_res: dict | None = None,
    enclosure_ratio: float = 0.65,
    infect_px: int = 2,
    active_track: str = "volume",
) -> dict:
    """Execute Celmite Phase 2 over settled Phase 1 tiles (running BOTH Volume & BBox tracks)."""
    t0 = time.perf_counter()
    lab = bgr_to_lab_std(image_bgr)
    s1 = s1_res if s1_res is not None else run_celmite_phase1(image_bgr)
    t_s1 = time.perf_counter()

    rmap, counts, means = _remap_sequential(s1["final_map"], lab)
    info = _analyze_tiles(rmap, counts, enclosure_ratio=enclosure_ratio)
    n_g = info["n_groups"]

    # Track A: Element Volume (larger area = lower)
    vol_base_tiers = _compute_base_tiers(info["area"], (16384, 4096, 1024, 256, 64))
    vol_rank_order, vol_rank_pos = _kahn_topo_order(info["area"], info["area"], info["is_thin"], info["parent_of"])
    vol_adj_layers, vol_same, vol_inv = _adjust_layers_strict_dag(
        vol_rank_order, vol_rank_pos, vol_base_tiers, info["direct_adj"], info["parent_of"], info["direct_edges"]
    )

    # Track B: Bounding Box Size (larger bmax = lower, with thin ink ranked above bulky panels)
    bbox_base_tiers = _compute_base_tiers(info["bmax"], (384, 192, 96, 48, 24))
    bbox_rank_order, bbox_rank_pos = _kahn_topo_order(info["bmax"], info["area"], info["is_thin"], info["parent_of"])
    bbox_adj_layers, bbox_same, bbox_inv = _adjust_layers_strict_dag(
        bbox_rank_order, bbox_rank_pos, bbox_base_tiers, info["direct_adj"], info["parent_of"], info["direct_edges"]
    )

    # Run Infection + Pothole Simulation on selected active track (plus verify non-zero gap sealing)
    chosen_layers = vol_adj_layers if active_track == "volume" else bbox_adj_layers
    layer_maps, nested_mask, infect_mask = _build_per_layer_infection(
        rmap, chosen_layers, info["parent_of"], info["is_thin"], infect_px=infect_px
    )
    qa = _simulate_pothole_check(rmap, layer_maps, info["is_thin"])

    # Visualize Base Layer (L0 + recursive descendants) & Infection overlay
    palette_rgb = lab_std_to_rgb_u8(means)
    base_rgb = np.zeros((rmap.shape[0], rmap.shape[1], 3), dtype=np.uint8)
    # Paint layers bottom-up on canvas to confirm hole-free overlap composition matches original
    comp_rgb = np.zeros_like(base_rgb)
    for L_idx, c_map in enumerate(layer_maps):
        nz = c_map > 0
        if np.any(nz):
            comp_rgb[nz] = palette_rgb[c_map[nz] - 1]
            if L_idx == 0:
                base_rgb[nz] = palette_rgb[c_map[nz] - 1]

    # Visual overlay showing how lower layers seal potholes (Green=nested fill, Yellow=seam infection)
    infect_vis_bgr = (cv2.cvtColor(palette_rgb[rmap], cv2.COLOR_RGB2BGR).astype(np.float32) * 0.35).astype(np.uint8)
    infect_vis_bgr[infect_mask] = np.array([45, 215, 255], dtype=np.uint8)   # Yellow: seam infection
    infect_vis_bgr[nested_mask] = np.array([75, 230, 95], dtype=np.uint8)    # Green: nested solid absorption

    # Simulated Pothole Check visual (Dim background; Teal=sealed edge seam, Red=residual gap)
    qa_vis_bgr = (image_bgr.astype(np.float32) * 0.28).astype(np.uint8)
    sealed_seam = qa["raw_exposed_mask"] & (~qa["phase2_exposed_mask"])
    qa_vis_bgr[sealed_seam] = np.array([205, 210, 55], dtype=np.uint8)       # Teal: seam sealed by Phase 2
    qa_vis_bgr[qa["phase2_exposed_mask"] & info["is_thin"][rmap]] = np.array([45, 165, 255], dtype=np.uint8)  # Orange: thin hairline
    qa_vis_bgr[qa["phase2_exposed_mask"] & (~info["is_thin"][rmap])] = np.array([50, 50, 255], dtype=np.uint8)  # Red: non-hairline gap

    t_end = time.perf_counter()

    return {
        "n_groups": n_g,
        "rmap": rmap,
        "absorbed": int(np.count_nonzero(info["parent_of"] >= 0)),
        "thin_count": int(np.sum(info["is_thin"])),
        "total_seams": len(info["direct_edges"]),
        "vol_base_map": vol_base_tiers[rmap],
        "vol_adj_map": vol_adj_layers[rmap],
        "vol_max_layer": int(vol_adj_layers.max()) if n_g else 0,
        "vol_same_edges": vol_same,
        "vol_order_inversions": vol_inv,
        "bbox_base_map": bbox_base_tiers[rmap],
        "bbox_adj_map": bbox_adj_layers[rmap],
        "bbox_max_layer": int(bbox_adj_layers.max()) if n_g else 0,
        "bbox_same_edges": bbox_same,
        "bbox_order_inversions": bbox_inv,
        "track_layer_diff_tiles": int(np.sum(vol_adj_layers != bbox_adj_layers)),
        "layer_maps": layer_maps,
        "active_track": active_track,
        "palette_rgb": palette_rgb,
        "nested_fill_px": int(np.sum(nested_mask)),
        "seam_infect_px": int(np.sum(infect_mask)),
        "base_rgb": base_rgb,
        "comp_rgb": comp_rgb,
        "infect_vis_bgr": infect_vis_bgr,
        "qa_vis_bgr": qa_vis_bgr,
        "qa": qa,
        "s1_ms": round((t_s1 - t0) * 1000.0, 1),
        "s2_ms": round((t_end - t_s1) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Celmite Phase 2: Depth Layering & Constrained Infection")
    parser.add_argument("image", type=Path)
    parser.add_argument("--enclosure", type=float, default=0.65)
    parser.add_argument("--infect-px", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=Path("research/celmite_lab/outputs"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_celmite_phase2(img, enclosure_ratio=args.enclosure, infect_px=args.infect_px)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_dir / "celmite_phase2_infect.png"), res["infect_vis_bgr"])
    cv2.imwrite(str(args.out_dir / "celmite_phase2_pothole_qa.png"), res["qa_vis_bgr"])

    qa = res["qa"]
    print(f"Celmite Phase 2 completed in {res['s2_ms']:.1f} ms (Phase 1: {res['s1_ms']:.1f} ms)")
    print(f"  Tiles: {res['n_groups']:,} ({res['thin_count']:,} thin p90<=2.2) | Absorbed nested: {res['absorbed']:,} | Seams: {res['total_seams']:,}")
    print(f"  Volume Track : L0..L{res['vol_max_layer']} | same_layer_edges={res['vol_same_edges']} | cycles/inversions={res['vol_order_inversions']}")
    print(f"  BBox Track   : L0..L{res['bbox_max_layer']} | same_layer_edges={res['bbox_same_edges']} | cycles/inversions={res['bbox_order_inversions']}")
    print(f"  Volume vs BBox adjusted layer diff tiles: {res['track_layer_diff_tiles']:,}/{res['n_groups']:,}")
    print(f"  Infection Coverage: nested_fill={res['nested_fill_px']:,} px | seam_infect={res['seam_infect_px']:,} px")
    print(
        f"  Pothole Check (1px shrink): raw_exposed={qa['unsealed_potholes']:,} px -> "
        f"non_hairline_potholes={qa['non_hairline_potholes']} px (hairlines={qa['hairline_potholes']:,} px)"
    )


if __name__ == "__main__":
    main()
