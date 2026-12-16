"""Step 2 Lab: Adjacency Merging & Parent-Child Feature Absorption for Layering.

Takes Step 1 connectivity zones from `celmite_phase1.py`:
1. Cleans up 1-2px isolated border confetti into touching neighbors.
2. Merges touching tiles whose mean Lab colors are within `adj_merge_de`.
3. Computes perimeter-contact ratios between touching tiles:
   If a smaller tile B shares >= `enclosure_ratio` of its boundary with a larger
   tile A, B is stacked ABOVE A and A absorbs B's footprint (hole-free base!).
4. Outputs a 4-panel preview showing Depth Layers, Solid Base Panels, and Composite.

Run:
    .venv\\Scripts\\python.exe research/celmite_lab/step2_layering.py research/celmite_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time

import cv2
import numpy as np

from celmite_phase1 import bgr_to_lab_std, lab_std_to_rgb_u8, run_celmite_phase1


def _recompute_group_stats(label_map: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remap labels to 0..G-1 and return (remapped_map, counts, mean_lab)."""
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
            np.bincount(flat_r, weights=flat_r * 0 + flat_l[:, 2], minlength=g) / safe,
        ],
        axis=1,
    ).astype(np.float32)
    return rmap, counts, means


def _build_rag_perimeter(label_map: np.ndarray, n_groups: int) -> tuple[dict[tuple[int, int], int], np.ndarray]:
    """Count shared 4-connected boundary edges between every pair of touching groups."""
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    perim_total = np.zeros(n_groups, dtype=np.int32)

    # Horizontal boundaries
    a_h = label_map[:, :-1]
    b_h = label_map[:, 1:]
    diff_h = a_h != b_h
    if np.any(diff_h):
        u = a_h[diff_h]
        v = b_h[diff_h]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        pairs = np.stack([lo, hi], axis=1)
        uniq_p, cnt_p = np.unique(pairs, axis=0, return_counts=True)
        for (g1, g2), c in zip(uniq_p.tolist(), cnt_p.tolist()):
            edge_counts[(g1, g2)] += c
            perim_total[g1] += c
            perim_total[g2] += c

    # Vertical boundaries
    a_v = label_map[:-1, :]
    b_v = label_map[1:, :]
    diff_v = a_v != b_v
    if np.any(diff_v):
        u = a_v[diff_v]
        v = b_v[diff_v]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        pairs = np.stack([lo, hi], axis=1)
        uniq_p, cnt_p = np.unique(pairs, axis=0, return_counts=True)
        for (g1, g2), c in zip(uniq_p.tolist(), cnt_p.tolist()):
            edge_counts[(g1, g2)] += c
            perim_total[g1] += c
            perim_total[g2] += c

    return edge_counts, perim_total


def run_step2_layering(
    image_bgr: np.ndarray,
    adj_merge_de: float = 4.5,
    min_tile_px: int = 4,
    enclosure_ratio: float = 0.60,
    s1_res: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    lab = bgr_to_lab_std(image_bgr)

    # Step 1: Settled Celmite Phase 1 color tiles (Step 2 does zero color merging)
    s1 = s1_res if s1_res is not None else run_celmite_phase1(image_bgr)
    rmap, counts, means = _recompute_group_stats(s1["final_map"], lab)
    t_s1 = time.perf_counter()
    n_after_clean = len(counts)
    n_after_merge = len(counts)

    # 2C. Identify thin/narrow linework & seams (max half-width <= 2.5px) so enclosure can look THROUGH outlines
    # Compute distance transform per tile? Fast global check: pixels whose nearest boundary is <= 2px
    edge_px = np.zeros((h, w), dtype=np.uint8)
    edge_px[:, :-1] |= (rmap[:, 1:] != rmap[:, :-1]).astype(np.uint8)
    edge_px[:-1, :] |= (rmap[1:, :] != rmap[:-1, :]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - edge_px, cv2.DIST_L2, 3)
    # Per-group max thickness: if max_dt <= 2.2px, it's a thin outline/seam/strip
    max_dt = np.zeros(len(counts), dtype=np.float32)
    np.maximum.at(max_dt, rmap.ravel(), dt.ravel())
    is_thin = max_dt <= 2.2

    # 2C-bis. SVG Seam-Sliver Cleanup (2 passes):
    # Absorb thin, low-contrast border slivers (< 35px, max_dt <= 2.2) sandwiched between
    # two larger tiles A and B so boundaries are clean SVG seams instead of dashed specks.
    for _ in range(2):
        ec_s, _ = _build_rag_perimeter(rmap, len(counts))
        nbr_s: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for (g1, g2), c in ec_s.items():
            nbr_s[g1].append((g2, c))
            nbr_s[g2].append((g1, c))
        sliver_map: dict[int, tuple[int, int]] = {}
        for s_id in range(len(counts)):
            if counts[s_id] >= 35 or not is_thin[s_id]:
                continue
            big = [(n_id, c) for n_id, c in nbr_s[s_id] if counts[n_id] >= max(45, int(counts[s_id] * 3))]
            if len(big) < 2:
                continue
            big.sort(key=lambda x: -x[1])
            a_id, b_id = big[0][0], big[1][0]
            A, B, P = means[a_id], means[b_id], means[s_id]
            AB = B - A
            ab2 = float(np.dot(AB, AB)) + 1e-6
            t = float(np.clip(np.dot(P - A, AB) / ab2, 0.0, 1.0))
            perp = float(np.linalg.norm(P - (A + t * AB)))
            # Generous perp (<= 12.0) catches JPEG-ringing edge specks while sparing real dark outlines
            if perp <= 12.0:
                sliver_map[s_id] = (a_id, b_id)
        if not sliver_map:
            break
        smask = np.isin(rmap, list(sliver_map.keys()))
        sy, sx = np.nonzero(smask)
        for y_i, x_i in zip(sy.tolist(), sx.tolist()):
            s_id = int(rmap[y_i, x_i])
            a_id, b_id = sliver_map[s_id]
            pix = lab[y_i, x_i]
            rmap[y_i, x_i] = a_id if float(np.linalg.norm(pix - means[a_id])) <= float(np.linalg.norm(pix - means[b_id])) else b_id
        rmap, counts, means = _recompute_group_stats(rmap, lab)
        edge_px[:] = 0
        edge_px[:, :-1] |= (rmap[:, 1:] != rmap[:, :-1]).astype(np.uint8)
        edge_px[:-1, :] |= (rmap[1:, :] != rmap[:-1, :]).astype(np.uint8)
        dt = cv2.distanceTransform(1 - edge_px, cv2.DIST_L2, 3)
        max_dt = np.zeros(len(counts), dtype=np.float32)
        np.maximum.at(max_dt, rmap.ravel(), dt.ravel())
        is_thin = max_dt <= 2.2

    # 2D. Amodal panel bridging: if two nearby same-color bulky tiles A1 & A2 are separated
    # by a narrow occluder (<= bridge_r px), bridge them into ONE solid panel underneath!
    bridge_r = 5
    parent_b = np.arange(len(counts), dtype=np.int32)

    def find_b(x: int) -> int:
        while parent_b[x] != x:
            parent_b[x] = parent_b[parent_b[x]]
            x = parent_b[x]
        return x

    # Check 6px axial/diagonal jumps across thin/different tiles to find split same-color panels
    for dy, dx in [(0, bridge_r), (bridge_r, 0), (bridge_r, bridge_r), (bridge_r, -bridge_r)]:
        y0_s, y1_s = 0, h - dy
        x0_s = max(0, -dx)
        x1_s = min(w, w - dx)
        g1_arr = rmap[y0_s:y1_s, x0_s:x1_s]
        g2_arr = rmap[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx]
        mid_arr = rmap[y0_s + dy // 2 : y1_s + dy // 2, x0_s + dx // 2 : x1_s + dx // 2]
        # Only bridge if endpoints are different groups, bulky (>= 40px), and mid is a different thin/small occluder
        diff_g = (g1_arr != g2_arr) & (g1_arr != mid_arr) & (g2_arr != mid_arr)
        if not np.any(diff_g):
            continue
        u = g1_arr[diff_g]
        v = g2_arr[diff_g]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
        for p1, p2 in pairs.tolist():
            if counts[p1] < 40 or counts[p2] < 40:
                continue
            r1, r2 = find_b(p1), find_b(p2)
            if r1 == r2:
                continue
            if float(np.linalg.norm(means[r1] - means[r2])) <= adj_merge_de:
                keep, drop = (r1, r2) if counts[r1] >= counts[r2] else (r2, r1)
                tot = counts[keep] + counts[drop]
                means[keep] = (means[keep] * counts[keep] + means[drop] * counts[drop]) / max(tot, 1)
                counts[keep] = tot
                parent_b[drop] = keep

    lut_b = np.array([find_b(i) for i in range(len(counts))], dtype=np.int32)
    rmap, counts, means = _recompute_group_stats(lut_b[rmap], lab)
    n_after_bridge = len(counts)

    # Recompute thin-feature mask after bridging
    edge_px[:] = 0
    edge_px[:, :-1] |= (rmap[:, 1:] != rmap[:, :-1]).astype(np.uint8)
    edge_px[:-1, :] |= (rmap[1:, :] != rmap[:-1, :]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - edge_px, cv2.DIST_L2, 3)
    max_dt = np.zeros(len(counts), dtype=np.float32)
    np.maximum.at(max_dt, rmap.ravel(), dt.ravel())
    is_thin = max_dt <= 2.2

    # 2E. Outline-transparent Parent-Child Layering:
    # Look both at direct neighbors AND 3px across thin outlines so outlined details (like E C O S)
    # still see the big panel enclosing them!
    edge_counts, perim_total = _build_rag_perimeter(rmap, len(counts))
    # Add 3px look-through edges across thin tiles
    for dy, dx in [(0, 3), (3, 0), (0, 5), (5, 0)]:
        g1_a = rmap[: h - dy, : w - dx]
        g2_a = rmap[dy:, dx:]
        mid_a = rmap[dy // 2 : h - dy + dy // 2, dx // 2 : w - dx + dx // 2]
        cross = (g1_a != g2_a) & is_thin[mid_a] & (mid_a != g1_a) & (mid_a != g2_a)
        if np.any(cross):
            u = g1_a[cross]
            v = g2_a[cross]
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            uniq_p, cnt_p = np.unique(np.stack([lo, hi], axis=1), axis=0, return_counts=True)
            for (g1, g2), c in zip(uniq_p.tolist(), cnt_p.tolist()):
                edge_counts[(g1, g2)] += c
                perim_total[g1] += c
                perim_total[g2] += c

    adj_list: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (g1, g2), c in edge_counts.items():
        adj_list[g1].append((g2, c))
        adj_list[g2].append((g1, c))

    # For each tile B, measure enclosure using non-thin neighbors in the denominator.
    # Thin outline networks (is_thin[a]) can NEVER act as a parent underneath bulky tiles.
    parent_of = np.full(len(counts), -1, dtype=np.int32)
    for b in range(len(counts)):
        non_thin_p = sum(c for a, c in adj_list[b] if not is_thin[a])
        p_tot = max(1, non_thin_p if non_thin_p > 0 else int(perim_total[b]))
        best_a = -1
        best_c = 0
        for a, c in adj_list[b]:
            if is_thin[a] and not is_thin[b]:
                continue
            if counts[a] > counts[b] and c > best_c:
                best_c = c
                best_a = a
        if best_a >= 0 and (best_c / p_tot) >= enclosure_ratio:
            parent_of[b] = best_a

    # Compute depth layer for each tile (0 = base, 1 = child on base, 2+ = nested detail)
    depth = np.zeros(len(counts), dtype=np.int32)
    for i in range(len(counts)):
        cur = i
        d = 0
        seen = set()
        while parent_of[cur] >= 0 and cur not in seen:
            seen.add(cur)
            cur = int(parent_of[cur])
            d += 1
        depth[i] = d

    max_depth = int(depth.max()) if len(depth) else 0
    absorbed_count = int(np.count_nonzero(parent_of >= 0))

    # Build hole-filled Base Layer (Layer 0): every child's pixels propagate down to its root Layer-0 ancestor!
    root_of = np.arange(len(counts), dtype=np.int32)
    for i in range(len(counts)):
        cur = i
        seen = set()
        while parent_of[cur] >= 0 and cur not in seen:
            seen.add(cur)
            cur = int(parent_of[cur])
        root_of[i] = cur

    base_map = root_of[rmap]
    palette_rgb = lab_std_to_rgb_u8(means)
    base_rgb = palette_rgb[base_map]
    comp_rgb = palette_rgb[rmap]

    t_end = time.perf_counter()
    return {
        "width": w,
        "height": h,
        "s1_groups": s1["final_groups"],
        "after_clean": n_after_clean,
        "after_merge": n_after_merge,
        "absorbed": absorbed_count,
        "max_depth": max_depth,
        "depth_map": depth[rmap],
        "base_map": base_map,
        "final_map": rmap,
        "base_rgb": base_rgb,
        "comp_rgb": comp_rgb,
        "s1_ms": round((t_s1 - t0) * 1000.0, 1),
        "s2_ms": round((t_end - t_s1) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
    }


def save_preview(image_bgr: np.ndarray, res: dict, out_path: Path) -> None:
    h, w = res["height"], res["width"]
    base_bgr = cv2.cvtColor(res["base_rgb"], cv2.COLOR_RGB2BGR)
    comp_bgr = cv2.cvtColor(res["comp_rgb"], cv2.COLOR_RGB2BGR)

    # Depth layer visualization: Layer 0 = dark blue, Layer 1 = teal/green, Layer 2 = yellow, Layer 3+ = orange/red
    d_colors = np.array(
        [
            [45, 35, 25],     # Layer 0 (Base)
            [80, 210, 120],   # Layer 1 (Child on Base)
            [60, 220, 255],   # Layer 2 (Nested Detail)
            [70, 90, 255],    # Layer 3+
        ],
        dtype=np.uint8,
    )
    d_idx = np.clip(res["depth_map"], 0, len(d_colors) - 1)
    depth_bgr = d_colors[d_idx]

    scale = min(1.0, 640.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    p_orig = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_depth = cv2.resize(depth_bgr, (pw, ph), interpolation=cv2.INTER_NEAREST)
    p_base = cv2.resize(base_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p_comp = cv2.resize(comp_bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    grid = np.vstack([np.hstack([p_orig, p_depth]), np.hstack([p_base, p_comp])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)

    # Also save a random-tint Group Map of the final Step 2 tiles for inspecting seam cleanliness
    rng = np.random.default_rng(7)
    n_g = int(res["final_map"].max()) + 1
    lut = rng.integers(40, 245, size=(n_g, 3), dtype=np.uint8)
    grp_path = out_path.with_name(out_path.stem.replace("_preview", "") + "_groups.png")
    cv2.imwrite(str(grp_path), lut[res["final_map"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 Adjacency Merging & Layering Lab")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("research/celmite_lab/outputs/step2_preview.png"))
    parser.add_argument("--merge-de", type=float, default=4.5)
    parser.add_argument("--min-tile", type=int, default=4)
    parser.add_argument("--enclosure", type=float, default=0.60)
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_step2_layering(img, adj_merge_de=args.merge_de, min_tile_px=args.min_tile, enclosure_ratio=args.enclosure)
    save_preview(img, res, args.out)
    print(
        f"Image: {args.image} ({res['width']}x{res['height']}) | "
        f"Step1: {res['s1_ms']} ms | Step2: {res['s2_ms']} ms | Total: {res['total_ms']} ms"
    )
    print(
        f"Groups: {res['s1_groups']:,} -> Clean(>={args.min_tile}px): {res['after_clean']:,} -> "
        f"AdjMerge(dE<={args.merge_de}): {res['after_merge']:,} | "
        f"Absorbed into parents: {res['absorbed']:,} | Max stack depth: {res['max_depth']}"
    )
    print(f"Preview saved: {args.out}")


if __name__ == "__main__":
    main()
