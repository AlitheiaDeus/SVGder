# Tesselisk Engine Documentation

> Implementation reference for [`svgder/engines/tesselisk.py`](../../svgder/engines/tesselisk.py).  
> For the original research/design proposal, see [`tesselisk_proposal.md`](tesselisk_proposal.md).

Tesselisk is a **5-stage CPU raster-to-SVG vectorizer** designed for flat/cel-shaded illustrations and spritesheets. It combines OKLab/CIEDE2000 perceptual region merging, Law–Kang convex-hull depth ordering, amodal occlusion bridging, inter-pixel crack-edge contour tracing, and a closed-loop perceptual residual QA pass.

---

## Entrypoints & Options

* `vectorize_tesselisk(image_bgr, options=None, fg_mask=None) -> tuple[str, dict]`
  Runs the full 5-stage pipeline and returns `(svg_text, stats)`. Supports optional `fg_mask` for layered/masked vectorization (`svgder/layers.py`).
* `preview_tesselisk(image_bgr, options=None) -> np.ndarray`
  Fast raster preview of Stages 0–2 without Bezier curve fitting.

### `TesseliskOptions`
| Field | Default | Purpose |
| :--- | :---: | :--- |
| `merge_delta_e` | `4.5` | CIEDE2000 merge threshold for RAG region merging (palette snap uses `0.75 * merge_delta_e`) |
| `min_area` | `14.0` | Minimum component area in pixels |
| `rgf_sigma` | `0.75` | Scale parameter for Rolling Guidance Conditioning (`_condition_image`) |
| `bridge_radius` | `4` | Max gap radius for amodal occlusion bridging (`_bridge_amodal_occlusions`) |
| `residual_passes` | `1` | Number of Stage 4 closed-loop residual QA passes (`0` disables QA) |
| `residual_delta_e` | `8.5` | Initial CIEDE2000 residual threshold (steps down by `0.6` per pass, floor `1.8`) |
| `tolerance` | `0.85` | Schneider cubic Bezier fitting tolerance |
| `corner_angle_deg` | `42.0` | Corner preservation angle threshold |
| `background` | `"auto"` | `"auto"`, `"transparent"`, or `"white"` |
| `ink_on_top` | `True` | Prioritizes dark ink outlines above fill regions |
| `cutout` | `False` | When `True`, subtracts upper shapes for disjoint fabrication export (skips tucking and Stage 4) |

---

## Pipeline Architecture

### Stage 0 — Perceptual Conditioning & Silhouette (`_condition_image`, `_resolve_silhouette_and_bg`)
* Converts sRGB to **OKLab** (`_srgb_u8_to_oklab`) and standard **CIELAB** (`_rgb_u8_to_cielab_std`) with vectorized **CIEDE2000** (`_ciede2000`).
* Applies $O(N)$ Rolling Guidance Filter conditioning (`_guided_filter_bgr` + `_condition_image`) controlled by `rgf_sigma`.
* Resolves the foreground silhouette (`sil_mask`) and background hex (`bg_hex`), reusing `gremlin._detect_background_mask` when `fg_mask` is not provided.

### Stage 1 — Zero-Shift Watershed & Vectorized RAG Merging (`_build_scale_hierarchy`)
* Over-segments the conditioned image via zero-shift watershed basins.
* Merges adjacent basins in a vectorized Region Adjacency Graph (RAG) using **CIEDE2000** distance against `merge_delta_e`.

### Stage 2 — DT-Core Color, Law–Kang Depth & Amodal Bridging
* **Component Extraction (`_extract_components`):** Extracts connected `_Component` regions with bounding boxes and local masks.
* **DT-Core Color Sampling (`_sample_dt_core_color`):** Samples median RGB inside the distance-transform core (`dist >= 0.75 * d_max`) to avoid anti-aliased boundary fringes.
* **Palette Snapping (`_snap_component_palette`):** Snaps perceptually close component colors within `0.75 * merge_delta_e`.
* **Law–Kang Depth Ordering (`_order_depth_law_kang`):** Builds a convex-hull occlusion/depth graph to determine front-to-back painter's order (respecting `ink_on_top`).
* **Amodal Occlusion Bridging (`_bridge_amodal_occlusions`):** Bridges fragmented regions split by thin foreground strokes within `bridge_radius`.

### Stage 3 — Inter-Pixel Crack-Edge Contour Tracing (`_extract_crack_edge_contours`, `_mask_to_crack_svg_path`)
* **Overlap / Cutout Handling:**
  * Default (`cutout=False`): Fills covered holes (`_fill_covered_holes`) and applies silhouette-clamped seam tucking (`2 px` for base regions, `1 px` for detail regions) into `later_mask`.
  * Fabrication (`cutout=True`): Subtracts `later_mask` for disjoint non-overlapping paths.
* **Crack-Edge Tracing:** Traces inter-pixel boundary contours (avoiding 0.5 px pixel-center shrinkage) and fits corner-preserving cubic Beziers via `svgder.curves.fit_closed_contour_to_commands`.

### Stage 4 — Closed-Loop Perceptual Residual QA (`_rasterize_paths_srgb`, `_reject_aa_halos`)
* Skipped when `cutout=True` or `residual_passes == 0`.
* Rasterizes emitted `<path>` elements at `ss=2` in sRGB (`_rasterize_paths_srgb` via `_flatten_svg_path_subpaths`).
* Computes coarse CIELAB gate → exact **CIEDE2000** error map against `orig_rgb`.
* Rejects linear-blend anti-aliasing boundary halos (`_reject_aa_halos`) and thin edge-drift slivers (`edge_frac >= 0.65` with `max_r < 2.2`).
* Gates each candidate residual patch on:
  1. Core CIEDE2000 improvement (`>= 0.85 * thresh`),
  2. Patch RGB MAE reduction (`err_after < err_before * 0.96`),
  3. Local Laplacian chatter limit (`after_lap <= max(orig_lap * 1.15, orig_lap + 4.0)`).
* Snaps accepted patches to the existing palette if within `0.75 * merge_delta_e` and emits them into `layer-3-residual`.

---

## Output SVG Structure

Emits a single `<svg>` with `shape-rendering="geometricPrecision"` and up to three `<g>` layers:
* `<g id="layer-1-base">` — Non-ink regions with `area >= max(min_area * 4.0, total_sil_area * 0.015)`
* `<g id="layer-2-detail">` — Ink outlines and smaller detail regions
* `<g id="layer-3-residual">` — Residual QA patches recovered in Stage 4

Returns `stats`: `engine`, `width`, `height`, `colors`, `paths`, `residual_paths`, `cutout`, `background`.
