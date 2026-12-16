# Celmite Lab (`research/celmite_lab/`)

Exploratory workspace for a **raster-first, layered vectorization pipeline** (separate from `svgder/engines/tesselisk.py`), tested primarily against `cel-shading_13.jpg`.

---

## Phase 1 Specification (Hard Reference)

> Canonical plain-English frame of reference for Phase 1 (**Image → Clean Settled Color Tiles**). Code changes in Phase 1 should follow these 12 steps explicitly without folding or skipping stages.

1. **Load & Convert:** Load the full-resolution image (`1024×1024`) and convert into the working perceptual color space (RGB/HSV/CIELAB/OKLCH).
2. **Wide-Radius Initial Grouping:** For each pixel, check its neighbors in a **wide radius**. If a neighbor is within a tight threshold distance (scaled for the black/white poles), add it to the group. Tight enough to keep shallow gradient bands in different groups. Do **not** skip pixels that are already in a group (allows transitive range discovery). Contiguity is not required at this stage—every pixel gets a group, even if alone.
3. **Cleanup First Pass (Rough Groups):** Any group that is **"rough"** (icicle edges or disjointed pixel feathering—indicating the threshold was too tight for that local area) is deemed unfit. Rescan pixels in rough groups (and adjacent rough/unsettled neighbors, without leaking into already-clean groups) using a **tighter radius** and a **slightly looser threshold**.
4. **Filter Outliers (Pass 1):** Any whole group below the threshold pixel mass is marked as an outlier.
5. **Rescue Pass:** Check if outlier pixels can form a gentle (non-steep) bridge across broken grouped islands to reconnect them.
6. **Split Into Contiguous Islands:** Split any non-contiguous groups from Step 2/5 into their own spatially contiguous islands.
7. **Filter Outliers (Pass 2):** Any island below the threshold pixel mass at this stage is marked as an outlier.
8. **Combine Outliers:** Combine all contiguous outlier pixels into a single unassigned outlier pool ("clusterfuck").
9. **Errant Seed Check:** Check if any small/rough isolated seed sitting inside or between outlier pools should be demoted back into the outlier pool so it doesn't act as a rogue anchor in Step 10.
10. **Best-First Edge Propagation:** Propagate inward from the edges of the outlier pool by always snapping the outlier pixel with the **closest color distance** to an adjacent clean group first. Once snapped, it leaves the outlier pool and becomes a candidate boundary for the next search (allowing chains to propagate cleanly down thin dark lines instead of snapping sideways).
11. **Compute Group Means:** Once all groups are clean, compute each group's mean color and assign the group color *(noting: computing core means before/excluding Step-10 border AA pixels prevents thin dark lines from washing out)*.
12. **Narrow-Radius / Adjacency Merge:** Run a fresh narrow-radius (or direct adjacency) grouping pass over the settled mean-colored groups so adjacent fragments whose settled means match can cleanly merge.

### Logical Verification Notes
- **Step 2 (Wide radius vs. shallow gradients & poles):** Checking 1 px steps inside a wide radius can transitively chain shallow bands if even one narrow corner ramp falls `<= tight_thresh`; requiring local weighted consensus (`min_agree` matching neighbors in `R=3`) keeps flat shallow bands distinct while leaving thin/seam pixels to Step 3. Keep black/white pole scaling mild so dark-blue sky bands (`L ≈ 8–22`) don't collapse with black ink.
- **Step 3 (Rescan scope):** Rescan rough/stray pixels tighter+looser (span-capped so steep walls don't chain) to heal thin lines and tight gradients (`eye_L` iris/catchlights), and attach remaining tiny strays to their single closest touching clean group *without* bridging two distinct clean groups together.
- **Step 5 (Rescue vs. cross-group bleed):** Rescuing should only bridge fragments within a modest color delta (not across sharp contrast walls) so lit regions don't bridge into shadows.
- **Step 9 (Errant seeds):** Target tiny low-contrast seam crumbs (`<= 10 px` mostly touching outliers) while sparing high-contrast features (like bright eye catchlights) so they aren't swallowed.
- **Step 11 (Mean stability):** Computing group means from the core pixels (excluding Step-10 snapped AA border pixels) avoids graying out thin 1–2 px dark ink lines.

---

## Folder Structure

- **Active Pipeline & Tools** (root of `research/celmite_lab/`)
  - [`celmite_phase1.py`](celmite_phase1.py) — **Celmite Phase 1:** Clean 12-step implementation matching the specification above (`1.1`–`1.13` inspectable outputs), including linear-RGB AA border-sleeve demotion in Step 9.
  - [`celmite_phase2.py`](celmite_phase2.py) — **Celmite Phase 2:** Independent Volume & BBox layer tracks (`larger = lower`), Kahn topological sort + strict DAG layer adjustment (`0` same-layer seams, `0` cycles), recursive nested pothole fill, constrained seam Infection (`1 int32 canvas per layer`), and simulated `1 px` vectorization pothole check.
  - [`celmite_phase3.py`](celmite_phase3.py) — **Celmite Phase 3:** Tight-bbox sub-pixel cubic Bezier fitting (`svgder.curves` + `curves-rs`), emitting `<g id="layer-0..N">` layered `.svg` + exact Bezier rasterization QA.
  - [`legacy_radius_sample_lab.py`](legacy_radius_sample_lab.py) & [`legacy_step2_layering.py`](legacy_step2_layering.py) — Legacy pre-spec Phase 1 & Phase 2 prototypes (preserved as reference).
  - [`build_gallery.py`](build_gallery.py) & [`serve.py`](serve.py) — Auto-rebuilding 1024×1024 gallery server (`1.1`–`1.14` + `2.1`–`2.6` + `3.1`–`3.2`) with `7×7`/`3×3` variance views, native SVG preview/download, and free split comparison.
  - [`color_wheel.py`](color_wheel.py) — 2D CIELAB `(a, b)` color wheel + 1D Hue & Neutral Lightness histograms.
  - [`color_space_analyzer.html`](color_space_analyzer.html) — Interactive 3D color-space point cloud & analyzer.
  - [`cel-shading_13.jpg`](cel-shading_13.jpg) — Primary `1024×1024` test image.
- [`outputs/`](outputs/) — Latest generated previews & diff overlays (`radius_sample_preview.png`, `radius_sample_diff.png`, `step2_preview.png`, `color_wheel.png`).
- [`pinned/`](pinned/) — Frozen working checkpoints for rollback safety:
  - `flood_lab_v1_pinned.py` + `flood_preview_v1_pinned.png` (2-metric 8-connected flood baseline)
  - `radius_sample_v1_pinned.py` + `radius_sample_v1_pinned.png` (random 12-sample `radius=6` baseline)
  - `radius_sample_v2_pinned.py` + `radius_sample_v2_pinned.png` + `radius_sample_v2_diff.png` (full-disk `radius=4`, `thresh=2.0`, AA-absolved, 1.623% mean RGB diff)
- [`archive/`](archive/) — Earlier Step 1 experiments (`step1_palette.py`, `step1_hue_lab.py`, `step1_auto.py`, `flood_lab.py`, `quad_flood_lab.py`, `workbench_server.py`, `workbench.html`) and their intermediate panels/reports.

---

## Quick Commands

```powershell
# Celmite Phase 1: Explicit 12-step grouping -> celmite_phase1_final.png
.venv\Scripts\python.exe research/celmite_lab/celmite_phase1.py research/celmite_lab/cel-shading_13.jpg

# Build full 1024x1024 gallery (1.1-1.14 + 2.1-2.6) or serve live on port 8767
.venv\Scripts\python.exe research/celmite_lab/build_gallery.py research/celmite_lab/cel-shading_13.jpg --crop 487,790,73,91
.venv\Scripts\python.exe research/celmite_lab/serve.py --port 8767

# Celmite Phase 2: Acyclic Depth Layering + Constrained Infection + Pothole QA
.venv\Scripts\python.exe research/celmite_lab/celmite_phase2.py research/celmite_lab/cel-shading_13.jpg

# Celmite Phase 3: Layered Cubic Bezier SVG (BBox track default)
.venv\Scripts\python.exe research/celmite_lab/celmite_phase3.py research/celmite_lab/cel-shading_13.jpg

# Color wheel & Hue/Lightness histograms
.venv\Scripts\python.exe research/celmite_lab/color_wheel.py research/celmite_lab/cel-shading_13.jpg
```
