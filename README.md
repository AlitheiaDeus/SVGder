# SVGder

> **Raster-to-SVG Lab** — eight built-in CPU vectorization engines (plus optional `Unlimited SVG` VLM) in one CLI & interactive Studio: **Gremlin** (Bezier tracer), **Canny** (multi-channel edge strokes), **Gaussian Blobs** (splat optimizer), **Low-Poly** (Delaunay mesh), **Floodfill** (edge-barrier regions), **String Art** (3× virtual pin-ring chords), **Tesselisk** (amodal painter's-order + crack-edge residual QA), and **Celmite** (consensus grouping + acyclic BBox layering + constrained seam infection).

---

## Ramapillar Showcase

Converted from the `1024×1024` raster [Ramapillar.jpeg](Ramapillar.jpeg):

| Original Raster | **Gremlin** (Flagship) | **Canny** (`colored`) | **Gaussian Blobs** (Soft) | **String Art** (`3.0×` Ring) | **Tesselisk** (Amodal) | **Celmite** (BBox + Infection) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| <img src="Ramapillar.jpeg" width="140" alt="Ramapillar Original"/> | <img src="Ramapillar_gremlin.svg" width="140" alt="Ramapillar Gremlin SVG"/> | <img src="Ramapillar_canny.svg" width="140" alt="Ramapillar Canny SVG"/> | <img src="Ramapillar_blobs.svg" width="140" alt="Ramapillar Blobs SVG"/> | <img src="Ramapillar_stringart.svg" width="140" alt="Ramapillar String Art SVG"/> | <img src="Ramapillar_tesselisk.svg" width="140" alt="Ramapillar Tesselisk SVG"/> | <img src="Ramapillar_celmite.svg" width="140" alt="Ramapillar Celmite SVG"/> |
| `1024×1024` JPEG (`169.5 KB`) | **18 colors · 298 paths** (`160.8 KB`) | **119 Bezier strokes** (`69.7 KB`) | **218 Gaussian splats** (`85.7 KB`) | **1,200 color chords** (`84.6 KB`) | **55 colors · 213 paths** (`120.3 KB`) | **688 colors · 1,017 paths** (`401.7 KB`) |

---

## Engines

### 1. Gremlin (`--mode gremlin`, default)
Designed for crisp illustrations, stickers, logos, and cel-shaded art:
- **Edge-preserving denoising**: `pyrMeanShiftFiltering` + bilateral filtering scrubs JPEG compression artifacts without blurring ink lines.
- **Interior-weighted CIE Lab K-Means**: Fits cluster centers on low-gradient interiors (ignoring anti-aliased transition fringes) and merges perceptually close shades ($\Delta E$).
- **Watertight Painter's Order**: Separates dark ink outlines onto the top layer and tucks earlier fill regions 1 px underneath later layers (`later_mask`), eliminating hairline SVG seams.
- **Corner-preserving Cubic Beziers**: Upscales masks 2× with Gaussian smoothing, extracts outer + hole contours (`fill-rule="evenodd"`), preserves sharp corners (sparkles, kanji tips), and fits smooth curves via recursive Schneider least-squares cubic Beziers.

### 2. Canny (`--mode canny`)
Extracts clean vector lineart and sketch strokes:
- **Multi-channel Lab Canny**: Fuses luminance (`L*`) and chroma (`a*`, `b*`) edges so pastel details (like yellow/pink sparkles on white) aren't lost.
- **8-connected Stroke Chaining**: Walks thinned edges from endpoints/junctions into open and closed Bezier paths.
- **Styles**: `ink`, `colored`, `neon` (glow filter on dark canvas), and `blueprint`.

### 3. Gaussian Blobs (`--mode blobs`)
Painterly 2D Gaussian / ellipse splatting:
- Samples error-weighted regions, computes the **closed-form MSE-optimal RGB color** for each candidate splat, and refines `(cx, cy, rx, ry, angle, alpha)` via coordinate hill-climbing.
- Uses soft `<radialGradient>` falloff by default, or pass `--hard-blobs` for crisp geometric ellipses.

### 4. Low-Poly (`--mode lowpoly`)
Feature-guided Delaunay triangulation:
- Places vertices denser along high-gradient edges and samples triangle centroids for clean geometric mosaics (`--poly-points`, `--wireframe`).

### 5. Floodfill (`--mode floodfill`)
Edge-barrier flood-search segmentation:
- Grows color-coherent regions constrained by gradient edge barriers, separating thin dark outlines from filled regions before fitting cubic Beziers.

### 6. String Art (`--mode stringart`)
Computational Radon-style chord weaving:
- Places pins on a **3× diameter virtual ring** (`--string-ring-scale 3.0`) and clips chords to the inner `rect` or `circle` frame, eliminating rim clustering/haloing.
- Supports closed-form **Full Color** (`--string-color color`), **CMYK Threads** (`cmyk`), and **Mono Black** (`mono`).

### 7. Tesselisk (`--mode tesselisk`)
Zero-extra 5-stage amodal painter's-order vectorizer (see [docs/tesselisk/tesselisk.md](docs/tesselisk/tesselisk.md)):
- **Scale-aware conditioning & zero-shift hierarchy**: 3×3 median + Guided Rolling Guidance Filter + watershed basin merging by CIEDE2000.
- **Law–Kang depth ordering & amodal bridging**: Orders layers via convex-hull occlusion graphs, bridges split base shapes strictly inside upper occluder domains clamped to the foreground silhouette, and samples unwashed colors from the Euclidean distance-transform core.
- **Crack-edge contours & closed-loop residual QA**: Traces exact inter-pixel crack edges (zero 0.5 px shrinkage), renders a 3× sRGB buffer to extract missed thin highlights while rejecting anti-aliasing edge halos, and supports `--tesselisk-cutout` for disjoint fabrication exports.

### 8. Celmite (`--mode celmite`)
Three-phase consensus-grouped, pothole-sealed layered vectorizer (see [research/celmite_lab/README.md](research/celmite_lab/README.md)):
- **12-step consensus grouping**: Separates shallow gradient bands via local `R=3` neighborhood agreement, rescues broken lines, demotes linear-RGB AA border sleeves & single-parent JPEG crusts, and snaps outliers best-first with L-squished narrow merging (`l_weight=0.55`) and low-chroma dark-ink unification.
- **Acyclic BBox/Volume topological layering**: Orders tiles (`larger = lower`, prioritizing `is_thin` lines above bulky panels) via Kahn topological sort with zero same-layer touching seams and zero Penrose-stairs cycles.
- **Constrained Infection & cubic Beziers**: Recursively fills nested enclosed child holes solid on ancestor layers and grows lower tiles `2 px` strictly into adjacent higher tiles (clamped to `1 px` under thin outlines) before fitting sub-pixel cubic Beziers.

---

## Quickstart

### Install

```bash
# Lightweight base install (Traditional CV segmentation included, zero ML bloat)
uv sync
# or: pip install -e .

# Optional MobileSAM ONNX backend (~15 MB runtime + ~40 MB weights)
uv sync --extra segment

# Optional SegFormer-B2-Clothes ONNX backend (18-class body/clothes parser, ~110 MB weights)
uv sync --extra segformer

# Optional YOLOE -> MobileSAM backend (open-vocab text + auto-parts; pulls torch + ultralytics)
uv sync --extra yoloe

# Optional SAM 3 ONNX backend (text + point/box prompts; ~3.5 GB weights via CLI)
uv sync --extra sam3
python -m svgder --download-sam3

# Combine multiple extras (uv sync removes omitted extras):
uv sync --extra segment --extra sam3 --extra segformer --extra yoloe
```

*(Requires Python 3.11+ with `numpy`, `opencv-python`, `pillow`, `fastapi`, `uvicorn`, `python-multipart`.)*

### Optional Native Rust Sidecars

SVGder works out of the box with pure Python/NumPy, and automatically accelerates `stringart`, `blobs`, and cubic Bezier curve fitting (`gremlin`, `floodfill`, `canny`) when the zero-dependency Rust sidecars are built:

```bash
cargo build --release --manifest-path native/stringart-rs/Cargo.toml
cargo build --release --manifest-path native/blobs-rs/Cargo.toml
cargo build --release --manifest-path native/curves-rs/Cargo.toml
```

### CLI Usage

```bash
# Flagship Gremlin conversion
python -m svgder Ramapillar.jpeg -o Ramapillar.svg --mode gremlin

# Generate all eight built-in engines at once
python -m svgder Ramapillar.jpeg --mode all

# Celmite consensus-grouped & infection-sealed layer vectorization
python -m svgder Ramapillar.jpeg -o Ramapillar_celmite.svg --mode celmite

# Tesselisk amodal painter's-order vectorization (or --tesselisk-cutout for disjoint mosaic)
python -m svgder Ramapillar.jpeg -o Ramapillar_tesselisk.svg --mode tesselisk

# Canny lineart variants
python -m svgder Ramapillar.jpeg -o Ramapillar_neon.svg --mode canny --canny-style neon --stroke-width 2.2

# Geometric (hard) ellipse splats instead of soft Gaussian blur
python -m svgder Ramapillar.jpeg -o Ramapillar_geo.svg --mode blobs --blobs 320 --hard-blobs

# 3x virtual-ring String Art (color or CMYK circular crop)
python -m svgder Ramapillar.jpeg -o Ramapillar_stringart.svg --mode stringart --string-lines 1200 --string-color color
```

### Interactive SVGder Studio

Launch the local web UI with multi-image upload & **clipboard paste (`Ctrl+V`)**, aspect-ratio-aware canvas sizing, **Segment & Layer Studio** (`CV` default, optional `MobileSAM`, `SegFormer`, `YOLOE → MobileSAM`, & `SAM 3` backends, `Overlay` / `Blank BG` / `Cropped` / `Split` previews, `Auto-Segment`, Combined Mask or Per-Layer `<g>` & `.ZIP` export), **Auto-Tune**, **Benchmark All** across all 6 engines, **Mode Tradeoffs** table & **Radar** chart, and draggable split-screen **Raster vs. SVG** comparison:

```bash
python -m svgder --serve --port 8765
```

Then open `http://127.0.0.1:8765`.

---

## Tests

```bash
python -m tests.test_svgder
```
