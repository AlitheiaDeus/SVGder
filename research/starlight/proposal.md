# Breaking the 27 dB Flat-Fill Ceiling in Pure-Vector Image Vectorization

## Thesis Statement

Every current engine in the benchmark suite (`celmite.py`, `floodfill.py`, `gremlin.py`, `tesselisk.py`) is hitting an information-theoretic wall imposed by piecewise-constant color quantization, independent silhouette tracing, and open-loop region fitting. Pushing pure-vector fidelity on `Ramapillar.jpeg` (1024×1024, `fg_fraction = 0.492`) from ~10.05% FG Diff / 27.14 dB PSNR to under 5% FG Diff / above 32 dB PSNR within 200 to 250 elements and 150 KB requires replacing flat-fill tracing with a six-stage hybrid architecture, tentatively termed **Starlight** (*StrataGrad* pipeline). The core mechanism combines three principles drawn from 2024 to 2026 vector graphics research:

* **Affinity:** Segment regions by piecewise-linear and piecewise-radial color regression error rather than constant $\Delta E$ thresholds so smooth gradients remain intact single primitives.
* **Shading:** Approximate smooth 2D shading with universally supported SVG 1.1 `<linearGradient>` bases plus `<radialGradient>` lobes bounded inside shared `<clipPath>` masks.
* **Relaxation:** Jointly refine shared topological boundary curves and analytic gradient parameters through error-bounded differentiable forward relaxation inspired by CubicSplat.

## Error Budget

Converting the benchmark target into pixel-level residual limits clarifies how tightly constrained the optimization problem is.

### Foreground Concentration

For 8-bit RGB images, full-frame Peak Signal-to-Noise Ratio (PSNR) maps directly to Mean Squared Error (MSE) and Root Mean Squared Error (RMSE):

$$\text{PSNR} = 10 \log_{10}\!\left(\frac{255^2}{\text{MSE}_{\text{full}}}\right) \ge 32 \implies \text{MSE}_{\text{full}} \le \frac{65025}{10^{3.2}} \approx 41.03 \implies \text{RMSE}_{\text{full}} \le 6.41$$

Comparing that ceiling against Celmite's baseline of 27.14 dB full-frame PSNR (where $\text{MSE}_{\text{full}} \approx 125.63$ and $\text{RMSE}_{\text{full}} \approx 11.21$) reveals the foreground penalty. Because the uniform white backdrop of `Ramapillar.jpeg` covers roughly 50.8% of the frame with near-zero error, almost all squared error concentrates inside the 49.2% foreground:

$$\text{MSE}_{\text{FG}} \approx \frac{\text{MSE}_{\text{full}}}{0.492}$$

* **Celmite Baseline:** ~255.3 foreground MSE (~15.98 RMSE intensity levels per channel).
* **Full-Frame Target:** ~83.4 maximum foreground MSE (~9.13 RMSE intensity levels per channel).
* **Foreground-Only Target:** ~41.0 maximum foreground MSE (~6.41 RMSE intensity levels per channel if evaluated strictly over the foreground mask).

### Boundary Leakage

In `matrix.py`, `FG Diff %` is calculated via `_norm_mae_pct` as total absolute pixel error divided by total absolute deviation from the foreground mean color. On `Ramapillar.jpeg`, where foreground colors span dark plum ink up to cream highlights and saturated magenta, mean absolute deviation from the foreground mean likely sits around 40 to 55 intensity levels per channel. Under that approximate denominator, clearing 5% FG Diff implies keeping average foreground Mean Absolute Error (MAE) near **2.0 to 2.8 intensity levels per channel**.

High-contrast ink transitions along outlines jump roughly 150 to 180 intensity levels across 1 to 2 pixels and cover an estimated 4% to 8% of the foreground area. If curve fitting introduces even a 0.3 to 0.5 pixel normal displacement across those outlines, boundary error alone can contribute roughly 1.5 to 2.5 levels of foreground MAE. Neither pure gradient shading nor pure outline sharpening can pass the threshold alone; interior shading variance and sub-pixel edge displacement must both collapse simultaneously.

### Serialization Capacity

A 150 KB UTF-8 budget (153,600 bytes) across 200 to 250 elements allocates approximately **614 to 768 bytes per element**. Compact relative cubic paths (`c dx1 dy1 dx2 dy2 dx dy` rounded to 0.1 px) typically consume 180 to 400 bytes, while a 3-stop `<linearGradient>` or `<radialGradient>` using `gradientUnits="userSpaceOnUse"` consumes roughly 180 to 260 bytes. Note that element accounting differs depending on whether the benchmark counts only rendered geometry nodes (`<path>`, `<rect>`, `<circle>`) or includes `<defs>` children (`<linearGradient>`, `<radialGradient>`, `<stop>`, `<clipPath>`). Both totals need explicit tracking during compaction.

## Literature Synthesis

Recent literature partitions raster-to-vector synthesis into five paradigms, each excelling on one axis while failing on another.

| Paradigm | Representative | Year | Representation | Primary Strength | Key Limitation |
| --- | --- | --- | --- | --- | --- |
| Tracing | Potrace | 2003 | Optimal polygons and cubics | Fast exact bi-level outlines | Strictly black-and-white input only |
| Tracing | VTracer | 2020s | Stacked Lab-clustered paths | Fast color stacking without holes | Stair-steps smooth shading into path bloat |
| Patch Shading | Optimized Gradient Mesh | 2007 | Ferguson/Coons patches | Compact smooth color surfaces | Holes require surface cuts; poor browser support |
| PDE Shading | Diffusion Curves | 2008 | Two-sided Bezier boundaries | Natural blur and sharp edges | Requires runtime PDE solver; non-standard SVG |
| Differentiable | DiffVG | 2020 | Parametric SVG primitives | Exact boundary integral gradients | Very slow backward root solving (~530 to 900 ms/step) |
| Layer Optimization | LIVE | 2022 | Progressive closed Beziers | Human-editable compact topology | Flat fills; slow 500-iteration convergence |
| Mask-Seeded | SAMVG | 2024 | SAM regions plus DiffVG | Semantic region initialization | High compute; flat-fill quantization floor |
| Gradient Opt. | SGLIVE | 2024 | Radial gradients over LIVE | Smooth radial shading fills | Lacks linear/multi-stop hybrid clipping |
| Superpixel DL | SuperSVG | 2024 | Coarse-to-fine superpixels | Fast inference on complex images | Fixed neural inductive bias on sharp ink |
| Bayesian Layer | LIVBOC | 2025 | Adaptive-node Bezier loops | 3× to 5× faster than ML baselines | Flat residual layers without gradients |
| Semantic Layer | LIVSS | 2025 | SDS-simplified layered paths | High compactness (~73.8% VeC) | Diffusion simplification alters crisp art |
| Adaptive Param. | Adaptive Vectorization | 2025 | VTracer init plus geo loss | Self-intersection avoidance | Dynamic radial stops remain unsolved |
| Design Peeling | LayerD | 2025 | Unblended raster layer stack | Recovers flat graphic layers | Outputs rasters, not compact vector paths |
| MLLM Codegen | StarVector | 2025 | Autoregressive SVG tokens | Uses native rect/arrow primitives | Geared to icons/diagrams; low pixel PSNR |
| VLM Codegen | OmniSVG | 2025 | Qwen2.5-VL token stream | Generates anime-style XML SVGs | 17 to 26 GB VRAM; ~18 to 83 s per generation |
| Hybrid LLM | Chat2SVG | 2025 | LLM template plus SVG VAE | Semantic editability | Geared toward text-to-SVG synthesis |
| Splatting | Bezier Splatting | 2025 | Gaussian-sampled curves | Fast optimization; XML export | Millions of Gaussians for closed fills |
| Relaxation | CubicSplat | 2026 | $S$-segment polyline surrogate | 2+ dB over DiffVG; ~20 ms/step | Closed-fill colors are flat unless extended |
| Hybrid Stroke | Quad. Bezier Splatting | 2026 | ViT init plus open strokes | 220× faster than DiffVG | Open-stroke soup (5K to 6K primitives) |

### Classical Tracing

Potrace decomposes bi-level bitmaps into closed paths, builds minimal-segment optimal polygons, decides corners versus curves via `alphamax` (default 1.0; smooth-only above 4/3), and merges same-convexity Bezier pairs via `opttolerance`. Its fundamental limitation on shaded illustration is upstream color quantization: because Potrace only ingests black-and-white bitmaps, multi-color stacking creates hairline seams. VTracer improves speed and stacking via direct Lab color clustering without cutting holes, yet still partitions gradients into discrete iso-color slabs.

Smooth mathematical alternatives exist outside standard SVG 1.1. Sun et al. (2007) formalized gradient meshes using Ferguson patches (extended by Lai et al. to handle holes via duplicated grid lines). Orzan et al. (2008) introduced diffusion curves, storing two-sided colors along Bezier boundaries and reconstructing images via PDE diffusion, later extended into hierarchical Laplacian-domain formulations. Neither format renders natively across standard lightweight SVG engines (`resvg`, CairoSVG, browser SVG 1.1 pipelines), forcing any portable pure-vector methodology onto `<linearGradient>`, `<radialGradient>`, and `<clipPath>`.

### Differentiable Rasterization

DiffVG (Li et al., ACM TOG 2020) solved differentiation across discontinuous vector boundaries by combining Monte Carlo interior pixel integration with Reynolds transport line integrals along region contours. Per the published errata, the boundary gradient term integrates normal boundary velocity weighted by the color jump across the edge:

$$\int_{\partial A_i(\Theta)} \left(\nabla_{\Theta} p \cdot n\right) g(p(t)) \, dp(t) \approx \frac{1}{N} \sum_{j} \left(\nabla_{\Theta} p_j \cdot n_j\right) \left(g(p_j + \epsilon n_j) - g(p_j - \epsilon n_j)\right) \frac{P(p_j \mid c)}{P(c)}$$

While exact in expectation, DiffVG incurs severe compute overhead from iterative closest-point root solving and edge sampling, requiring roughly 533.5 ms per forward-backward step on 2,048 closed curves at 2040×1344 and 190.6 ms forward plus 902.3 ms backward on 2K quadratic curves.

Bezier Splatting (2025) sidestepped root finding by converting curves into dense Gaussian primitives (reaching 5.38M Gaussians for 2K closed fills). **CubicSplat** (August 2026) resolved both drawbacks through error-bounded forward relaxation: approximating each Bezier primitive $\mathcal{B}_p$ with a uniform $S$-segment polyline surrogate $\Pi_S(\mathcal{B}_p)$, computing exact closed-form point-to-segment distances $\delta_p$, applying a monotone anti-aliasing kernel $\phi(\delta_p / \tau_p)$ across transition width $\tau_p$, and compositing front-to-back with transmittance $T_{p-1}(x)$. On 1024×1024 benchmarks with closed fills, CubicSplat ($S=12$) reached 29.66 dB PSNR / 0.786 SSIM versus DiffVG (26.66 dB / 0.719) and Bezier Splatting (26.91 dB / 0.708), running in 19.64 ms per closed step versus 38.68 ms (Bezier Splatting) and 533.5 ms (DiffVG). Equally useful is its zero-overhead renderer-derived primitive importance score:

$$w_p \propto \sum_{x} T_{p-1}(x)\,\alpha_p(x)$$

Quadratic Bezier Splatting (November 2026) extended the analytic distance concept to open brushstrokes with a 28M-parameter ViT-small initializer, hitting 28.52 dB PSNR on DIV2K (600×600, 5K strokes) and 32.65 dB on Gallery (600×800, 6K strokes) at a 220.3× speedup over DiffVG. That demonstrates high-PSNR painterly vectorization is fast on GPU, though open-stroke counts (5,000 to 6,000) violate a 250-element graphic-design budget.

### Layer Decomposition

Research between 2022 and 2025 converged on initializing optimization with clean geometry rather than random soup. LIVE added closed paths progressively to capture macro shapes before micro details. SAMVG seeded layers from Segment Anything masks. LIVBOC replaced fixed-point loops with adaptive control-point contours from thresholded residual maps, dropping convergence from ~500 iterations to ~100. LIVSS introduced semantic simplification sequences and overlap losses to enforce high compactness (~73.8% VeC). LayerD (2025) demonstrated iterative top-layer matting, unblending, and inpainting for graphic designs, proving that unoccluded amodal completion unlocks cleaner stacking. Finally, CVPR 2025's Adaptive Parameterization paper added explicit geometric penalty terms blocking self-intersecting handles, reversed handle directions, and obtuse corner artifacts during differentiable refinement.

### Gradient Modeling

SGLIVE (arXiv:2408.15741, August 2024) established that injecting radial gradient fills into a segmentation-guided LIVE pipeline breaks flat-fill quantization without exploding primitive counts. However, CVPR 2025's Adaptive Parameterization authors explicitly cited dynamic selection of radial gradients and stop-color counts as an unresolved problem. No published open pipeline unifies planar shared-edge topology, linear-plus-radial clipped multi-stop SVG 1.1 fitting, and CubicSplat-style forward relaxation under a byte-penalized objective.

### Generative Models

Vision-Language SVG generators such as StarVector (CVPR 2025), OmniSVG (NeurIPS 2025), and Chat2SVG (2025) excel at producing semantic primitive markup from text or clean logos. For exact pixel-fidelity raster-to-SVG reconstruction, however, autoregressive token generation carries three disqualifying liabilities:

* **Precision:** Discrete XML token decoding struggles to place curved control points and color stops to sub-pixel accuracy without downstream optimization.
* **Memory:** OmniSVG 1.1 4B requires roughly 17 GB VRAM (26 GB for 8B) and 18 to 83 seconds per output for 1,024 to 4,096 tokens, placing it beyond standard 6 to 8 GB consumer laptop GPUs.
* **Generalization:** Training distributions such as SVG-Stack and MMSVG-2M skew toward icons, diagrams, and clean vector anime rather than noisy JPEG photography or continuous painterly brush textures.

Foundation models belong strictly as optional zero-shot segmentation or semantic priors (if desired), not as the SVG coordinate emitter.

## Forensic Audit

Inspecting the uploaded source code isolates exact algorithmic causes behind the ~10% FG Diff / 24 to 27 dB ceiling across all four engines.

### Celmite

`celmite.py` uses pole-weighted Lab consensus grouping (`tight_thresh = 1.8`, radius 5, agreement ≥ 8), rough-region rescan, rescue bridging, linear-RGB anti-aliasing sleeve demotion, priority propagation, L-squished narrow merging (`l_weight = 0.55`), and acyclic BBox/volume layering with `infect_px = 2` constrained seam infection. That design yields top baseline fidelity (27.14 dB) because `tight_thresh = 1.8` tracks subtle shading steps closely, yet it causes 1,018-element bloat by slicing every smooth gradient ramp (ram horns, ribbon, belly, lower shell of `Ramapillar.jpeg`) into dozens of iso-luminance flat ribbons. Pure-Python loops inside Step 3's Union-Find sort and Step 10's `heapq` propagation also create avoidable CPU drag.

### Floodfill

`floodfill.py` runs `cv2.bilateralFilter`, Scharr luminance edge barriers, `FLOODFILL_FIXED_RANGE` seeding in ascending edge order, 24-pass fringe absorption, largest-to-smallest painter stacking, hole block-out (≥ 0.85 coverage), and 1 px `later_mask` dilation. It earns #1 Pareto (203 elements, 10.11% FG Diff) because fixed-range tolerance `18.0` naturally absorbs noise without shattering gradients into thousands of slices. Three flaws cap its fidelity:

* **Luminance Blindness:** `edge_mag` runs strictly on Lab channel `L`, missing isoluminant chromatic edges where hue shifts cleanly at near-constant brightness (such as blush-to-skin or lilac-to-sky-blue transitions).
* **Fringe Metric:** `_absorb_unclaimed_pixels` assigns boundary pixels using Euclidean RGB distance rather than perceptual Lab or OKLab distance.
* **Fixed-Range Quantization:** Comparing pixels to a single seed freezes every curved gradient into a flat median color.

### Gremlin

`gremlin.py` applies pyramid mean-shift plus bilateral smoothing, interior-weighted Lab K-Means (65th-percentile `L` gradient cutoff), Euclidean $\Delta E_{76}$ merging, global ink separation (`L < 32`, `median_l - L > 22`), and 3-iteration elliptical dilation tucking. Global K-Means merges distinct pastel shades across disconnected components (unifying separate horn, ribbon, and flower tints), Euclidean $\Delta E_{76}$ distorts chromatic spacing relative to CIEDE2000 or OKLab, and 3-pixel dilation risks leaking rounded caps around tight acute corners behind narrow outlines.

### Tesselisk

`tesselisk.py` carries the cleanest topological foundation of the four engines (O(N) Rolling Guidance Filter, OKLab zero-shift watershed, CIEDE2000 RAG merging, Law-Kang convex-hull depth ordering, amodal occlusion bridging, crack-edge tracing, and linear-blend AA halo rejection). Its lower baseline PSNR (23.94 dB) stems from four identifiable implementation choices rather than flawed theory:

* **Color Bias:** `_sample_dt_core_color` takes median RGB strictly inside `dist >= 0.75 * d_max`; on gradient regions, the deepest core deviates far from the MSE-optimal area average.
* **Palette Snapping:** `_snap_component_palette(snap_delta_e = merge_delta_e * 0.75)` forces neighboring tonal bands onto one anchor color, amplifying gradient step errors.
* **RGF Suppression:** Rolling Guidance (`eps = 0.0025`) suppresses faint 1 to 3 px glints, sparkles, and soft shading transitions prior to watershed seeding.
* **QA Gating:** Although Stage 4 uses an `ss = 2` sRGB rasterizer with `cv2.LINE_8`, its `residual_delta_e = 8.5` floor ignores broad 3 to 8 $\Delta E_{00}$ gradient errors, while the `err_after >= err_before * 0.96` and Laplacian chatter checks reject tonal patches that would improve PSNR.

### Shared Infrastructure

Two shared utilities restrict every engine simultaneously:

* **`curves.py`:** Fixed-window corner detection (`window_px = 4.5`, `angle_threshold_deg = 42.0`) rounds acute micro-tips (sparkles, petal notches) or splits smooth high-curvature bends inconsistently, and independent contour fitting duplicates shared borders between adjacent shapes, guaranteeing slight curve divergence and requiring dilation hacks. Calling the external `curves-rs` binary also lacks Python parity guarantees when missing.
* **`matrix.py`:** `rasterize_svg_for_eval` only handles flat `#rrggbb` fills/strokes on uppercase `M/L/C/Z` commands and basic primitives, completely ignoring `<defs>`, `<linearGradient>`, `<radialGradient>`, `<clipPath>`, `url(#...)`, `opacity`, `stop-opacity`, relative commands, and arc/quadratic tokens. It also renders with `cv2.LINE_8` inside `ss = 2` and omits PSNR, SSIM, and CIEDE2000 reporting.

## Starlight (StrataGrad) Architecture

Starlight decouples **geometric topology**, **parametric shading**, and **differentiable sub-pixel alignment** while keeping pure SVG 1.1 portability (zero `<image>`, zero `<feGaussianBlur>`, zero `<meshgradient>`).

```text
[ Input Raster (1024x1024 sRGB) ]
                |
                v
+---------------------------------------------------+
| Stage 0: Perceptual Conditioning                  |
| Linear-sRGB + OKLab working buffers               |
| Edge tensor (color Di Zenzo + Hessian ridge map)  |
| Sub-pixel silhouette lock & JPEG deringing        |
+-------------------------+-------------------------+
                          |
                          v
+---------------------------------------------------+
| Stage 1: Gradient-Invariant Region Discovery      |
| Seeded superpixel / watershed over-segmentation   |
| Affine & radial-residual RAG merging (MDL/BIC)    |
+-------------------------+-------------------------+
                          |
                          v
+---------------------------------------------------+
| Stage 2: Planar Half-Edge Topology                |
| Shared-arc graph (fit every border exactly once)  |
| Ink ridge layer + Law-Kang occlusion completion   |
+-------------------------+-------------------------+
                          |
                          v
+---------------------------------------------------+
| Stage 3: Analytic Gradient Synthesis              |
| BIC selection per region:                         |
|   Flat | linearGradient | radialGradient          |
|   Clipped base + 1..2 radial overlay lobes        |
+-------------------------+-------------------------+
                          |
                          v
+---------------------------------------------------+
| Stage 4: Error-Bounded Forward Relaxation         |
| Polyline-surrogate rasterizer (CubicSplat style)  |
| Inline differentiable linear/radial shaders       |
| Joint opt: shared-arc CPs, stops, focal points    |
+-------------------------+-------------------------+
                          |
                          v
+---------------------------------------------------+
| Stage 5: Adaptive Residual Injection              |
| Greedy gain/byte loop: extra stop | clipped lobe  |
|   | missing micro-path | region split             |
| Quantization, arc deduplication, SVG 1.1 export   |
+---------------------------------------------------+
```

### Stage 0: Conditioning

Convert input sRGB into both **linear-sRGB** (for physically valid alpha blending and MSE alignment) and **OKLab** (for perceptually uniform luminance/chroma gradients). Instead of destructive median or aggressive Rolling Guidance smoothing, apply a gentle bilateral or guided filter strictly to interior low-gradient pixels ($g < g_{\text{med}}$) to suppress 8×8 JPEG DCT blocking without eroding 1 to 2 px sparkles or ink tips.

Replace Floodfill's luminance-only Scharr edge detector with a **Di Zenzo multichannel structure tensor** computed across all three OKLab channels $(L, a, b)$:

$$J(x,y) = \sum_{c \in \{L, a, b\}} \begin{pmatrix} (\partial_x c)^2 & \partial_x c\,\partial_y c \\ \partial_x c\,\partial_y c & (\partial_y c)^2 \end{pmatrix}, \qquad E(x,y) = \sqrt{\lambda_{\max}(J(x,y))}$$

The dominant eigenvalue $\lambda_{\max}(J)$ catches isoluminant chromatic boundaries (blush, lilac-blue ribbons) just as cleanly as dark ink outlines. Simultaneously compute the multiscale Hessian tubularity response to flag thin continuous ink strokes separately from broad filled regions.

### Stage 1: Decomposition

This stage fixes Celmite's 1,018-element gradient shattering. Over-segment the interior inside the silhouette lock using zero-shift OKLab watershed (or SLIC/ERS superpixels if faster) into roughly 600 to 1,500 atomic micro-basins respecting the Di Zenzo edge barrier $E(x,y)$.

Instead of merging adjacent basins $(u, v)$ by constant color distance $\|\bar{c}_u - \bar{c}_v\|$, evaluate **joint linear-gradient fit residual** in RGB/OKLab. For any basin $u$, maintain sufficient statistics up to second spatial moments ($\sum 1, \sum x, \sum y, \sum x^2, \sum xy, \sum y^2, \sum c, \sum xc, \sum yc, \sum c^2$). Merging two basins updates those exact moments in $O(1)$ time, enabling closed-form evaluation of the affine plane fit $c(x,y) = \beta_0 + \beta_x x + \beta_y y$ across $u \cup v$.

Define the merge cost as the increase in Residual Sum of Squares (RSS) across the union relative to a split BIC penalty:

$$\Delta\text{RSS}(u, v) = \text{RSS}_{\text{affine}}(u \cup v) - \left(\text{RSS}_{\text{affine}}(u) + \text{RSS}_{\text{affine}}(v)\right)$$

Two adjacent shades along a smooth sky, horn, or ribbon ramp exhibit $\Delta\text{RSS}(u, v) \approx 0$ and fuse immediately into one clean vector region, while pixels crossing a genuine color step or ink line exhibit huge $\Delta\text{RSS}$ and stay strictly separated. Optionally gate merges across strong Di Zenzo edge ridges (where mean barrier strength along the shared boundary exceeds a threshold) so soft gradients never bleed over ink strokes.

### Stage 2: Topology

Independent closed-mask contour fitting forces every border to be traced twice, creating hairline cracks or over-dilated leaks. Instead, extract the **planar Region Adjacency Arc Graph** directly on the dual pixel-corner lattice $(W+1) \times (H+1)$:

1. **Junction Extraction:** Identify every lattice vertex where 3 or more region labels meet (degree ≥ 3).
2. **Arc Decomposition:** Trace maximal inter-pixel chains between junction vertices; each chain separates exactly one left region $L$ and one right region $R$.
3. **Single-Pass Fitting:** Run corner detection (scale-adaptive turning angle proportional to local arc length rather than fixed `4.5 px`) and Schneider cubic Bezier fitting once per arc, locking endpoints at exact shared junction coordinates.
4. **Loop Assembly:** Construct each region's SVG `<path>` by concatenating its bounding arcs in consistent winding order (reversing shared arcs for the neighboring region).

Because neighbors reference literally identical cubic segments, adjacent regions remain mathematically watertight with zero gaps at any zoom factor. Combine this with three layering operations:

* **Ink Separation:** Classify regions as ink strokes by combining dark lightness, low-to-moderate chroma, and high perimeter-squared-to-area / medial-radius ratio (preventing dark shaded fills from falsely migrating above highlights).
* **Amodal Ordering:** Reuse Tesselisk's Law-Kang convex-hull depth graph ($V(i,j) = \vert{}\text{Conv}(i) \oplus \text{Conv}(j)\vert{}$) to determine front-to-back stacking and complete occluded base regions behind thin ink lines and decorative sparkles (LayerD-style background completion).
* **Z-Order Compaction:** Any region whose occluded portion lies strictly underneath an opaque ink stroke requires no sub-pixel fit under that stroke, letting Stage 4 allocate all optimization energy to visible boundaries.

### Stage 3: Gradient Fitting

For each region $\Omega_i$ containing interior pixels $p = (x,y)$ with linear-sRGB or sRGB color $I(p) \in [0, 1]^3$, run hierarchical **Model Selection via Bayesian Information Criterion (BIC)** in pixel-coordinate space (`gradientUnits="userSpaceOnUse"`):

* **Model 0 (Flat):** Optimal area-mean RGB $c_0 = \frac{1}{\vert{}\Omega_i\vert{}}\sum_{p \in \Omega_i} I(p)$ (strictly MSE-optimal, fixing Tesselisk's DT-core median bias). Cost: 1 element, ~180 to 300 bytes.
* **Model 1 (Linear):** Solve ridge-regularized multivariate linear regression $I(x,y) \approx \beta_0 + \beta_x x + \beta_y y$ where $\beta_x, \beta_y \in \mathbb{R}^3$. Extract the dominant spatial variation axis $\hat{u}$ as the top singular vector of the $2 \times 3$ gradient matrix $G = [\beta_x, \beta_y]^T$. Project all pixels $p \in \Omega_i$ onto scalar coordinate $t(p) = \frac{(p - p_{\min}) \cdot \hat{u}}{L_{\text{proj}}} \in [0, 1]$. Bin $I(t)$ into weighted quantiles along $t$, then fit a piecewise-linear spline with $K \in \{2, 3, 4, 5\}$ stop knots via 1D dynamic programming or greedy knot insertion. Cost: 1 `<linearGradient>` + $K$ stops (~200 to 320 bytes; zero extra `<path>` elements).
* **Model 2 (Radial):** Fit an off-center spherical/elliptical radial profile modeling blush cheeks, dome highlights, and curved shading:

$$t(p) = \text{clip}\!\left(\frac{\|p - f\|_2}{r},\, 0,\, 1\right) \quad \text{or exact SVG focal ray distance with } f=(f_x, f_y),\, c=(c_x, c_y)$$

Initialize center $c$ at the luminance extremum (highlight/shadow peak) and radius $r$ at the region's bounding-box semi-diagonal, then optimize $(c_x, c_y, r, f_x, f_y)$ and stop colors via bounded Levenberg-Marquardt or L-BFGS.

* **Model 3 (Clipped Composite):** Approximates Coons/Ferguson patches cleanly in universal SVG 1.1! Keep the best `<linearGradient>` (or `<radialGradient>`) as base fill inside a `<g clip-path="url(#clip-i)">`, then inspect residual $R_i(p) = I(p) - \hat{I}_{\text{base}}(p)$. Where $\vert{}R_i(p)\vert{}$ clusters in a localized Gaussian-like lobe (e.g., rim light along the ram horn, soft belly shadow, blush core), fit a translucent `<radialGradient>` overlay with peak color matching the residual center and `stop-opacity` decaying monotonically from $\alpha_0$ at $t=0$ to $0$ at $t=1$. Placing 1 to 2 clipped radial lobes produces genuine non-separable 2D curved shading while keeping a clean artist-editable mask.

**Color Interpolation Rule:** SVG 1.1 renderers default to `color-interpolation="sRGB"` on gradients. Optimizing stop colors directly against sRGB interpolation (rather than converting to linear-sRGB without setting the attribute) guarantees cross-browser parity between Chrome, Firefox, Safari, Inkscape, CairoSVG, and `resvg`, while still computing perceptual evaluation metrics properly.

### Stage 4: Relaxation

Once Stages 0 through 3 emit an initial structured SVG, convert it into a **static differentiable computation graph** modeled directly after CubicSplat, extended with analytic native gradient evaluation:

1. **Shared-Arc Forward Surrogate:** Sample each unique shared cubic arc $\mathcal{B}_e(\theta_{\text{arc}})$ uniformly into an $S$-segment polyline ($S = 10$ to $16$). Every closed region queries its signed distance $\delta_p(x)$ directly from its constituent arcs' segments in closed form (winding rule for inside/outside, no iterative root solving). Moving a shared control point moves both adjacent regions simultaneously, keeping zero seams throughout optimization.
2. **Smooth Coverage Kernel:** Map signed distance $\delta_p(x)$ to anti-aliased opacity via $\alpha_p(x) = \phi(\delta_p(x) / \tau_p)$ (e.g., sigmoid or smoothstep transition band $\tau_p$ annealed from ~1.5 px down to ~0.45 px, matching true raster prefiltering).
3. **Inline Analytic Shaders:** Unlike flat-color CubicSplat, evaluate each region's native gradient function $C_p(x; \theta_{\text{grad}})$ directly at every pixel inside the bounding box:
   * For linear gradients, compute $t(x) = \text{clip}\!\left(\frac{(x - p_1) \cdot (p_2 - p_1)}{\Vert{}p_2 - p_1\Vert{}^2}, 0, 1\right)$ and piecewise-linearly interpolate stop colors (straightforwardly differentiable via `torch.clamp` / piecewise weighting).
   * For radial gradients, solve the exact SVG quadratic focal-ray parameter $t(x)$ (or concentric center-focus fallback when $f \approx c$) and interpolate stops smoothly.
4. **Front-to-Front Alpha Compositing:** Composite opaque base shapes, clipped translucent radial lobes, and top ink layers via exact differentiable Porter-Duff over blending. Optimize parameters $\Theta = (\theta_{\text{arc}}, \theta_{\text{junc}}, \theta_{\text{grad}}, \theta_{\text{stop}}, \theta_{\text{alpha}})$ with AdamW (cosine LR schedule, 150 to 300 iterations).
5. **CPU Fallback:** On machines without PyTorch/CUDA, run alternating block optimization: SciPy `least_squares` on gradient endpoints and stop colors (exact analytical Jacobian), followed by 1D normal-direction edge snapping along sampled boundary points against the target's sub-pixel luminance profile.

Compute projection: on a consumer GPU (6 GB VRAM), evaluating ~220 closed regions plus ~60 gradient lobes at 1024×1024 with bounding-box tile culling (just like CubicSplat's 19.64 ms closed-curve step for 2,048 shapes) should complete 200 to 300 iterations well under 15 to 25 seconds.

### Stage 5: Compaction

After initial convergence, evaluate the pixel-wise residual error map $E(x,y) = \|I^*(x,y) - \hat{I}(x,y)\|_2^2$ weighted by foreground mask and down-weighted near single-pixel JPEG ringing. Execute a greedy **rate-distortion injection loop** maximizing $\Delta \text{MSE}_{\text{gain}} / \Delta \text{bytes}$:

* **Stop Addition:** Test splitting the highest-error interval of an existing gradient by adding 1 stop (~45 bytes, 0 new path elements). Always evaluate this first because it costs zero element budget.
* **Clipped Lobe:** Inside the highest-residual existing region, insert a translucent radial lobe reusing its `<clipPath>` (~220 bytes, 1 primitive).
* **Micro-Detail Injection:** Extract connected residual blobs whose area ≥ 6 px and peak $\Delta E_{00}$ exceeds threshold (capturing missed highlights, sparkles, petal dots, and tiny notches), fitting crack-edge cubic loops.
* **Region Split:** Only if a region retains non-localized structured error (e.g., an S-curve ribbon bend where linear + 2 radial lobes fail), split along the residual's maximum gradient ridge and assign each half its own gradient.

Follow injection with post-optimization pruning: drop any lobe whose CubicSplat transmittance-weighted importance $w_p = \sum_x T_{p-1}(x)\alpha_p(x)$ or MSE contribution falls below threshold, merge redundant nearly-collinear stops ($\Delta E_{00} < 1.2$), snap coordinates to 0.1 px relative commands, deduplicate identical hex/gradient `<defs>`, and emit clean grouped layers (`layer-base`, `layer-overlays`, `layer-ink`, `layer-details`).

## Loss Formulation

The optimization objective combines exact metric fidelity, perceptual smoothness, boundary sharpness, and geometric validity:

$$\mathcal{L}(\Theta) = \mathcal{L}_{\text{MSE}} + \lambda_1 \mathcal{L}_{\text{MAE}}^{\text{FG}} + \lambda_2 \mathcal{L}_{\text{OKLab}} + \lambda_3 \mathcal{L}_{\text{edge}} + \lambda_4 \mathcal{L}_{\text{geo}} + \lambda_5 \mathcal{L}_{\text{stop}}$$

* **$\mathcal{L}_{\text{MSE}}$:** Directly drives PSNR upward beyond 32 dB.
* **$\mathcal{L}_{\text{MAE}}^{\text{FG}}$:** Foreground-masked $L_1$ loss directly minimizing `FG Diff %` as measured by `matrix.py`.
* **$\mathcal{L}_{\text{OKLab}}$:** Perceptual color-space residual preventing muddy green/gray shifts in pastel skin and lilac gradients.
* **$\mathcal{L}_{\text{edge}}$:** Sobel/Scharr gradient alignment loss keeping ink boundaries razor sharp rather than blurring edges to minimize $L_2$.
* **$\mathcal{L}_{\text{geo}}$:** Curve regularity penalty combining adaptive curvature smoothness, handle-length clamping (preventing loops/cusps), and CVPR 2025's self-intersection and obtuse-angle orientation constraints.
* **$\mathcal{L}_{\text{stop}}$:** Weak monotonicity/spacing regularizer preventing two gradient stop offsets $t_k, t_{k+1}$ from collapsing onto a hard aliased step unless target luminance jumps sharply.

## Domain Adaptation

The exact same Starlight engine adapts cleanly across all three benchmark regimes without image-specific hardcoding.

### Ramapillar.jpeg

`Ramapillar.jpeg` blends crisp cel-art ink contours, solid glyph geometry (`真`), flat blush/petal fills, and smooth cylindrical or longitudinal gradients across the ram horns, spiral ribbon, body dome, and segmented tail. An approximate, well-budgeted Starlight decomposition allocates roughly 160 to 230 geometry primitives:

* **Kanji `真`:** ~10 to 14 flat or 2-stop linear primitives (clean straight/rounded caps via corner snapping).
* **Main Character Fills:** ~20 to 30 base regions (head dome, torso, tail lobes, horns, ribbon segments) using linear or radial gradients.
* **Clipped Shading Lobes:** ~25 to 45 translucent `<radialGradient>` overlays inside `<clipPath>` groups modeling horn striations, ribbon cross-sheen, cheek blush, and forehead speculars.
* **Ink Outlines:** ~30 to 45 dark plum-maroon unified paths sitting cleanly above fills.
* **Accents:** ~55 to 95 small paths (cherry blossoms, falling petals, 4-point sparkles, yellow/lavender dots, floating confetti) initialized via Stage 5 residual injection so tiny glints never disappear.

Estimated outcome (unverified until executed locally): cutting interior gradient error by 60% to 80% while tightening shared ink edges via CubicSplat relaxation plausibly pushes `Ramapillar.jpeg` into roughly **3.5% to 5.5% FG Diff** and **31 to 35 dB PSNR** within ~110 to 145 KB. Clearing the strict `<5% FG Diff` and `>32 dB PSNR` targets simultaneously will likely depend most heavily on Stage 4's sub-pixel edge alignment along the thick ink outlines and the exact element-counting definition for `<defs>` gradients versus rendered shapes.

### gradient-color-set.jpg

This image contains 16 rounded pill capsules filled with clean vertical multi-stop linear gradients plus crisp thin sans-serif header text on a flat off-white background.

* **Affinity Win:** Stage 1's affine-residual RAG merges every pixel inside each capsule immediately into a single region because $\Delta\text{RSS}_{\text{affine}} \approx 0$ across the smooth ramp.
* **Primitive Fit:** Stage 3 fits a vertical `<linearGradient>` (2 to 3 stops) per capsule with near-zero MSE and zero banding.
* **Typography:** High-contrast header letters isolate cleanly into ~22 compact flat glyph paths (or compound letterform groups).
* **Projected Scale:** ~38 to 45 total geometry primitives (~15 to 25 KB), likely exceeding **36 to 40+ dB PSNR** and dropping below **2% Diff**.

### Canvas Scenery Painting.jpg

This painting contains smooth atmospheric sky and mountain haze gradients, softly blended lake reflections, and high-frequency stippled brushwork across autumn tree foliage, pine needles, and rocky shore grass.

Under a hard 200 to 250 pure-vector element ceiling (no `<feGaussianBlur>`, no embedded rasters), **Nyquist bandwidth imposes an honest theoretical limit**:

* **Macro Layers (~30 to 50 elements):** Sky haze, two distant mountain ridges, lake reflection bands, tree trunk/branches, and shoreline ground planes compress cleanly via multi-stop linear and radial gradients.
* **Foliage Ceiling:** Thousands of tiny translucent leaves and brush dabs carry broadband spatial energy. Spending the remaining ~180 to 200 elements on foliage clusters produces a crisp, stylized painterly poster (faithful macro color and composition, visually clean when scaled), likely landing around **22 to 26 dB PSNR** rather than >32 dB.
* **Scalable Escape Hatch:** As Quadratic Bezier Splatting (November 2026) demonstrates, faithful pixel PSNR (~28 to 32+ dB) on painterly scenery demands roughly 5,000 to 6,000 open brushstrokes. Starlight can support an explicit **Texture Tier** (optional higher budget: 1,500 to 5,000 compact quadratic strokes restricted to Stage 5 high-frequency variance masks) whenever a user prioritizes photographic fidelity on paintings over the 250-element cap.

## Evaluator Specification

Testing any native-gradient vectorization engine requires upgrading `matrix.py` before running experiments:

* **Renderer Swap:** Replace `rasterize_svg_for_eval` with a spec-compliant analytical SVG 1.1 rasterizer (`resvg-py` preferred for speed and strict spec fidelity; fallback CairoSVG or headless Chromium Playwright snapshot). Pure-OpenCV parsing breaks on `<linearGradient>`, `<radialGradient>`, `<clipPath>`, `stop-opacity`, relative commands, and anti-aliasing accuracy.
* **Metrics Expansion:** Keep existing `FG Diff %` and `Full Diff %` (`_norm_mae_pct`) for apples-to-apples continuity against legacy baselines, and add `FG PSNR (dB)`, `Full PSNR (dB)`, `SSIM`, `ΔE00 mean / p95`, rendered geometry count, total DOM node count (including `<defs>`), and UTF-8 byte size (raw + gzipped `.svgz`).
* **Diagnostic Maps:** Export three visual artifacts per sweep winner: absolute error heatmap (`|O - R|` stretched 8×), boundary-vs-interior MSE split ratio, and top-10 worst 64×64 residual crops. Without separating boundary MSE from interior MSE, tuning becomes blind guesswork.

## Failure Modes

Anticipating core failure vectors prevents wasting optimization cycles during implementation:

* **Gradient Degeneracy:** On curved U-shaped ribbons (like the left loop in `Ramapillar.jpeg`), a single straight linear axis sweeps diagonally across opposing bends, creating cross-band color error. *Mitigation:* Detect curved medial axes (skeleton curvature > threshold) or allow Stage 5 to bisect curved bands into 2 to 3 piecewise-linear segments joining seamlessly at shared planar arcs.
* **Color Space Discrepancy:** Optimizing stop colors in linear-sRGB while omitting `color-interpolation="linearRGB"` (or vice versa across renderers with inconsistent support) causes visibly dull muddy midtones (e.g., pink-to-cyan turning gray). *Mitigation:* Optimize directly under sRGB interpolation for universal renderer parity, inserting intermediate midpoint stops when perceptual hue travel exceeds $\Delta H > 45^\circ$.
* **Stop-Opacity Premultiplication:** Renderers differ slightly on premultiplied versus straight-alpha interpolation when fading from bright RGB (`stop-opacity="1"`) to `#000000` (`stop-opacity="0"`). *Mitigation:* Always repeat the peak stop's RGB hex on the transparent `stop-opacity="0"` stop to prevent dark mud halos everywhere.
* **Topological Tangle:** Unconstrained Adam steps on cubic control points can fold a shared arc over itself, breaking winding rules and producing inverted holes. *Mitigation:* Enforce adaptive step-size clipping, positive-Jacobian/non-intersection regularization, and polyline-segment cross-product checks with rollback when self-intersection occurs.
* **Small-Element Overhead:** Emitting 100 individual `<clipPath>` wrappers blows the byte budget even when geometry is tiny. *Mitigation:* Only generate `<clipPath>` defs for regions carrying translucent overlay lobes (typically ~15 to 30 regions per illustration), never for flat or single-gradient shapes.

## Implementation Roadmap

Four incremental sprints slot directly into the existing `svgder` module layout:

1. **Sprint 1 (Harness):** Upgrade `matrix.py` with `resvg-py`/Chromium rendering, PSNR/SSIM/$\Delta E_{00}$ metrics, DOM vs shape counts, and boundary-vs-interior MSE diagnostics. Re-benchmark `celmite.py`, `floodfill.py`, `gremlin.py`, and `tesselisk.py` to establish verified ground-truth numbers across all three images.
2. **Sprint 2 (Analytic Core):** Build CPU-only `starlight.py` implementing Stages 0 through 3 (Di Zenzo edges, affine-RSS moment RAG, planar shared-arc builder, BIC linear/radial/clipped-lobe fitting) with SciPy least-squares stop fitting. Target gate: beat Floodfill's 203-elem Pareto point by **≥ 2.5 to 4.0 dB PSNR** and drop `gradient-color-set.jpg` cleanly below 2% Diff with ≤ 50 elements.
3. **Sprint 3 (Differentiable Kernel):** Add optional PyTorch/CUDA Stage 4 module implementing CubicSplat-style $S$-segment shared-arc forward relaxation with inline linear/radial gradient shaders and annealed $\tau_p$, plus Stage 5 rate-distortion injection/pruning. Target gate: **<5% FG Diff, >32 dB PSNR, ≤ 250 elements, ≤ 150 KB** on `Ramapillar.jpeg` in <30 s.
4. **Sprint 4 (Generalization):** Validate across curved-ribbon edge cases, optimize relative-path formatting and `<defs>` compaction, and expose an optional high-budget open-stroke Texture Tier for painterly assets like `Canvas Scenery Painting.jpg`.
