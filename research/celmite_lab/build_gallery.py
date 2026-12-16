"""Generate all 10 full-resolution (1024x1024) stage images and a zoomable HTML gallery.

Run:
    .venv\\Scripts\\python.exe research/celmite_lab/build_gallery.py research/celmite_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path
import time

import cv2
import numpy as np

from celmite_phase1 import run_celmite_phase1
from celmite_phase2 import colorize_layer_map, run_celmite_phase2
from celmite_phase3 import run_celmite_phase3


def _colorize_groups(label_map: np.ndarray, zero_black: bool = False, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_id = int(label_map.max())
    lut = rng.integers(45, 245, size=(max_id + 1, 3), dtype=np.uint8)
    if zero_black:
        lut[0] = np.array([14, 16, 22], dtype=np.uint8)
    return lut[label_map]


def _tier_map_by_area(rmap: np.ndarray) -> np.ndarray:
    """Color-code groups by pixel volume: >=5000 (blue), 500-4999 (teal), 50-499 (yellow), <50 (red-orange)."""
    cnts = np.bincount(rmap.ravel())
    tier = np.zeros(len(cnts), dtype=np.int32)
    tier[cnts >= 50] = 1
    tier[cnts >= 500] = 2
    tier[cnts >= 5000] = 3
    palette = np.array(
        [
            [65, 95, 255],   # <50 px (red-orange in BGR)
            [60, 215, 255],  # 50-499 px (yellow)
            [170, 210, 60],  # 500-4999 px (teal)
            [140, 55, 35],   # >=5000 px (deep blue)
        ],
        dtype=np.uint8,
    )
    return palette[tier[rmap]]


def _tier_map_by_bbox(rmap: np.ndarray) -> np.ndarray:
    """Color-code groups by bounding box max(w, h): >=256, 96-255, 24-95, <24."""
    h, w = rmap.shape
    n_g = int(rmap.max()) + 1
    ys, xs = np.mgrid[0:h, 0:w]
    flat_r = rmap.ravel()
    min_x = np.full(n_g, w, dtype=np.int32)
    max_x = np.full(n_g, -1, dtype=np.int32)
    min_y = np.full(n_g, h, dtype=np.int32)
    max_y = np.full(n_g, -1, dtype=np.int32)
    np.minimum.at(min_x, flat_r, xs.ravel())
    np.maximum.at(max_x, flat_r, xs.ravel())
    np.minimum.at(min_y, flat_r, ys.ravel())
    np.maximum.at(max_y, flat_r, ys.ravel())
    bw = np.maximum(0, max_x - min_x + 1)
    bh = np.maximum(0, max_y - min_y + 1)
    bmax = np.maximum(bw, bh)

    tier = np.zeros(n_g, dtype=np.int32)
    tier[bmax >= 24] = 1
    tier[bmax >= 96] = 2
    tier[bmax >= 256] = 3
    palette = np.array(
        [
            [65, 95, 255],   # <24 px
            [60, 215, 255],  # 24-95 px
            [170, 210, 60],  # 96-255 px
            [140, 55, 35],   # >=256 px
        ],
        dtype=np.uint8,
    )
    return palette[tier[rmap]]


def build_gallery(image_path: Path, out_dir: Path, crop: tuple[int, int, int, int] | None = None) -> Path:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {image_path}")
    h, w = img.shape[:2]

    s1 = run_celmite_phase1(img)
    s2 = run_celmite_phase2(img, s1_res=s1, enclosure_ratio=0.65, infect_px=2, active_track="bbox")
    s3 = run_celmite_phase3(img, s1_res=s1, s2_res=s2, track="bbox")

    gal_dir = out_dir / "gallery"
    gal_dir.mkdir(parents=True, exist_ok=True)

    c = s1["counts"]
    tm = s1["timings"]

    grp_02 = _colorize_groups(s1["step_02_map"], zero_black=False, seed=7)
    grp_03 = _colorize_groups(s1["step_03_map"], zero_black=False, seed=7)
    grp_04 = _colorize_groups(s1["step_04_map"], zero_black=True, seed=7)
    grp_05 = _colorize_groups(s1["step_05_map"], zero_black=True, seed=7)
    grp_06 = _colorize_groups(s1["step_06_map"], zero_black=True, seed=7)
    grp_07 = _colorize_groups(s1["step_07_map"], zero_black=True, seed=7)

    dim_bg = (img.astype(np.float32) * 0.25).astype(np.uint8)
    clust_colors = _colorize_groups(s1["step_08_cluster_map"], zero_black=True, seed=19)
    vis_08 = np.where(s1["step_08_outlier_pool"][..., None], clust_colors, dim_bg)

    grp_09 = _colorize_groups(s1["step_09_map"], zero_black=True, seed=7)
    grp_10 = _colorize_groups(s1["step_10_map"], zero_black=False, seed=7)
    s11_bgr = cv2.cvtColor(s1["step_11_rgb"], cv2.COLOR_RGB2BGR)
    post_grp = _colorize_groups(s1["step_12_map"], zero_black=False, seed=7)
    s1_final_bgr = cv2.cvtColor(s1["mapped_rgb"], cv2.COLOR_RGB2BGR)
    amp_diff = np.clip(np.abs(img.astype(np.float32) - s1_final_bgr.astype(np.float32)) * 5.0, 0, 255).astype(np.uint8)
    vol_base_bgr = colorize_layer_map(s2["vol_base_map"])
    vol_adj_bgr = colorize_layer_map(s2["vol_adj_map"])
    bbox_base_bgr = colorize_layer_map(s2["bbox_base_map"])
    bbox_adj_bgr = colorize_layer_map(s2["bbox_adj_map"])
    infect_vis_bgr = s2["infect_vis_bgr"]
    qa_vis_bgr = s2["qa_vis_bgr"]
    qa = s2["qa"]
    (gal_dir / "celmite_output.svg").write_text(s3["svg_text"], encoding="utf-8")
    svg_kb = s3["byte_size"] / 1024.0

    step_images = [
        ("1.1", "Step 1", "Original", f"{w}x{h}", "gallery/1_1_original.png", img),
        ("1.2", "Step 1", "Step 2 — Wide-Radius Grouping", f"{c['step_02_groups']:,} groups · R=5, tight=1.8", "gallery/1_2_wide_grouping.png", grp_02),
        ("1.3", "Step 1", "Step 3 — Roughness Rescan", f"{c['step_03_rough_flagged']:,} rough -> {c['step_03_groups']:,} groups", "gallery/1_3_rough_rescan.png", grp_03),
        ("1.4", "Step 1", "Step 4 — Filter Outliers Pass 1", f"{c['step_04_groups']:,} groups (>=6px) · Black=outliers", "gallery/1_4_outliers_1.png", grp_04),
        ("1.5", "Step 1", "Step 5 — Rescue Bridge Pass", f"{c['step_05_rescued_px']:,} bridge px rescued", "gallery/1_5_rescue_bridge.png", grp_05),
        ("1.6", "Step 1", "Step 6 — Split Contiguous Islands", f"{c['step_06_islands']:,} islands", "gallery/1_6_split_islands.png", grp_06),
        ("1.7", "Step 1", "Step 7 — Filter Outliers Pass 2", f"{c['step_07_islands']:,} islands (>=6px) · Black=outliers", "gallery/1_7_outliers_2.png", grp_07),
        ("1.8", "Step 1", "Step 8 — Outlier Clusterfucks", f"{c['step_08_outlier_px']:,} px in {c['step_08_clusters']:,} blobs", "gallery/1_8_outlier_pool.png", vis_08),
        ("1.9", "Step 1", "Step 9 — After Errant Seed Check", f"{c['step_09_seeds']:,} seeds (demoted {c['step_09_demoted_seeds']:,})", "gallery/1_9_errant_seeds.png", grp_09),
        ("1.10", "Step 1", "Step 10 — Best-First Propagation", f"0 outliers left · {c['step_09_seeds']:,} groups", "gallery/1_10_best_first_prop.png", grp_10),
        ("1.11", "Step 1", "Step 11 — Mean-Adjusted Raster", "Core means painted (pre-narrow merge)", "gallery/1_11_mean_raster.png", s11_bgr),
        ("1.12", "Step 1", "Step 12 — Final Groupings", f"{c['step_12_final_groups']:,} settled groups", "gallery/1_12_final_groups.png", post_grp),
        ("1.13", "Step 1", "Final Coloured Raster View", f"{c['step_12_final_groups']:,} groups · {tm['total']:.2f}s", "gallery/1_13_final_colored.png", s1_final_bgr),
        ("1.14", "Step 1", "Diff vs Original (5x Amplified)", "Black = 0 diff", "gallery/1_14_diff_5x.png", amp_diff),
        ("2.1", "Step 2", "Volume Layers — Base (larger=lower)", "Area tiers L0..L5 (Navy=low -> Pink=high)", "gallery/2_1_vol_base.png", vol_base_bgr),
        ("2.2", "Step 2", "Volume Adjusted (0 Same-Layer Seams)", f"L0..L{s2['vol_max_layer']} · 0 conflicts · 0 cycles", "gallery/2_2_vol_adjusted.png", vol_adj_bgr),
        ("2.3", "Step 2", "BBox Layers — Base (larger=lower)", "max(w,h) tiers L0..L5 · thin lines kept high", "gallery/2_3_bbox_base.png", bbox_base_bgr),
        ("2.4", "Step 2", "BBox Adjusted (0 Same-Layer Seams)", f"L0..L{s2['bbox_max_layer']} · {s2['track_layer_diff_tiles']:,} tiles differ vs Vol", "gallery/2_4_bbox_adjusted.png", bbox_adj_bgr),
        ("2.5", "Step 2", "Nested Fill + Constrained Infection", f"Green={s2['absorbed']:,} nested · Yellow=2px seam infect", "gallery/2_5_infection.png", infect_vis_bgr),
        ("2.6", "Step 2", "Simulated Pothole Check (1px Shrink)", f"Teal=sealed · Red={qa['non_hairline_potholes']} non-thin gaps", "gallery/2_6_pothole_qa.png", qa_vis_bgr),
        ("3.1", "Step 3", "Final Layered SVG (BBox Vector)", f"{s3['path_count']:,} paths · {s3['layer_count']} layers · {svg_kb:.1f} KB", "gallery/3_1_svg_rendered.png", s3["rendered_bgr"]),
        ("3.2", "Step 3", "SVG Diff vs Original (5x Amplified)", f"Mean RGB diff {s3['mean_rgb_diff_pct']:.3f}% · Black = 0 diff", "gallery/3_2_svg_diff_5x.png", s3["amp_diff_bgr"]),
    ]

    def _save_var_variants(pid: str, arr_bgr: np.ndarray) -> tuple[str, str]:
        safe_id = pid.replace(".", "_")
        f_arr = arr_bgr.astype(np.float32)
        m7 = cv2.boxFilter(f_arr, cv2.CV_32F, (7, 7))
        sq7 = cv2.boxFilter(f_arr * f_arr, cv2.CV_32F, (7, 7))
        std7 = np.sqrt(np.maximum(sq7 - m7 * m7, 0.0).sum(axis=-1))
        n7 = max(float(np.percentile(std7, 99.5)), 1e-6)
        g7 = np.power(np.clip(std7 / n7, 0.0, 1.0), 0.40)
        vis7 = cv2.applyColorMap(np.clip(g7 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

        m3 = cv2.boxFilter(f_arr, cv2.CV_32F, (3, 3))
        sq3 = cv2.boxFilter(f_arr * f_arr, cv2.CV_32F, (3, 3))
        std3 = np.sqrt(np.maximum(sq3 - m3 * m3, 0.0).sum(axis=-1))
        n3 = max(float(np.max(std3)), 1e-6)
        g3 = np.power(np.clip(std3 / n3, 0.0, 1.0), 0.40)
        vis3 = cv2.applyColorMap(np.clip(g3 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

        r7_rel = f"gallery/{safe_id}_var7.png"
        r3_rel = f"gallery/{safe_id}_var3.png"
        cv2.imwrite(str(out_dir / r7_rel), vis7)
        cv2.imwrite(str(out_dir / r3_rel), vis3)
        return r7_rel, r3_rel

    panels = []
    for pid, st, title, sub, rel, arr in step_images:
        cv2.imwrite(str(out_dir / rel), arr)
        v7_rel, v3_rel = _save_var_variants(pid, arr)
        disp_rel = "gallery/celmite_output.svg" if pid == "3.1" else rel
        panels.append((pid, st, title, sub, disp_rel, v7_rel, v3_rel))

    if crop is not None:
        cx, cy, cw, ch = crop
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))
        cw = max(1, min(w - cx, cw))
        ch = max(1, min(h - cy, ch))
        c_var3 = cv2.imread(str(out_dir / "gallery/1_12_var3.png"))
        crop_sources = [
            ("C1", "Crop", f"Crop Original ({cx},{cy},{cw},{ch})", img, "gallery/c1_orig.png"),
            ("C2", "Crop", "Crop Final Coloured (1.13)", s1_final_bgr, "gallery/c2_final.png"),
            ("C3", "Crop", "Crop Final Groupings (1.12)", post_grp, "gallery/c3_groups.png"),
            ("C4", "Crop", "Crop 3x3 Variance (1.12)", c_var3 if c_var3 is not None else post_grp, "gallery/c4_var3.png"),
        ]
        for cid, cst, ctitle, src_arr, rel in crop_sources:
            sub = src_arr[cy : cy + ch, cx : cx + cw]
            cv2.imwrite(str(out_dir / rel), sub)
            panels.append((cid, cst, ctitle, f"{cw}x{ch} exact crop", rel, rel, rel))

    ts = int(time.time() * 1000)
    cards_json = ",\n".join(
        f'{{ id:"{pid}", stage:"{st}", title:"{html.escape(title)}", sub:"{html.escape(sub)}", src:"{src}?v={ts}", var7:"{v7}?v={ts}", var3:"{v3}?v={ts}" }}'
        for pid, st, title, sub, src, v7, v3 in panels
    )

    gallery_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Celmite Lab 1024x1024 Gallery — {html.escape(image_path.name)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#0d0f14; color:#e6e9ef; font-family:system-ui,-apple-system,sans-serif; }}
  header {{ position:sticky; top:0; z-index:20; background:#141720; border-bottom:1px solid #262b38; padding:10px 18px; display:flex; align-items:center; gap:12px; flex-wrap:wrap; }}
  header h1 {{ font-size:15px; margin:0; font-weight:600; }}
  button, select {{ background:#1f2430; color:#e6e9ef; border:1px solid #32394a; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }}
  button.active {{ background:#3563e9; border-color:#4c78ff; }}
  .hint {{ font-size:12px; color:#9aa3b2; margin-left:auto; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap:14px; padding:16px; }}
  .card {{ background:#151821; border:1px solid #262b38; border-radius:8px; overflow:hidden; cursor:zoom-in; transition:border-color 0.12s; }}
  .card:hover {{ border-color:#4c78ff; }}
  .card img {{ width:100%; height:auto; display:block; image-rendering:pixelated; }}
  .card .meta {{ padding:9px 12px; display:flex; justify-content:space-between; align-items:center; gap:8px; }}
  .card .meta b {{ font-size:13px; }}
  .card .meta span {{ font-size:11px; color:#9aa3b2; }}

  /* Full-screen synchronized zoom/compare modal */
  .modal {{ display:none; position:fixed; inset:0; z-index:50; background:#090b0f; flex-direction:column; }}
  .modal.open {{ display:flex; }}
  .m-bar {{ background:#141720; border-bottom:1px solid #262b38; padding:8px 14px; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
  .m-stage {{ flex:1; position:relative; overflow:hidden; cursor:grab; }}
  .m-stage:active {{ cursor:grabbing; }}
  canvas {{ display:block; width:100%; height:100%; }}
</style>
</head>
<body>
<header>
  <h1>Celmite Lab 1024&times;1024 Gallery</h1>
  <button class="active" data-filter="all">All</button>
  <button data-filter="Step 1">Phase 1 (14)</button>
  <button data-filter="Step 2">Phase 2 (6)</button>
  <button data-filter="Step 3">Phase 3 SVG (2)</button>
  <button data-filter="Crop">Crops</button>
  <span style="margin-left:10px;font-size:12px;color:#9aa3b2;">Variant:</span>
  <button class="active" data-var="src">Image</button>
  <button data-var="var7">7&times;7 Var</button>
  <button data-var="var3">3&times;3 Var</button>
  <button id="rebuildBtn" style="background:#1c4d35;border-color:#2e8b57;">Rebuild</button>
  <a href="gallery/celmite_output.svg" download="celmite_output.svg" style="background:#3a2b66;color:#e6e9ef;border:1px solid #634aa8;border-radius:6px;padding:5px 10px;font-size:12px;text-decoration:none;">Download SVG</a>
  <span class="hint">Click any panel for 1:1 synchronized pixel zoom &amp; side-by-side wipe</span>
</header>
<div class="grid" id="grid"></div>

<div class="modal" id="modal">
  <div class="m-bar">
    <button id="closeBtn">Close (Esc)</button>
    <span style="font-size:12px;color:#9aa3b2;">Left:</span>
    <select id="selA"></select>
    <select id="varA" title="Left Variant">
      <option value="src">Image</option>
      <option value="var7">7&times;7 Var</option>
      <option value="var3">3&times;3 Var</option>
    </select>
    <button id="swapBtn" title="Swap Left and Right">&harr;</button>
    <span style="font-size:12px;color:#9aa3b2;">Right (Wipe):</span>
    <select id="selB"></select>
    <select id="varB" title="Right Variant">
      <option value="src">Image</option>
      <option value="var7">7&times;7 Var</option>
      <option value="var3">3&times;3 Var</option>
    </select>
    <button id="wipeToggle" class="active">Wipe Split</button>
    <button id="cropModeBtn" title="Draw a box to get exact --crop x,y,w,h coordinates">Crop Box</button>
    <button id="zoom100">1:1 Pixels</button>
    <button id="zoomFit">Fit</button>
    <span id="bandWrap" style="display:none;align-items:center;gap:6px;font-size:12px;color:#cbd2df;background:#1f2430;padding:3px 8px;border-radius:6px;border:1px solid #32394a;">
      <span>Min</span><input type="range" id="varMin" min="0" max="255" value="1" style="width:90px;">
      <b id="varMinVal">1</b>
      <span>Max</span><input type="range" id="varMax" min="0" max="255" value="90" style="width:90px;">
      <b id="varMaxVal">90</b>
    </span>
    <span id="cropReadout" style="font-size:12px;color:#69ff9c;font-family:monospace;"></span>
    <span id="zoomLabel" style="font-size:12px;color:#9aa3b2;margin-left:auto;"></span>
  </div>
  <div class="m-stage" id="mStage"><canvas id="mCanvas"></canvas></div>
</div>

<script>
const PANELS = [{cards_json}];
const grid = document.getElementById('grid');
const imgs = {{}};
const var7Imgs = {{}};
const var3Imgs = {{}};
PANELS.forEach(p => {{
  const onLoadRedraw = () => {{ if (modal.classList.contains('open')) drawModal(); }};
  const im = new Image(); im.onload = onLoadRedraw; im.src = p.src; imgs[p.id] = im;
  const v7 = new Image(); v7.onload = onLoadRedraw; v7.src = p.var7; var7Imgs[p.id] = v7;
  const v3 = new Image(); v3.onload = onLoadRedraw; v3.src = p.var3; var3Imgs[p.id] = v3;
}});
let activeVariant = 'src';
let activeFilter = 'all';

function renderGrid() {{
  grid.innerHTML = '';
  for (const p of PANELS) {{
    if (activeFilter !== 'all' && p.stage !== activeFilter) continue;
    const card = document.createElement('div');
    card.className = 'card';
    const imgSrc = p[activeVariant] || p.src;
    card.innerHTML = `<img src="${{imgSrc}}" loading="lazy"><div class="meta"><b>${{p.id}} ${{p.title}}</b><span>${{p.sub}}</span></div>`;
    card.onclick = () => openModal(p.id);
    grid.appendChild(card);
  }}
}}
document.querySelectorAll('header button[data-filter]').forEach(b => {{
  b.onclick = () => {{
    document.querySelectorAll('header button[data-filter]').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    activeFilter = b.dataset.filter;
    renderGrid();
  }};
}});
document.querySelectorAll('header button[data-var]').forEach(b => {{
  b.onclick = () => {{
    document.querySelectorAll('header button[data-var]').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    activeVariant = b.dataset.var;
    renderGrid();
  }};
}});
document.getElementById('rebuildBtn').onclick = async (e) => {{
  e.target.textContent = 'Rebuilding...';
  try {{
    const r = await fetch('/api/rebuild', {{ method: 'POST' }});
    if (r.ok) location.reload();
  }} catch (_) {{}}
  e.target.textContent = 'Rebuild';
}};
renderGrid();

// Modal zoom/pan/wipe
const modal = document.getElementById('modal');
const mStage = document.getElementById('mStage');
const mCanvas = document.getElementById('mCanvas');
const ctx = mCanvas.getContext('2d');
const selA = document.getElementById('selA');
const selB = document.getElementById('selB');
const varA = document.getElementById('varA');
const varB = document.getElementById('varB');
for (const p of PANELS) {{
  selA.add(new Option(`${{p.id}} ${{p.title}}`, p.id));
  selB.add(new Option(`${{p.id}} ${{p.title}}`, p.id));
}}
selA.value = '1.1';
selB.value = '1.13';

let zoom = 1, panX = 0, panY = 0, wipe = true, wipeX = 0.5, cropMode = false, cropRect = null;
function fitModal() {{
  const r = mStage.getBoundingClientRect();
  zoom = Math.min((r.width - 24) / {w}, (r.height - 24) / {h});
  panX = (r.width - {w} * zoom) / 2;
  panY = (r.height - {h} * zoom) / 2;
  drawModal();
}}
function _pickImg(id, v) {{
  return v === 'var7' ? var7Imgs[id] : (v === 'var3' ? var3Imgs[id] : imgs[id]);
}}
function drawModal() {{
  const r = mStage.getBoundingClientRect();
  mCanvas.width = Math.round(r.width);
  mCanvas.height = Math.round(r.height);
  ctx.imageSmoothingEnabled = zoom < 1.2;
  const imA = _pickImg(selA.value, varA.value);
  const imB = _pickImg(selB.value, varB.value);
  const dw = {w} * zoom, dh = {h} * zoom;
  if (wipe) {{
    const sx = Math.round(mCanvas.width * wipeX);
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, sx, mCanvas.height); ctx.clip();
    if (imA.complete) ctx.drawImage(imA, panX, panY, dw, dh);
    ctx.restore();
    ctx.save(); ctx.beginPath(); ctx.rect(sx, 0, mCanvas.width - sx, mCanvas.height); ctx.clip();
    if (imB.complete) ctx.drawImage(imB, panX, panY, dw, dh);
    ctx.restore();
    ctx.strokeStyle = '#69ff9c'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, mCanvas.height); ctx.stroke();
  }} else {{
    if (imB.complete) ctx.drawImage(imB, panX, panY, dw, dh);
  }}
  if (cropRect) {{
    ctx.strokeStyle = '#ffcc00'; ctx.lineWidth = 2;
    ctx.strokeRect(panX + cropRect.x * zoom, panY + cropRect.y * zoom, cropRect.w * zoom, cropRect.h * zoom);
  }}
  document.getElementById('zoomLabel').textContent = `${{Math.round(zoom * 100)}}% · Drag to pan · Drag green line to wipe · Scroll to zoom`;
}}
const DEFAULT_PAIRS = {{
  '1.1': ['1.1', '1.1'],
  '1.2': ['1.1', '1.2'],
  '1.3': ['1.2', '1.3'],
  '1.4': ['1.3', '1.4'],
  '1.5': ['1.4', '1.5'],
  '1.6': ['1.5', '1.6'],
  '1.7': ['1.6', '1.7'],
  '1.8': ['1.7', '1.8'],
  '1.9': ['1.7', '1.9'],
  '1.10': ['1.9', '1.10'],
  '1.11': ['1.1', '1.11'],
  '1.12': ['1.10', '1.12'],
  '1.13': ['1.1', '1.13'],
  '1.14': ['1.1', '1.14'],
  '2.1': ['1.12', '2.1'],
  '2.2': ['2.1', '2.2'],
  '2.3': ['1.12', '2.3'],
  '2.4': ['2.2', '2.4'],
  '2.5': ['1.12', '2.5'],
  '2.6': ['2.5', '2.6'],
  '3.1': ['1.1', '3.1'],
  '3.2': ['1.1', '3.2'],
}};
function openModal(id) {{
  const pair = DEFAULT_PAIRS[id] || ['1.1', id];
  selA.value = pair[0];
  selB.value = pair[1];
  varA.value = activeVariant;
  varB.value = activeVariant;
  wipe = (id !== '1.1');
  document.getElementById('wipeToggle').classList.toggle('active', wipe);
  modal.classList.add('open');
  fitModal();
}}
document.getElementById('closeBtn').onclick = () => modal.classList.remove('open');
window.addEventListener('keydown', e => {{ if (e.key === 'Escape') modal.classList.remove('open'); }});
selA.onchange = drawModal;
selB.onchange = drawModal;
varA.onchange = drawModal;
varB.onchange = drawModal;
document.getElementById('wipeToggle').onclick = e => {{ wipe = !wipe; e.target.classList.toggle('active', wipe); drawModal(); }};
document.getElementById('swapBtn').onclick = () => {{
  const tmpS = selA.value; selA.value = selB.value; selB.value = tmpS;
  const tmpV = varA.value; varA.value = varB.value; varB.value = tmpV;
  drawModal();
}};
document.getElementById('cropModeBtn').onclick = e => {{ cropMode = !cropMode; e.target.classList.toggle('active', cropMode); }};
document.getElementById('zoomFit').onclick = fitModal;
document.getElementById('zoom100').onclick = () => {{
  const r = mStage.getBoundingClientRect();
  zoom = 1; panX = (r.width - {w}) / 2; panY = (r.height - {h}) / 2; drawModal();
}};
let drag = null, lx = 0, ly = 0, cStart = null;
mCanvas.addEventListener('mousedown', e => {{
  const r = mCanvas.getBoundingClientRect();
  lx = e.clientX; ly = e.clientY;
  if (cropMode && e.button === 0) {{
    drag = 'crop';
    cStart = {{ x: Math.round((e.clientX - r.left - panX) / zoom), y: Math.round((e.clientY - r.top - panY) / zoom) }};
    cropRect = {{ x: cStart.x, y: cStart.y, w: 1, h: 1 }};
  }} else {{
    drag = (wipe && Math.abs(e.clientX - r.left - mCanvas.width * wipeX) < 16) ? 'wipe' : 'pan';
  }}
}});
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const r = mCanvas.getBoundingClientRect();
  if (drag === 'crop') {{
    const cx = Math.round((e.clientX - r.left - panX) / zoom);
    const cy = Math.round((e.clientY - r.top - panY) / zoom);
    cropRect = {{ x: Math.min(cStart.x, cx), y: Math.min(cStart.y, cy), w: Math.max(1, Math.abs(cx - cStart.x)), h: Math.max(1, Math.abs(cy - cStart.y)) }};
    document.getElementById('cropReadout').textContent = `--crop ${{cropRect.x}},${{cropRect.y}},${{cropRect.w}},${{cropRect.h}}`;
  }} else if (drag === 'wipe') {{
    wipeX = Math.max(0.05, Math.min(0.95, (e.clientX - r.left) / mCanvas.width));
  }} else {{
    panX += e.clientX - lx; panY += e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
  }}
  drawModal();
}});
window.addEventListener('mouseup', () => {{ drag = null; }});
mCanvas.addEventListener('wheel', e => {{
  e.preventDefault();
  const r = mCanvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = e.deltaY < 0 ? 1.2 : 1 / 1.2;
  const nz = Math.max(0.2, Math.min(24, zoom * f));
  panX = mx - (mx - panX) * (nz / zoom);
  panY = my - (my - panY) * (nz / zoom);
  zoom = nz; drawModal();
}}, {{ passive: false }});
</script>
</body>
</html>
"""
    gal_html_path = out_dir / "gallery.html"
    gal_html_path.write_text(gallery_html, encoding="utf-8")
    return gal_html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 11-panel 1024x1024 stage gallery")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("research/celmite_lab/outputs"))
    parser.add_argument("--crop", type=str, default=None, help="Optional exact crop x,y,w,h")
    args = parser.parse_args()
    crop_tuple = None
    if args.crop:
        parts = [int(v.strip()) for v in args.crop.split(",")]
        if len(parts) == 4:
            crop_tuple = (parts[0], parts[1], parts[2], parts[3])
    gal = build_gallery(args.image, args.out_dir, crop=crop_tuple)
    print(f"Gallery built: {gal} (in {args.out_dir / 'gallery'})")


if __name__ == "__main__":
    main()
