"""CLI Parameter Matrix benchmark for SVGder engines with spritesheet foreground-island isolation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from svgder.engines.blobs import BlobOptions, vectorize_blobs
from svgder.engines.canny import CannyOptions, vectorize_canny
from svgder.engines.floodfill import FloodFillOptions, vectorize_floodfill
from svgder.engines.gremlin import GremlinOptions, _detect_background_mask, vectorize_gremlin
from svgder.engines.lowpoly import LowPolyOptions, vectorize_lowpoly
from svgder.engines.stringart import StringArtOptions, vectorize_stringart
from svgder.engines.tesselisk import TesseliskOptions, _flatten_svg_path_subpaths, vectorize_tesselisk

ALL_MATRIX_ENGINES = ("gremlin", "floodfill", "tesselisk", "canny", "blobs", "lowpoly", "stringart")
DEFAULT_MATRIX_ENGINES = ("gremlin", "floodfill", "tesselisk")
_MASK_AWARE = {"gremlin", "floodfill", "tesselisk"}
_ROT_RE = re.compile(r"rotate\(\s*([-+]?\d*\.?\d+)")


@dataclass
class MatrixTarget:
    name: str
    image_bgr: np.ndarray
    fg_mask: np.ndarray
    fg_fraction: float
    is_spritesheet: bool


def _parse_hex_rgb(val: str, default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    s = val.strip()
    if s.startswith("#") and len(s) == 7:
        try:
            return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
        except ValueError:
            return default
    return default


def _norm_mae_pct(orig_bgr: np.ndarray, approx_bgr: np.ndarray) -> float:
    o = orig_bgr.astype(np.float32)
    a = approx_bgr.astype(np.float32)
    mean_c = np.mean(o, axis=0, keepdims=True) if o.ndim == 2 else np.mean(o, axis=(0, 1), keepdims=True)
    base = float(np.sum(np.abs(o - mean_c)))
    err = float(np.sum(np.abs(o - a)))
    if base < 1.0:
        return 0.0 if err < 1.0 else 100.0
    return (err / base) * 100.0


def extract_foreground_islands(
    image_bgr: np.ndarray,
    crop_islands: bool = False,
    max_islands: int = 4,
    base_name: str = "image",
) -> list[MatrixTarget]:
    """Isolate foreground islands on plain-background spritesheets so background doesn't dilute Diff%."""
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    bg_mask, _ = _detect_background_mask(lab)
    raw_fg = ~bg_mask
    bg_frac = float(np.mean(bg_mask))
    is_sheet = bg_frac >= 0.25

    if not is_sheet or float(np.mean(raw_fg)) < 0.01:
        return [
            MatrixTarget(
                name=base_name,
                image_bgr=image_bgr,
                fg_mask=np.ones((h, w), dtype=bool),
                fg_fraction=1.0,
                is_spritesheet=False,
            )
        ]

    min_island_area = max(64, int(0.0005 * h * w))
    num, cc, stats, _ = cv2.connectedComponentsWithStats(raw_fg.astype(np.uint8), connectivity=8)
    islands: list[tuple[int, tuple[int, int, int, int], np.ndarray]] = []
    combined_fg = np.zeros((h, w), dtype=bool)

    for k in range(1, num):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_island_area:
            continue
        x, y, bw, bh, _ = (int(v) for v in stats[k])
        mask_k = cc == k
        combined_fg |= mask_k
        islands.append((area, (x, y, bw, bh), mask_k))

    if not islands:
        return [
            MatrixTarget(
                name=base_name,
                image_bgr=image_bgr,
                fg_mask=np.ones((h, w), dtype=bool),
                fg_fraction=1.0,
                is_spritesheet=False,
            )
        ]

    if not crop_islands or len(islands) == 1:
        return [
            MatrixTarget(
                name=base_name,
                image_bgr=image_bgr,
                fg_mask=combined_fg,
                fg_fraction=float(np.mean(combined_fg)),
                is_spritesheet=True,
            )
        ]

    islands.sort(key=lambda item: item[0], reverse=True)
    targets: list[MatrixTarget] = []
    for idx, (_, (x, y, bw, bh), mask_k) in enumerate(islands[:max_islands], start=1):
        pad = 8
        px0 = max(0, x - pad)
        py0 = max(0, y - pad)
        px1 = min(w, x + bw + pad)
        py1 = min(h, y + bh + pad)
        crop_img = image_bgr[py0:py1, px0:px1]
        crop_fg = mask_k[py0:py1, px0:px1]
        targets.append(
            MatrixTarget(
                name=f"{base_name}#island{idx}",
                image_bgr=crop_img,
                fg_mask=crop_fg,
                fg_fraction=float(np.mean(crop_fg)),
                is_spritesheet=True,
            )
        )
    return targets


def rasterize_svg_for_eval(svg_text: str, width: int, height: int, ss: int = 2) -> np.ndarray:
    """Lightweight pure-OpenCV/NumPy SVG rasterizer supporting all 7 built-in SVGder engines."""
    root = ET.fromstring(svg_text)
    canvas = np.full((height * ss, width * ss, 3), 255, dtype=np.uint8)
    s = float(ss)

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "rect":
            w_attr = el.attrib.get("width", "")
            h_attr = el.attrib.get("height", "")
            fill = el.attrib.get("fill", "")
            if w_attr == "100%" and h_attr == "100%" and fill.startswith("#"):
                canvas[:] = _parse_hex_rgb(fill)
            elif fill.startswith("#"):
                rx = float(el.attrib.get("x", 0)) * s
                ry = float(el.attrib.get("y", 0)) * s
                rw = float(w_attr or width) * s
                rh = float(h_attr or height) * s
                cv2.rectangle(
                    canvas,
                    (int(round(rx)), int(round(ry))),
                    (int(round(rx + rw)), int(round(ry + rh))),
                    _parse_hex_rgb(fill),
                    -1,
                )
        elif tag == "circle":
            fill = el.attrib.get("fill", "")
            if fill.startswith("#"):
                cx = int(round(float(el.attrib.get("cx", 0)) * s))
                cy = int(round(float(el.attrib.get("cy", 0)) * s))
                r = max(1, int(round(float(el.attrib.get("r", 1)) * s)))
                cv2.circle(canvas, (cx, cy), r, _parse_hex_rgb(fill), -1, lineType=cv2.LINE_AA)
        elif tag == "path":
            d = el.attrib.get("d", "")
            if not d:
                continue
            polys = _flatten_svg_path_subpaths(d, scale=s)
            if not polys:
                continue
            fill = el.attrib.get("fill", "none")
            stroke = el.attrib.get("stroke", "none")
            if fill != "none" and fill.startswith("#"):
                cv2.fillPoly(canvas, polys, _parse_hex_rgb(fill), lineType=cv2.LINE_8)
            if stroke != "none" and stroke.startswith("#"):
                sw = max(1, int(round(float(el.attrib.get("stroke-width", 1.5)) * s)))
                cv2.polylines(canvas, polys, isClosed=False, color=_parse_hex_rgb(stroke), thickness=sw, lineType=cv2.LINE_AA)
        elif tag == "polygon":
            pts_raw = el.attrib.get("points", "").strip().split()
            pts = []
            for pair in pts_raw:
                if "," in pair:
                    px, py = pair.split(",", 1)
                    pts.append((float(px) * s, float(py) * s))
            if len(pts) >= 3:
                arr = np.round(np.array(pts, dtype=np.float64)).astype(np.int32)
                fill = el.attrib.get("fill", "")
                if fill.startswith("#"):
                    cv2.fillPoly(canvas, [arr], _parse_hex_rgb(fill), lineType=cv2.LINE_8)
        elif tag == "ellipse":
            fill = el.attrib.get("fill", "")
            if fill.startswith("#"):
                cx = int(round(float(el.attrib.get("cx", 0)) * s))
                cy = int(round(float(el.attrib.get("cy", 0)) * s))
                rx = max(1, int(round(float(el.attrib.get("rx", 1)) * s)))
                ry = max(1, int(round(float(el.attrib.get("ry", 1)) * s)))
                ang = 0.0
                m = _ROT_RE.search(el.attrib.get("transform", ""))
                if m:
                    ang = float(m.group(1))
                cv2.ellipse(canvas, (cx, cy), (rx, ry), ang, 0.0, 360.0, _parse_hex_rgb(fill), -1, lineType=cv2.LINE_AA)
        elif tag == "line":
            stroke = el.attrib.get("stroke", "")
            if stroke.startswith("#"):
                x1 = int(round(float(el.attrib.get("x1", 0)) * s))
                y1 = int(round(float(el.attrib.get("y1", 0)) * s))
                x2 = int(round(float(el.attrib.get("x2", 0)) * s))
                y2 = int(round(float(el.attrib.get("y2", 0)) * s))
                cv2.line(canvas, (x1, y1), (x2, y2), _parse_hex_rgb(stroke), max(1, int(round(s))), lineType=cv2.LINE_AA)

    rgb = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA) if ss > 1 else canvas
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def build_param_grid(engine: str, quick: bool = False) -> list[dict]:
    """Return parameter dicts (including beyond-slider bounds) for an engine."""
    if engine == "gremlin":
        if quick:
            return [{"colors": c, "tolerance": t} for c, t in product((16, 24, 36, 48), (0.65, 0.95))]
        return [{"colors": c, "tolerance": t} for c, t in product((12, 18, 24, 32, 48, 64), (0.55, 0.85, 1.25))]

    if engine == "floodfill":
        if quick:
            return [
                {"color_tolerance": ct, "edge_sensitivity": es, "tolerance": t}
                for (ct, es), t in product(((10, 20), (14, 26), (18, 28), (26, 36)), (0.65, 0.95))
            ]
        return [
            {"color_tolerance": ct, "edge_sensitivity": es, "tolerance": t}
            for ct, es, t in product((8, 14, 20, 30), (16, 28, 42), (0.65, 0.85))
        ]

    if engine == "tesselisk":
        if quick:
            return [
                {"merge_delta_e": 3.0, "rgf_sigma": 0.6, "residual_passes": 0, "residual_delta_e": 8.0},
                {"merge_delta_e": 3.0, "rgf_sigma": 1.0, "residual_passes": 1, "residual_delta_e": 8.5},
                {"merge_delta_e": 4.5, "rgf_sigma": 0.6, "residual_passes": 0, "residual_delta_e": 8.0},
                {"merge_delta_e": 4.5, "rgf_sigma": 1.0, "residual_passes": 0, "residual_delta_e": 8.0},
                {"merge_delta_e": 4.5, "rgf_sigma": 1.0, "residual_passes": 1, "residual_delta_e": 8.5},
                {"merge_delta_e": 6.5, "rgf_sigma": 1.0, "residual_passes": 0, "residual_delta_e": 8.0},
                {"merge_delta_e": 6.5, "rgf_sigma": 1.4, "residual_passes": 0, "residual_delta_e": 8.0},
                {"merge_delta_e": 9.0, "rgf_sigma": 1.4, "residual_passes": 0, "residual_delta_e": 8.0},
            ]
        return [
            {"merge_delta_e": m, "rgf_sigma": s, "residual_passes": rp, "residual_delta_e": 8.5}
            for m, s, rp in product((2.5, 4.0, 5.5, 7.5, 10.0), (0.6, 1.0, 1.6), (0, 1))
        ]

    if engine == "canny":
        sigmas = (0.20, 0.33, 0.50) if quick else (0.15, 0.25, 0.33, 0.45, 0.60)
        return [{"sigma": s, "stroke_width": 2.0} for s in sigmas]

    if engine == "blobs":
        counts = (160, 280, 420) if quick else (120, 220, 340, 500)
        return [{"n_blobs": n} for n in counts]

    if engine == "lowpoly":
        pts = (500, 1000, 1800) if quick else (400, 800, 1400, 2400)
        return [{"points": p} for p in pts]

    if engine == "stringart":
        lines = (800, 1600) if quick else (600, 1200, 2000, 2800)
        return [{"lines": n} for n in lines]

    raise ValueError(f"Unsupported engine for matrix: {engine}")


def _run_engine(target: MatrixTarget, engine: str, params: dict) -> tuple[str, dict]:
    img = target.image_bgr
    fg = target.fg_mask if target.is_spritesheet else None

    if engine == "gremlin":
        return vectorize_gremlin(
            img,
            GremlinOptions(colors=int(params["colors"]), tolerance=float(params["tolerance"])),
            fg_mask=fg,
        )
    if engine == "floodfill":
        return vectorize_floodfill(
            img,
            FloodFillOptions(
                color_tolerance=float(params["color_tolerance"]),
                edge_sensitivity=float(params["edge_sensitivity"]),
                tolerance=float(params["tolerance"]),
            ),
            fg_mask=fg,
        )
    if engine == "tesselisk":
        return vectorize_tesselisk(
            img,
            TesseliskOptions(
                merge_delta_e=float(params["merge_delta_e"]),
                rgf_sigma=float(params["rgf_sigma"]),
                residual_passes=int(params["residual_passes"]),
                residual_delta_e=float(params.get("residual_delta_e", 8.5)),
            ),
            fg_mask=fg,
        )
    if engine == "canny":
        return vectorize_canny(img, CannyOptions(sigma=float(params["sigma"]), stroke_width=float(params["stroke_width"])))
    if engine == "blobs":
        return vectorize_blobs(img, BlobOptions(n_blobs=int(params["n_blobs"])))
    if engine == "lowpoly":
        return vectorize_lowpoly(img, LowPolyOptions(points=int(params["points"])))
    if engine == "stringart":
        return vectorize_stringart(img, StringArtOptions(lines=int(params["lines"])))
    raise ValueError(f"Unknown engine: {engine}")


def run_matrix(
    image_paths: list[Path],
    engines: list[str],
    quick: bool = False,
    max_dim: int = 1024,
    crop_islands: bool = False,
    max_islands: int = 4,
    pause_ms: int = 100,
    verbose: bool = True,
) -> list[dict]:
    """Run parameter sweeps across images and return flat result rows."""
    rows: list[dict] = []
    for path in image_paths:
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            if verbose:
                print(f"[skip] unreadable: {path}")
            continue
        h, w = raw.shape[:2]
        if max_dim > 0 and max(h, w) > max_dim:
            sc = float(max_dim) / max(h, w)
            raw = cv2.resize(raw, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)

        targets = extract_foreground_islands(
            raw,
            crop_islands=crop_islands,
            max_islands=max_islands,
            base_name=path.name,
        )
        for target in targets:
            th, tw = target.image_bgr.shape[:2]
            if verbose:
                sheet_tag = f"sheet fg={target.fg_fraction * 100:.0f}%" if target.is_spritesheet else "full"
                print(f"\n=== {target.name} ({tw}x{th}, {sheet_tag}) ===")
            for engine in engines:
                grid = build_param_grid(engine, quick=quick)
                for params in grid:
                    t0 = time.perf_counter()
                    svg, stats = _run_engine(target, engine, params)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000)

                    # Mask non-foreground area on non-mask-aware engines so spritesheet scoring is apples-to-apples
                    rendered_bgr = rasterize_svg_for_eval(svg, tw, th, ss=2)
                    fg_diff = _norm_mae_pct(target.image_bgr[target.fg_mask], rendered_bgr[target.fg_mask])
                    full_diff = _norm_mae_pct(target.image_bgr, rendered_bgr)
                    elems = int(stats.get("paths") or stats.get("strokes") or stats.get("blobs") or stats.get("triangles") or stats.get("lines") or 0)
                    n_bytes = len(svg.encode("utf-8"))
                    param_str = ", ".join(f"{k}={v}" for k, v in params.items())

                    row = {
                        "image": target.name,
                        "width": tw,
                        "height": th,
                        "fg_pct": round(target.fg_fraction * 100.0, 1),
                        "engine": engine,
                        "params": param_str,
                        "elapsed_ms": elapsed_ms,
                        "elems": elems,
                        "colors": int(stats.get("colors", 0)),
                        "size_kb": round(n_bytes / 1024.0, 1),
                        "fg_diff_pct": round(fg_diff, 2),
                        "full_diff_pct": round(full_diff, 2),
                    }
                    rows.append(row)
                    if verbose:
                        print(
                            f"  [{engine:9s}] {param_str:56s} | {elapsed_ms:5d} ms | "
                            f"{elems:4d} elems | {row['size_kb']:6.1f} KB | FG Diff {fg_diff:5.1f}%"
                        )
                    if pause_ms > 0:
                        time.sleep(pause_ms / 1000.0)
    return rows


def write_csv_report(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_markdown_summary(rows: list[dict]) -> str:
    """Summarize best FG Diff% and best balanced (FG Diff + compactness) config per image & engine."""
    if not rows:
        return "No matrix results."
    lines = [
        "| Image | Engine | Best FG Diff Config | FG Diff% | Elems | Size KB | Time ms |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    seen: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        seen.setdefault((r["image"], r["engine"]), []).append(r)
    for (img, eng), grp in seen.items():
        best = min(grp, key=lambda x: (x["fg_diff_pct"], x["elems"]))
        lines.append(
            f"| {img} | {eng} | `{best['params']}` | {best['fg_diff_pct']:.1f}% | "
            f"{best['elems']} | {best['size_kb']:.1f} | {best['elapsed_ms']} |"
        )
    return "\n".join(lines)


def _discover_default_images(limit: int = 0) -> list[Path]:
    imgs: list[Path] = []
    rama = Path("Ramapillar.jpeg")
    if rama.is_file():
        imgs.append(rama)
    lib = Path("test_library")
    if lib.is_dir():
        for p in sorted(lib.iterdir()):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                imgs.append(p)
    return imgs[:limit] if limit > 0 else imgs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m svgder.matrix",
        description="CLI Parameter Matrix benchmark across Ramapillar + test_library with spritesheet island isolation.",
    )
    parser.add_argument("--images", nargs="*", help="Explicit image paths (defaults to Ramapillar.jpeg + test_library/*).")
    parser.add_argument("--limit", type=int, default=0, help="Cap number of discovered images (0 = all).")
    parser.add_argument(
        "--engines",
        default=",".join(DEFAULT_MATRIX_ENGINES),
        help="Comma-separated engines or 'all' (default: gremlin,floodfill,tesselisk).",
    )
    parser.add_argument("--quick", action="store_true", help="Run compact parameter grid for fast iteration.")
    parser.add_argument("--max-dim", type=int, default=1024, help="Max image dimension for matrix runs (default: 1024).")
    parser.add_argument("--crop-islands", action="store_true", help="Benchmark individual cropped sprite islands on sheets.")
    parser.add_argument("--max-islands", type=int, default=4, help="Max sprite islands per sheet when --crop-islands is set.")
    parser.add_argument("--threads", type=int, default=2, help="OpenCV thread cap to avoid thermal spikes (0 = auto, default: 2).")
    parser.add_argument("--pause-ms", type=int, default=150, help="Cooldown pause in ms between runs (default: 150).")
    parser.add_argument("--out-csv", help="Optional CSV output path.")
    parser.add_argument("--out-md", help="Optional Markdown summary output path.")
    args = parser.parse_args(argv)

    if args.threads > 0:
        cv2.setNumThreads(args.threads)

    images = [Path(p) for p in args.images] if args.images else _discover_default_images(limit=args.limit)
    if not images:
        print("No input images found.")
        return 1

    engines = list(ALL_MATRIX_ENGINES) if args.engines.strip().lower() == "all" else [
        e.strip() for e in args.engines.split(",") if e.strip()
    ]
    rows = run_matrix(
        images,
        engines=engines,
        quick=args.quick,
        max_dim=args.max_dim,
        crop_islands=args.crop_islands,
        max_islands=args.max_islands,
        pause_ms=args.pause_ms,
        verbose=True,
    )
    md = format_markdown_summary(rows)
    print("\n--- Best FG Diff% Summary ---\n" + md)
    if args.out_csv:
        write_csv_report(rows, Path(args.out_csv))
        print(f"Saved CSV -> {args.out_csv}")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")
        print(f"Saved Markdown -> {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
