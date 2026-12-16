"""CLI entrypoint for SVGder."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from svgder.engines.blobs import BlobOptions, vectorize_blobs
from svgder.engines.canny import CannyOptions, vectorize_canny
from svgder.engines.celmite import CelmiteOptions, vectorize_celmite
from svgder.engines.floodfill import FloodFillOptions, vectorize_floodfill
from svgder.engines.gremlin import GremlinOptions, vectorize_gremlin
from svgder.engines.lowpoly import LowPolyOptions, vectorize_lowpoly
from svgder.engines.stringart import StringArtOptions, vectorize_stringart
from svgder.engines.tesselisk import TesseliskOptions, vectorize_tesselisk
from svgder.engines.unlimited_svg import (
    UnlimitedSVGOptions,
    download_unlimited_svg_model,
    vectorize_unlimited_svg,
)


def convert_file(
    input_path: Path,
    output_path: Path,
    mode: str = "gremlin",
    colors: int = 24,
    tolerance: float = 0.85,
    background: str = "auto",
    canny_style: str = "ink",
    stroke_width: float = 2.0,
    n_blobs: int = 240,
    soft_gaussian: bool = True,
    poly_points: int = 800,
    wireframe: bool = False,
    flood_color_tol: float = 18.0,
    flood_edge_sens: float = 28.0,
    flood_min_area: float = 20.0,
    flood_max_stroke: float = 12.0,
    flood_detect_strokes: bool = True,
    string_lines: int = 1200,
    string_pins: int = 360,
    string_ring_scale: float = 3.0,
    string_color: str = "color",
    string_crop: str = "rect",
    string_opacity: float = 0.30,
    tesselisk_merge_de: float = 4.5,
    tesselisk_rgf_sigma: float = 0.75,
    tesselisk_bridge_radius: int = 4,
    tesselisk_residual_passes: int = 1,
    tesselisk_residual_de: float = 8.5,
    tesselisk_cutout: bool = False,
    celmite_l_weight: float = 0.55,
    celmite_merge_de: float = 4.5,
    celmite_track: str = "bbox",
    celmite_infect_px: int = 2,
    unlimited_max_tokens: int = 8192,
) -> dict:
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    t0 = time.perf_counter()
    if mode == "gremlin":
        svg, stats = vectorize_gremlin(
            img,
            GremlinOptions(
                colors=colors,
                tolerance=tolerance,
                background=background,  # type: ignore[arg-type]
            ),
        )
    elif mode == "canny":
        svg, stats = vectorize_canny(
            img,
            CannyOptions(
                tolerance=tolerance,
                stroke_width=stroke_width,
                style=canny_style,  # type: ignore[arg-type]
            ),
        )
    elif mode == "blobs":
        svg, stats = vectorize_blobs(
            img,
            BlobOptions(
                n_blobs=n_blobs,
                soft_gaussian=soft_gaussian,
            ),
        )
    elif mode == "lowpoly":
        svg, stats = vectorize_lowpoly(
            img,
            LowPolyOptions(
                points=poly_points,
                wireframe=wireframe,
            ),
        )
    elif mode == "floodfill":
        svg, stats = vectorize_floodfill(
            img,
            FloodFillOptions(
                color_tolerance=flood_color_tol,
                edge_sensitivity=flood_edge_sens,
                tolerance=tolerance,
                min_area=flood_min_area,
                max_stroke_width=flood_max_stroke,
                detect_strokes=flood_detect_strokes,
            ),
        )
    elif mode == "stringart":
        svg, stats = vectorize_stringart(
            img,
            StringArtOptions(
                lines=string_lines,
                pins=string_pins,
                ring_scale=string_ring_scale,
                color_mode=string_color,  # type: ignore[arg-type]
                crop=string_crop,  # type: ignore[arg-type]
                line_opacity=string_opacity,
            ),
        )
    elif mode == "tesselisk":
        svg, stats = vectorize_tesselisk(
            img,
            TesseliskOptions(
                merge_delta_e=tesselisk_merge_de,
                rgf_sigma=tesselisk_rgf_sigma,
                bridge_radius=tesselisk_bridge_radius,
                residual_passes=tesselisk_residual_passes,
                residual_delta_e=tesselisk_residual_de,
                tolerance=tolerance,
                background=background,  # type: ignore[arg-type]
                cutout=tesselisk_cutout,
            ),
        )
    elif mode == "celmite":
        svg, stats = vectorize_celmite(
            img,
            CelmiteOptions(
                l_weight=celmite_l_weight,
                narrow_merge_de=celmite_merge_de,
                track=celmite_track,  # type: ignore[arg-type]
                infect_px=celmite_infect_px,
                tolerance=tolerance,
                background=background,  # type: ignore[arg-type]
            ),
        )
    elif mode == "unlimited_svg":
        svg, stats = vectorize_unlimited_svg(
            img,
            UnlimitedSVGOptions(
                max_new_tokens=unlimited_max_tokens,
            ),
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    elapsed = time.perf_counter() - t0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
    stats["elapsed_s"] = round(elapsed, 2)
    stats["bytes"] = len(svg.encode("utf-8"))
    stats["output"] = str(output_path)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="svgder",
        description="Convert raster images into crisp SVGs using Gremlin, Canny, or Gaussian Blob engines.",
    )
    parser.add_argument("input", nargs="?", help="Input raster image path (or omit with --serve).")
    parser.add_argument("-o", "--output", help="Output .svg path (defaults to <input>.svg).")
    parser.add_argument(
        "-m",
        "--mode",
        choices=["gremlin", "canny", "blobs", "lowpoly", "floodfill", "stringart", "tesselisk", "celmite", "unlimited_svg", "all"],
        default="gremlin",
        help="Vectorization engine (default: gremlin).",
    )
    parser.add_argument("--colors", type=int, default=24, help="Palette size for gremlin mode (default: 24).")
    parser.add_argument("--tolerance", type=float, default=0.85, help="Bezier curve fit tolerance in px (default: 0.85).")
    parser.add_argument("--background", choices=["auto", "transparent", "white"], default="auto")
    parser.add_argument("--canny-style", choices=["ink", "colored", "neon", "blueprint"], default="ink")
    parser.add_argument("--stroke-width", type=float, default=2.0)
    parser.add_argument("--blobs", type=int, default=240, help="Number of Gaussian splats in blobs mode.")
    parser.add_argument("--hard-blobs", action="store_true", help="Use crisp ellipses instead of Gaussian gradients.")
    parser.add_argument("--poly-points", type=int, default=800, help="Number of mesh vertices in lowpoly mode.")
    parser.add_argument("--wireframe", action="store_true", help="Draw subtle mesh edges in lowpoly mode.")
    parser.add_argument("--flood-tol", type=float, default=18.0, help="Color tolerance in flood-search mode.")
    parser.add_argument("--flood-edge", type=float, default=28.0, help="Edge barrier sensitivity in flood-search mode.")
    parser.add_argument("--flood-min-area", type=float, default=20.0, help="Min region area in flood-search mode.")
    parser.add_argument("--flood-max-stroke", type=float, default=12.0, help="Max outline width in flood-search mode.")
    parser.add_argument("--no-flood-strokes", action="store_true", help="Disable outline-vs-fill detection in flood-search mode.")
    parser.add_argument("--string-lines", type=int, default=1200, help="Number of threads in stringart mode (default: 1200).")
    parser.add_argument("--string-pins", type=int, default=360, help="Number of outer-ring pins in stringart mode (default: 360).")
    parser.add_argument("--string-ring-scale", type=float, default=3.0, help="Virtual pin circle diameter multiplier in stringart mode (default: 3.0).")
    parser.add_argument("--string-color", choices=["color", "mono", "cmyk"], default="color", help="Color solver in stringart mode (default: color).")
    parser.add_argument("--string-crop", choices=["rect", "circle"], default="rect", help="Crop shape in stringart mode (default: rect).")
    parser.add_argument("--string-opacity", type=float, default=0.30, help="Thread opacity in stringart mode (default: 0.30).")
    parser.add_argument("--tesselisk-merge-de", type=float, default=4.5, help="Color merge Delta-E in tesselisk mode (default: 4.5).")
    parser.add_argument("--tesselisk-rgf-sigma", type=float, default=0.75, help="Stage 0 RGF detail blur sigma (default: 0.75).")
    parser.add_argument("--tesselisk-bridge-radius", type=int, default=4, help="Amodal occlusion bridge radius in px (default: 4).")
    parser.add_argument("--tesselisk-residual-passes", type=int, default=1, help="Closed-loop residual refinement passes (default: 1).")
    parser.add_argument("--tesselisk-residual-de", type=float, default=8.5, help="Residual Delta-E threshold in tesselisk mode (default: 8.5).")
    parser.add_argument("--tesselisk-cutout", action="store_true", help="Emit disjoint cutout mosaic in tesselisk mode.")
    parser.add_argument("--celmite-l-weight", type=float, default=0.55, help="Luminance squish factor in celmite Step 12 (default: 0.55).")
    parser.add_argument("--celmite-merge-de", type=float, default=4.5, help="Narrow merge Delta-E in celmite mode (default: 4.5).")
    parser.add_argument("--celmite-track", choices=["bbox", "volume"], default="bbox", help="Layer ordering metric in celmite mode (default: bbox).")
    parser.add_argument("--celmite-infect-px", type=int, default=2, help="Neighbor-constrained seam infection depth in celmite mode (default: 2).")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Max generated tokens in unlimited_svg mode (default: 8192).")
    parser.add_argument("--serve", action="store_true", help="Launch the interactive SVGder Studio web UI.")
    parser.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765).")
    parser.add_argument("--download-sam3", action="store_true", help="Download SAM 3 ONNX weights (~3.5 GB) to local cache.")
    parser.add_argument("--download-unlimited-svg", action="store_true", help="Download Unlimited SVG weights (~6 GB) to local cache.")

    args = parser.parse_args(argv)

    if args.download_sam3:
        from svgder.segmenter import download_sam3_models

        download_sam3_models(verbose=True)
        print("SAM 3 ONNX weights ready.")
        return 0

    if args.download_unlimited_svg:
        download_unlimited_svg_model(verbose=True)
        print("Unlimited SVG weights ready.")
        return 0

    if args.serve:
        from svgder.server import run_server

        run_server(port=args.port)
        return 0

    if not args.input:
        parser.error("Provide an input image path or pass --serve to launch SVGder Studio.")

    inp = Path(args.input)
    if args.mode == "all":
        stem = inp.with_suffix("")
        for m in ("gremlin", "canny", "blobs", "lowpoly", "floodfill", "stringart", "tesselisk", "celmite"):
            out = Path(f"{stem}_{m}.svg")
            stats = convert_file(
                inp,
                out,
                mode=m,
                colors=args.colors,
                tolerance=args.tolerance,
                background=args.background,
                canny_style=args.canny_style,
                stroke_width=args.stroke_width,
                n_blobs=args.blobs,
                soft_gaussian=not args.hard_blobs,
                poly_points=args.poly_points,
                wireframe=args.wireframe,
                flood_color_tol=args.flood_tol,
                flood_edge_sens=args.flood_edge,
                flood_min_area=args.flood_min_area,
                flood_max_stroke=args.flood_max_stroke,
                flood_detect_strokes=not args.no_flood_strokes,
                string_lines=args.string_lines,
                string_pins=args.string_pins,
                string_ring_scale=args.string_ring_scale,
                string_color=args.string_color,
                string_crop=args.string_crop,
                string_opacity=args.string_opacity,
                tesselisk_merge_de=args.tesselisk_merge_de,
                tesselisk_rgf_sigma=args.tesselisk_rgf_sigma,
                tesselisk_bridge_radius=args.tesselisk_bridge_radius,
                tesselisk_residual_passes=args.tesselisk_residual_passes,
                tesselisk_residual_de=args.tesselisk_residual_de,
                tesselisk_cutout=args.tesselisk_cutout,
                celmite_l_weight=args.celmite_l_weight,
                celmite_merge_de=args.celmite_merge_de,
                celmite_track=args.celmite_track,
                celmite_infect_px=args.celmite_infect_px,
            )
            print(f"[{m}] -> {out} | {stats}")
        return 0

    out = Path(args.output) if args.output else inp.with_suffix(".svg")
    stats = convert_file(
        inp,
        out,
        mode=args.mode,
        colors=args.colors,
        tolerance=args.tolerance,
        background=args.background,
        canny_style=args.canny_style,
        stroke_width=args.stroke_width,
        n_blobs=args.blobs,
        soft_gaussian=not args.hard_blobs,
        poly_points=args.poly_points,
        wireframe=args.wireframe,
        flood_color_tol=args.flood_tol,
        flood_edge_sens=args.flood_edge,
        flood_min_area=args.flood_min_area,
        flood_max_stroke=args.flood_max_stroke,
        flood_detect_strokes=not args.no_flood_strokes,
        string_lines=args.string_lines,
        string_pins=args.string_pins,
        string_ring_scale=args.string_ring_scale,
        string_color=args.string_color,
        string_crop=args.string_crop,
        string_opacity=args.string_opacity,
        tesselisk_merge_de=args.tesselisk_merge_de,
        tesselisk_rgf_sigma=args.tesselisk_rgf_sigma,
        tesselisk_bridge_radius=args.tesselisk_bridge_radius,
        tesselisk_residual_passes=args.tesselisk_residual_passes,
        tesselisk_residual_de=args.tesselisk_residual_de,
        tesselisk_cutout=args.tesselisk_cutout,
        celmite_l_weight=args.celmite_l_weight,
        celmite_merge_de=args.celmite_merge_de,
        celmite_track=args.celmite_track,
        celmite_infect_px=args.celmite_infect_px,
        unlimited_max_tokens=args.max_new_tokens,
    )
    print(f"[{args.mode}] -> {out} | {stats}")
    return 0
