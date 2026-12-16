"""Smoke tests for SVGder curve fitting and all three vectorization engines."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from svgder.curves import fit_closed_contour_to_commands, mask_to_svg_paths
from svgder.engines.blobs import BlobOptions, vectorize_blobs
from svgder.engines.canny import CannyOptions, vectorize_canny
from svgder.engines.celmite import CelmiteOptions, preview_celmite, vectorize_celmite
from svgder.engines.floodfill import FloodFillOptions, vectorize_floodfill
from svgder.engines.gremlin import GremlinOptions, vectorize_gremlin
from svgder.engines.lowpoly import LowPolyOptions, vectorize_lowpoly
from svgder.engines.stringart import StringArtOptions, vectorize_stringart
from svgder.engines.tesselisk import (
    TesseliskOptions,
    _extract_crack_edge_contours,
    preview_tesselisk,
    vectorize_tesselisk,
)
from svgder.layers import LayerSpec, vectorize_layers
from svgder.segmenter import get_backends_status, get_session_store, is_sam_available, preprocess_for_encoder


def _make_synthetic_image() -> np.ndarray:
    img = np.full((160, 160, 3), 255, dtype=np.uint8)
    # Circle + star-like diamond in BGR
    import cv2

    cv2.circle(img, (80, 80), 48, (220, 180, 240), -1)
    cv2.circle(img, (80, 80), 48, (50, 25, 70), 4)
    pts = np.array([[80, 50], [95, 80], [80, 110], [65, 80]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (120, 220, 255))
    return img


def test_curve_fitting_valid_path() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    import cv2

    cv2.circle(mask, (50, 50), 25, 255, -1)
    cv2.circle(mask, (50, 50), 10, 0, -1)
    paths = mask_to_svg_paths(mask)
    assert len(paths) == 1
    assert paths[0].startswith("M ")
    assert paths[0].endswith("Z")
    assert "C " in paths[0]

    open_line = np.array([[10.0, 10.0], [50.0, 10.0], [90.0, 10.0]])
    d = fit_closed_contour_to_commands(open_line, closed=False)
    assert d.startswith("M 10 10 L 90 10")


def test_gremlin_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    svg, stats = vectorize_gremlin(img, GremlinOptions(colors=8))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["paths"] > 0
    assert stats["colors"] >= 2


def test_canny_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    svg, stats = vectorize_canny(img, CannyOptions(style="neon"))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["strokes"] > 0


def test_blobs_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    svg, stats = vectorize_blobs(img, BlobOptions(n_blobs=15, work_size=64, candidates_per_step=8))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["blobs"] > 0


def test_lowpoly_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    svg, stats = vectorize_lowpoly(img, LowPolyOptions(points=120))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["triangles"] > 0


def test_floodfill_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    svg, stats = vectorize_floodfill(img, FloodFillOptions(color_tolerance=16.0))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["engine"] == "floodfill"
    assert stats["paths"] > 0
    assert stats["fills"] > 0


def test_stringart_engine_valid_svg() -> None:
    img = _make_synthetic_image()
    for mode, crop in (("color", "rect"), ("mono", "circle"), ("cmyk", "rect")):
        svg, stats = vectorize_stringart(
            img,
            StringArtOptions(
                lines=40,
                pins=72,
                ring_scale=3.0,
                color_mode=mode,  # type: ignore[arg-type]
                crop=crop,  # type: ignore[arg-type]
                work_size=64,
                candidates_per_step=64,
            ),
        )
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert stats["engine"] == "stringart"
        assert stats["ring_scale"] == 3.0
        assert stats["color_mode"] == mode
        assert stats["crop"] == crop
        assert stats["lines"] > 0


def test_masked_gremlin_and_floodfill() -> None:
    import cv2

    img = _make_synthetic_image()
    mask = np.zeros((160, 160), dtype=bool)
    cv2.circle(mask.view(np.uint8), (80, 80), 48, 1, -1)

    svg_g, stats_g = vectorize_gremlin(img, GremlinOptions(colors=6), fg_mask=mask)
    assert ET.fromstring(svg_g).tag.endswith("svg")
    assert stats_g["paths"] > 0

    svg_f, stats_f = vectorize_floodfill(img, FloodFillOptions(color_tolerance=16.0), fg_mask=mask)
    assert ET.fromstring(svg_f).tag.endswith("svg")
    assert stats_f["paths"] > 0

    empty = np.zeros((160, 160), dtype=bool)
    _, stats_empty = vectorize_gremlin(img, GremlinOptions(colors=6), fg_mask=empty)
    assert stats_empty["paths"] == 0


def test_vectorize_layers_grouped_svg() -> None:
    import cv2

    img = _make_synthetic_image()
    circle_mask = np.zeros((160, 160), dtype=bool)
    cv2.circle(circle_mask.view(np.uint8), (80, 80), 48, 1, -1)

    diamond_mask = np.zeros((160, 160), dtype=bool)
    pts = np.array([[80, 50], [95, 80], [80, 110], [65, 80]], dtype=np.int32)
    cv2.fillPoly(diamond_mask.view(np.uint8), [pts], 1)

    layers = [
        LayerSpec(name="circle", mask=circle_mask & ~diamond_mask),
        LayerSpec(name="diamond", mask=diamond_mask),
    ]
    for mode in ("gremlin", "floodfill", "tesselisk", "celmite"):
        svg, stats = vectorize_layers(img, layers, mode=mode)
        root = ET.fromstring(svg)
        group_ids = [el.attrib.get("id") for el in root if el.tag.endswith("g")]
        assert group_ids == ["circle", "diamond"]
        assert stats["layers"] == 2
        assert stats["paths"] > 0

    try:
        vectorize_layers(img, layers, mode="canny")
        raise AssertionError("Expected ValueError for unsupported layer mode 'canny'")
    except ValueError:
        pass


def test_tesselisk_engine_valid_svg() -> None:
    import cv2

    img = _make_synthetic_image()
    svg, stats = vectorize_tesselisk(img, TesseliskOptions(merge_delta_e=4.5, bridge_radius=6, residual_passes=2))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["engine"] == "tesselisk"
    assert stats["paths"] > 0
    assert stats["colors"] >= 2
    group_ids = [el.attrib.get("id") for el in root if el.tag.endswith("g")]
    assert len(group_ids) >= 1

    # Cutout (disjoint fabrication) mode
    svg_cut, stats_cut = vectorize_tesselisk(img, TesseliskOptions(cutout=True))
    assert ET.fromstring(svg_cut).tag.endswith("svg")
    assert stats_cut["cutout"] is True
    assert stats_cut["paths"] > 0

    # Masked & empty-mask handling + fast preview
    mask = np.zeros((160, 160), dtype=bool)
    cv2.circle(mask.view(np.uint8), (80, 80), 48, 1, -1)
    svg_m, stats_m = vectorize_tesselisk(img, TesseliskOptions(), fg_mask=mask)
    assert ET.fromstring(svg_m).tag.endswith("svg")


def test_celmite_engine_valid_svg() -> None:
    import cv2

    img = _make_synthetic_image()
    svg, stats = vectorize_celmite(img, CelmiteOptions())
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["engine"] == "celmite"
    assert stats["paths"] > 0
    assert stats["colors"] >= 2
    assert stats["layers"] >= 1

    # Volume track & masked foreground
    mask = np.zeros((160, 160), dtype=bool)
    cv2.circle(mask.view(np.uint8), (80, 80), 48, 1, -1)
    svg_m, stats_m = vectorize_celmite(img, CelmiteOptions(track="volume"), fg_mask=mask)
    assert ET.fromstring(svg_m).tag.endswith("svg")
    assert stats_m["paths"] > 0
    assert stats_m["background"] == "transparent"

    prev = preview_celmite(img)
    assert prev.shape == img.shape
    assert stats_m["paths"] > 0

    empty = np.zeros((160, 160), dtype=bool)
    _, stats_empty = vectorize_tesselisk(img, TesseliskOptions(), fg_mask=empty)
    assert stats_empty["paths"] == 0

    prev = preview_tesselisk(img, TesseliskOptions())
    assert prev.shape == img.shape and prev.dtype == np.uint8


def test_tesselisk_amodal_bridging_and_crack_edge() -> None:
    import cv2

    # Verify crack-edge contour preserves exact 10x10 area (100.0 vs OpenCV findContours 81.0)
    sq = np.zeros((20, 20), dtype=np.uint8)
    sq[5:15, 5:15] = 255
    loops = _extract_crack_edge_contours(sq)
    assert len(loops) == 1
    pts = loops[0]
    area = 0.5 * abs(float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])))
    assert abs(area - 100.0) < 1e-6

    # Synthetic occluded scene: teal rectangle bisected by a 5px dark strap + 2px yellow highlight
    scene = np.full((140, 180, 3), 255, dtype=np.uint8)
    cv2.rectangle(scene, (25, 25), (155, 115), (155, 150, 20), -1)  # BGR teal
    cv2.line(scene, (45, 25), (135, 115), (70, 35, 25), 5)  # 5px dark navy diagonal strap
    cv2.circle(scene, (90, 70), 8, (65, 85, 240), -1)  # BGR coral dot
    cv2.line(scene, (60, 42), (110, 92), (40, 220, 255), 2)  # 2px yellow highlight

    svg, stats = vectorize_tesselisk(
        scene,
        TesseliskOptions(merge_delta_e=4.5, bridge_radius=7, residual_passes=2, residual_delta_e=4.5),
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["paths"] >= 3
    # Confirm teal base was bridged into layer-1-base
    base_groups = [el for el in root if el.tag.endswith("g") and el.attrib.get("id") == "layer-1-base"]
    assert len(base_groups) == 1 and len(list(base_groups[0])) >= 1


def test_segmenter_status_and_preprocess() -> None:
    status = is_sam_available()
    assert "installed" in status and "models_cached" in status and "hint" in status
    backends = get_backends_status()
    assert backends["cv"]["available"] is True
    assert "mobilesam" in backends and "sam3" in backends

    img = _make_synthetic_image()
    tensor, orig_size, scale = preprocess_for_encoder(img)
    assert tensor.shape == (1, 3, 1024, 1024)
    assert tensor.dtype == np.float32
    assert orig_size == (160, 160)
    assert abs(scale - 1024.0 / 160.0) < 1e-5


def test_cv_backend_prompt_box_and_auto_segment() -> None:
    img = _make_synthetic_image()
    store = get_session_store()
    sess = store.init_session(img, backend="cv")
    assert sess.backend == "cv"

    # Point inside diamond
    m_pt = store.predict_mask(sess.session_id, points=[{"x": 80, "y": 80, "label": 1}])
    assert m_pt.shape == (160, 160)
    assert int(np.count_nonzero(m_pt)) > 0

    # Box around circle
    m_box = store.predict_mask(sess.session_id, box=[25, 25, 135, 135])
    assert m_box.shape == (160, 160)
    assert int(np.count_nonzero(m_box)) > 0

    # Auto-segment & cache invalidation
    detail, segs = store.auto_segment(sess.session_id, auto_tune=True)
    assert 1 <= detail <= 10
    assert len(segs) >= 1
    assert sess.last_auto_params is not None

    # Changing threshold or punch_bg invalidates auto_candidates cache
    store.auto_segment(sess.session_id, detail=7, threshold=0.25, punch_bg=True)
    assert sess.auto_cache_key == (0.25, True)
    store.auto_segment(sess.session_id, detail=7, threshold=0.75, punch_bg=False)
    assert sess.auto_cache_key == (0.75, False)

    # Positive + negative clicks use GrabCut to isolate sub-parts cleanly
    m_sub = store.predict_mask(
        sess.session_id,
        points=[{"x": 80, "y": 80, "label": 1}, {"x": 80, "y": 40, "label": 0}],
    )
    assert 0 < int(np.count_nonzero(m_sub)) < int(np.count_nonzero(m_box))


def test_mobilesam_nonsquare_alignment() -> None:
    status = get_backends_status()["mobilesam"]
    if not (status["available"] and status["models_cached"]):
        return
    import cv2

    img = np.full((600, 1200, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (200, 100), (400, 300), (40, 80, 200), -1)
    store = get_session_store()
    sess = store.init_session(img, backend="mobilesam")
    m = store.predict_mask(sess.session_id, points=[{"x": 300, "y": 200, "label": 1}], threshold=0.5, punch_bg=False)
    ys, xs = np.where(m > 0)
    assert len(ys) > 0
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    assert abs(x0 - 200) <= 10 and abs(y0 - 100) <= 10
    assert abs(x1 - 400) <= 10 and abs(y1 - 300) <= 10


def test_segformer_and_yoloe_backends_status_and_pipeline():
    from svgder.segmenter import SegmentSessionStore, get_backends_status

    status = get_backends_status()
    assert "segformer" in status and "yoloe" in status
    for key in ("segformer", "yoloe"):
        assert "available" in status[key]
        assert "models_cached" in status[key]
        assert "tooltip" in status[key]

    # Verify SegFormer smooth bilinear logit + auto_segment + click pipeline via lightweight mock session
    store = SegmentSessionStore(max_sessions=2)
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    img[20:60, 30:90] = (40, 80, 200)
    img[60:100, 30:90] = (30, 140, 60)

    class _FakeInput:
        name = "pixel_values"

    class _FakeSegFormer:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, _feed):
            logits = np.full((1, 18, 30, 30), -5.0, dtype=np.float32)
            logits[0, 0, :, :] = 1.0  # Background
            logits[0, 4, 5:15, 7:22] = 5.0  # Upper-clothes
            logits[0, 6, 15:25, 7:22] = 5.0  # Pants
            return [logits]

    store._sf_session = _FakeSegFormer()
    sf_sess = store.init_session(img, backend="segformer")
    _, sf_segs = store.auto_segment(sf_sess.session_id, detail=5, punch_bg=True)
    sf_names = {s["name"] for s in sf_segs}
    assert "Upper-clothes" in sf_names and "Pants" in sf_names
    clicked = store.predict_mask(sf_sess.session_id, points=[{"x": 60, "y": 40, "label": 1}], punch_bg=True)
    assert np.count_nonzero(clicked) > 0


def test_param_matrix_spritesheet_islands() -> None:
    import tempfile
    from pathlib import Path
    import cv2
    from svgder.matrix import extract_foreground_islands, format_markdown_summary, run_matrix, write_csv_report

    # Synthetic 240x240 spritesheet (>85% plain white background, two 40x40 colored sprites)
    sheet = np.full((240, 240, 3), 255, dtype=np.uint8)
    cv2.rectangle(sheet, (30, 30), (70, 70), (40, 90, 220), -1)
    cv2.circle(sheet, (170, 170), 22, (200, 140, 30), -1)

    targets = extract_foreground_islands(sheet, crop_islands=False, base_name="sheet")
    assert len(targets) == 1
    assert targets[0].is_spritesheet is True
    assert targets[0].fg_fraction < 0.25

    cropped = extract_foreground_islands(sheet, crop_islands=True, max_islands=4, base_name="sheet")
    assert len(cropped) == 2

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "sheet.png"
        csv_path = Path(tmp) / "matrix.csv"
        cv2.imwrite(str(img_path), sheet)
        rows = run_matrix(
            [img_path],
            engines=["gremlin", "tesselisk"],
            quick=True,
            max_dim=240,
            pause_ms=0,
            verbose=False,
        )
        assert len(rows) > 0
        assert all("fg_diff_pct" in r and "elems" in r for r in rows)
        write_csv_report(rows, csv_path)
        assert csv_path.is_file() and csv_path.stat().st_size > 0
        md = format_markdown_summary(rows)
        assert "| sheet.png |" in md


def test_unlimited_svg_status_and_mocked_engine():
    import tempfile
    from unittest import mock
    import svgder.engines.unlimited_svg as usvg

    with tempfile.TemporaryDirectory() as empty_dir, mock.patch.dict("os.environ", {"SVGDER_MODEL_DIR": empty_dir}):
        status = usvg.is_unlimited_svg_available()
        assert "available" in status
        assert status["models_cached"] is False
        assert status["available"] is False

    class _FakeModel:
        def generate(self, *args, **kwargs):
            return None

        def infer(self, tokenizer, prompt, image_file, output_path, **kwargs):
            from pathlib import Path
            from PIL import Image

            with Image.open(image_file) as im:
                assert im.size == (2048, 2048)
            assert "<image>" in prompt
            assert Path(output_path).is_dir()
            return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"><circle cx="1024" cy="1024" r="400" fill="#ff6fb5"/></svg>'

    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    with mock.patch.object(usvg, "_get_model_and_tokenizer", return_value=(_FakeModel(), object(), "cpu")):
        svg, stats = usvg.vectorize_unlimited_svg(img, usvg.UnlimitedSVGOptions(max_new_tokens=4096))

    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert stats["engine"] == "unlimited_svg"
    assert stats["paths"] == 1
    assert root.attrib.get("width") == "240"
    assert root.attrib.get("height") == "120"
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    assert abs(vb[2] - 2048.0) < 1.0 and abs(vb[3] - 1024.0) < 1.0

    # Verify truncated SVG repair closes open container tags and drops partial trailing tags
    repaired = usvg._repair_truncated_svg(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><defs><g id="bg"><path d="M0 0'
    )
    assert repaired is not None
    repaired_root = ET.fromstring(repaired)
    assert repaired_root.tag.endswith("svg")


def test_unlimited_svg_streaming():
    import queue
    import sys
    import types
    from unittest import mock
    import svgder.engines.unlimited_svg as usvg

    class _FakeStreamer:
        def __init__(self, *args, **kwargs):
            self._q: queue.Queue[str | None] = queue.Queue()

        def push(self, text: str) -> None:
            self._q.put(text)

        def end(self) -> None:
            self._q.put(None)

        def __iter__(self):
            while True:
                item = self._q.get()
                if item is None:
                    break
                yield item

    class _FakeStreamingModel:
        def generate(self, *args, **kwargs):
            streamer = kwargs["streamer"]
            streamer.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">')
            streamer.push('<circle cx="1024" cy="1024" r="300" fill="#ff6fb5"/>')
            streamer.push('<rect x="10" y="10" width="20" height="20" fill="#50fa7b"/>')
            streamer.push("</svg>")
            streamer.end()

        def infer(self, tokenizer, prompt, image_file, output_path, **kwargs):
            self.generate(streamer=self._active_streamer) if hasattr(self, "_active_streamer") else self.generate()
            return (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
                '<circle cx="1024" cy="1024" r="300" fill="#ff6fb5"/>'
                '<rect x="10" y="10" width="20" height="20" fill="#50fa7b"/>'
                "</svg>"
            )

    fake_model = _FakeStreamingModel()
    # Patch generate so infer() triggers the monkey-patched model.generate
    def _infer(tokenizer, prompt, image_file, output_path, **kwargs):
        fake_model.generate()
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
            '<circle cx="1024" cy="1024" r="300" fill="#ff6fb5"/>'
            '<rect x="10" y="10" width="20" height="20" fill="#50fa7b"/>'
            "</svg>"
        )

    fake_model.infer = _infer  # type: ignore[method-assign]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.TextIteratorStreamer = _FakeStreamer  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = mock.MagicMock  # type: ignore[attr-defined]

    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    with (
        mock.patch.dict(sys.modules, {"transformers": fake_transformers, "torch": fake_torch}),
        mock.patch.object(usvg, "_get_model_and_tokenizer", return_value=(fake_model, object(), "cpu")),
    ):
        events = list(
            usvg.stream_unlimited_svg(
                img,
                usvg.UnlimitedSVGOptions(max_new_tokens=4096),
                throttle_sec=0.0,
            )
        )

    progress_events = [e for e in events if e["type"] == "progress"]
    done_events = [e for e in events if e["type"] == "done"]
    assert len(progress_events) >= 1
    assert len(done_events) == 1
    assert ET.fromstring(progress_events[0]["svg"]).tag.endswith("svg")
    assert done_events[0]["stats"]["paths"] == 2


if __name__ == "__main__":
    test_curve_fitting_valid_path()
    test_gremlin_engine_valid_svg()
    test_canny_engine_valid_svg()
    test_blobs_engine_valid_svg()
    test_lowpoly_engine_valid_svg()
    test_floodfill_engine_valid_svg()
    test_stringart_engine_valid_svg()
    test_masked_gremlin_and_floodfill()
    test_vectorize_layers_grouped_svg()
    test_tesselisk_engine_valid_svg()
    test_celmite_engine_valid_svg()
    test_tesselisk_amodal_bridging_and_crack_edge()
    test_segmenter_status_and_preprocess()
    test_cv_backend_prompt_box_and_auto_segment()
    test_mobilesam_nonsquare_alignment()
    test_segformer_and_yoloe_backends_status_and_pipeline()
    test_param_matrix_spritesheet_islands()
    test_unlimited_svg_status_and_mocked_engine()
    test_unlimited_svg_streaming()
    print("All SVGder tests passed!")
