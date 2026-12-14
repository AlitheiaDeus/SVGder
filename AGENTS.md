# SVGder — Agent & Developer Guide

## Architecture
- `svgder/engines/` — Six independent raster-to-SVG engines (`gremlin.py`, `canny.py`, `blobs.py`, `lowpoly.py`, `floodfill.py`, `stringart.py`).
  - `gremlin.py` and `floodfill.py` accept `fg_mask: np.ndarray | None` for masked/layered vectorization.
- `svgder/curves.py` — Contour extraction & Schneider cubic Bezier fitting (pure Python/NumPy with optional Rust `curves-rs` sidecar).
- `svgder/layers.py` — Multi-layer `<g id="...">` SVG assembler (`vectorize_layers`), restricted to mask-aware engines (`gremlin`, `floodfill`).
- `svgder/segmenter.py` — Multi-backend interactive segmenter (`cv` default, optional `mobilesam`, optional `sam3`) with bounded LRU session cache (`SegmentSessionStore`).
- `svgder/server.py` & `svgder/static/index.html` — FastAPI Studio backend & single-file web UI (includes the `Segment & Layer Studio` modal).
- `native/` — Optional Rust sidecars (`stringart-rs`, `blobs-rs`, `curves-rs`).

## Commands
- **Run tests:** `.venv\Scripts\python.exe -m tests.test_svgder`
- **Launch Studio:** `.venv\Scripts\python.exe -m svgder --serve --port 8765`
- **Install optional extras:** `uv sync --extra segment` (MobileSAM) or `uv sync --extra sam3` + `.venv\Scripts\python.exe -m svgder --download-sam3` (SAM 3 weights).

## Invariants
- Keep base `pyproject.toml` dependencies ML-free (`onnxruntime` and `tokenizers` must remain optional extras with lazy imports).
- Never auto-download multi-GB model weights inside an HTTP request handler; use explicit CLI commands (`--download-sam3`).
- `vectorize_layers` must only dispatch to mask-aware engines (`SUPPORTED_LAYER_MODES`).
