"""Unlimited SVG Engine: Semantic raster-to-SVG via Baidu's baidu/Unlimited-SVG VLM (optional extra)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
from typing import Literal
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_REPO = "baidu/Unlimited-SVG"
_REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "einops",
    "addict",
    "easydict",
    "safetensors",
    "huggingface_hub",
)
_SVG_BLOCK_RE = re.compile(r"<svg\b[^>]*>[\s\S]*?</svg>", re.IGNORECASE)
_SVG_DRAW_TAGS = {"path", "circle", "rect", "polygon", "polyline", "ellipse", "line", "text"}

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_TOKENIZER = None
_CACHED_DEVICE = "cpu"


@dataclass
class UnlimitedSVGOptions:
    max_new_tokens: int = 8192
    canvas_size: int = 2048
    pad_color: tuple[int, int, int] = (127, 127, 127)
    crop_to_aspect: bool = True
    quantize_4bit: Literal["auto", "on", "off"] = "auto"


def get_unlimited_svg_dir() -> Path:
    """Return local cache directory for Unlimited SVG weights."""
    env_dir = os.environ.get("SVGDER_MODEL_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cache" / "svgder" / "models"
    return base / "unlimited-svg"


def _has_cached_weights(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False
    return any(model_dir.glob("*.safetensors"))


def is_unlimited_svg_available() -> dict:
    """Return dependency and local weight availability for Unlimited SVG."""
    missing = [pkg for pkg in _REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
    deps_ok = len(missing) == 0
    model_dir = get_unlimited_svg_dir()
    cached = _has_cached_weights(model_dir)

    if not deps_ok:
        tooltip = f"Requires: uv sync --extra unlimited-svg (missing: {', '.join(missing)})"
    elif not cached:
        tooltip = "Run: python -m svgder --download-unlimited-svg (~6 GB)"
    else:
        tooltip = f"Ready ({MODEL_REPO})"

    return {
        "available": deps_ok and cached,
        "deps_installed": deps_ok,
        "missing_packages": missing,
        "models_cached": cached,
        "model_dir": str(model_dir),
        "tooltip": tooltip,
    }


def download_unlimited_svg_model(verbose: bool = True) -> Path:
    """Explicitly download baidu/Unlimited-SVG weights into local cache via CLI."""
    if importlib.util.find_spec("huggingface_hub") is None:
        raise RuntimeError("huggingface-hub is not installed. Run: uv sync --extra unlimited-svg")
    from huggingface_hub import snapshot_download

    model_dir = get_unlimited_svg_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"[downloading] {MODEL_REPO} -> {model_dir}", flush=True)
    snapshot_download(repo_id=MODEL_REPO, local_dir=str(model_dir))
    if verbose:
        print(f"[ready] {MODEL_REPO} cached at {model_dir}", flush=True)
    return model_dir


def _should_use_4bit(quantize_mode: str, has_cuda: bool) -> bool:
    if not has_cuda or quantize_mode == "off":
        return False
    if importlib.util.find_spec("bitsandbytes") is None:
        return False
    if quantize_mode == "on":
        return True
    import torch

    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return total_gib < 8.5


def _get_model_and_tokenizer(quantize_4bit: str = "auto"):
    """Lazily load and cache Unlimited-SVG model/tokenizer from local disk only."""
    global _CACHED_MODEL, _CACHED_TOKENIZER, _CACHED_DEVICE
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_TOKENIZER is not None:
            return _CACHED_MODEL, _CACHED_TOKENIZER, _CACHED_DEVICE

        status = is_unlimited_svg_available()
        if not status["deps_installed"]:
            raise RuntimeError(status["tooltip"])
        if not status["models_cached"]:
            raise RuntimeError(
                "Unlimited SVG weights not downloaded. Run: python -m svgder --download-unlimited-svg"
            )

        import torch
        from transformers import AutoModel, AutoTokenizer
        import transformers.modeling_utils as _tmu

        model_dir = get_unlimited_svg_dir()
        has_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if has_cuda else torch.float32
        use_4bit = _should_use_4bit(quantize_4bit, has_cuda)

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            local_files_only=True,
        )
        load_kwargs: dict = {
            "trust_remote_code": True,
            "local_files_only": True,
            "use_safetensors": True,
            "torch_dtype": dtype,
            "attn_implementation": "eager",
            "low_cpu_mem_usage": True,
        }
        if use_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["sam_model", "vision_model", "projector", "lm_head"],
            )
            load_kwargs["device_map"] = {"": 0}
        elif has_cuda:
            load_kwargs["device_map"] = "auto"

        # baidu/Unlimited-SVG ships a safetensors shard with empty metadata (`None`),
        # which triggers AttributeError/ValueError in transformers 4.46-4.47 metadata checks.
        _orig_safe_open = _tmu.safe_open

        class _SafeOpenCompat:
            def __init__(self, *args, **kwargs):
                self._ctx = _orig_safe_open(*args, **kwargs)
                self._handle = None

            def __enter__(self):
                self._handle = self._ctx.__enter__()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return self._ctx.__exit__(exc_type, exc_val, exc_tb)

            def metadata(self):
                meta = self._handle.metadata()
                return meta if meta and "format" in meta else {"format": "pt", **(meta or {})}

            def __getattr__(self, name):
                return getattr(self._handle, name)

        _tmu.safe_open = _SafeOpenCompat
        try:
            model = AutoModel.from_pretrained(str(model_dir), **load_kwargs).eval()
        finally:
            _tmu.safe_open = _orig_safe_open
        _CACHED_MODEL = model
        _CACHED_TOKENIZER = tokenizer
        _CACHED_DEVICE = "cuda:4bit" if use_4bit else ("cuda" if has_cuda else "cpu")
        return model, tokenizer, _CACHED_DEVICE


def _repair_truncated_svg(text: str) -> str | None:
    """Close open container tags if generation hit max_new_tokens before `</svg>`."""
    start = re.search(r"<svg\b[^>]*>", text, re.IGNORECASE)
    if not start:
        return None
    snippet = text[start.start():]
    # Drop trailing unclosed `<...` fragment if cut mid-tag
    last_lt = snippet.rfind("<")
    last_gt = snippet.rfind(">")
    if last_lt > last_gt:
        snippet = snippet[:last_lt]

    # Track unclosed container tags (g, defs, clipPath, mask, linearGradient, radialGradient)
    stack: list[str] = []
    for m in re.finditer(r"<(/?)([a-zA-Z_][\w:-]*)([^>]*?)(\/?)>", snippet):
        is_close, tag, _, self_close = m.groups()
        tlow = tag.lower()
        if tlow == "svg":
            continue
        if is_close:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx].lower() == tlow:
                    del stack[idx:]
                    break
        elif not self_close:
            stack.append(tag)

    closing = "".join(f"</{tag}>" for tag in reversed(stack))
    return f"{snippet}{closing}</svg>"


def _extract_svg_markup(raw_output: object, output_dir: Path) -> str:
    """Extract `<svg>...</svg>` from model.infer return value or written files."""
    candidates: list[str] = []
    if isinstance(raw_output, str):
        candidates.append(raw_output)
    for svg_file in sorted(output_dir.rglob("*.svg")):
        candidates.append(svg_file.read_text(encoding="utf-8", errors="replace"))

    for text in candidates:
        match = _SVG_BLOCK_RE.search(text)
        if match:
            return match.group(0)

    for text in candidates:
        repaired = _repair_truncated_svg(text)
        if repaired is not None:
            return repaired

    raise RuntimeError("Unlimited SVG inference completed without producing a valid <svg> block.")


def _adjust_viewbox_for_padding(
    svg_text: str,
    orig_w: int,
    orig_h: int,
    canvas_size: int,
) -> str:
    """Map square padded viewBox back to the unpadded image region when possible."""
    if orig_w == orig_h or orig_w <= 0 or orig_h <= 0:
        return svg_text

    scale = min(canvas_size / orig_w, canvas_size / orig_h)
    fit_w = orig_w * scale
    fit_h = orig_h * scale
    pad_x = (canvas_size - fit_w) * 0.5
    pad_y = (canvas_size - fit_h) * 0.5

    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text

    vb = root.attrib.get("viewBox")
    if not vb:
        return svg_text
    parts = vb.replace(",", " ").split()
    if len(parts) != 4:
        return svg_text
    try:
        vx, vy, vw, vh = (float(p) for p in parts)
    except ValueError:
        return svg_text

    if vw <= 0 or vh <= 0 or abs(vw - vh) > max(vw, vh) * 0.02:
        return svg_text

    ratio_x = vw / canvas_size
    ratio_y = vh / canvas_size
    new_vx = vx + pad_x * ratio_x
    new_vy = vy + pad_y * ratio_y
    new_vw = fit_w * ratio_x
    new_vh = fit_h * ratio_y

    root.attrib["viewBox"] = f"{new_vx:.2f} {new_vy:.2f} {new_vw:.2f} {new_vh:.2f}"
    root.attrib["width"] = str(orig_w)
    root.attrib["height"] = str(orig_h)
    return ET.tostring(root, encoding="unicode")


def _count_svg_elements(svg_text: str) -> int:
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return len(re.findall(r"<(?:path|circle|rect|polygon|polyline|ellipse|line)\b", svg_text, re.I))
    count = 0
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in _SVG_DRAW_TAGS:
            count += 1
    return count


def _prepare_padded_image(image_bgr: np.ndarray, canvas_size: int, pad_color: tuple[int, int, int]) -> Image.Image:
    """Convert BGR(A) array to RGB and pad to a square canvas preserving aspect ratio."""
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        rgba = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGBA), mode="RGBA")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    else:
        rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), mode="RGB")

    return ImageOps.pad(
        rgb,
        (canvas_size, canvas_size),
        method=Image.Resampling.BICUBIC,
        color=pad_color,
    )


def _finalize_svg(
    raw_output: object,
    tmp_path: Path,
    orig_w: int,
    orig_h: int,
    opts: UnlimitedSVGOptions,
) -> str:
    """Extract, repair, and optionally crop the generated SVG markup."""
    svg = _extract_svg_markup(raw_output, tmp_path)
    if opts.crop_to_aspect:
        svg = _adjust_viewbox_for_padding(svg, orig_w, orig_h, opts.canvas_size)
    return svg


def _build_stats(svg: str, device: str, opts: UnlimitedSVGOptions) -> dict:
    """Build standard telemetry stats dictionary for Unlimited SVG output."""
    return {
        "engine": "unlimited_svg",
        "paths": _count_svg_elements(svg),
        "device": device,
        "max_new_tokens": int(opts.max_new_tokens),
        "canvas_size": opts.canvas_size,
    }


def vectorize_unlimited_svg(
    image_bgr: np.ndarray,
    options: UnlimitedSVGOptions | None = None,
) -> tuple[str, dict]:
    """Vectorize an image semantically using Baidu's Unlimited-SVG multimodal model."""
    opts = options or UnlimitedSVGOptions()
    h, w = image_bgr.shape[:2]
    model, tokenizer, device = _get_model_and_tokenizer(opts.quantize_4bit)

    import torch

    orig_generate = model.generate

    def _greedy_generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=max(512, min(32768, int(opts.max_new_tokens))),
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
        )
        return orig_generate(*args, **kwargs)

    padded = _prepare_padded_image(image_bgr, opts.canvas_size, opts.pad_color)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "input.png"
        padded.save(input_path)

        with _MODEL_LOCK:
            model.generate = _greedy_generate
            try:
                with torch.inference_mode():
                    raw_output = model.infer(
                        tokenizer,
                        prompt="<image> SVG:",
                        image_file=str(input_path),
                        output_path=str(tmp_path),
                        base_size=opts.canvas_size,
                        image_size=opts.canvas_size,
                        crop_mode=False,
                        eval_mode=True,
                    )
            finally:
                model.generate = orig_generate

        svg = _finalize_svg(raw_output, tmp_path, w, h, opts)

    return svg, _build_stats(svg, device, opts)


def stream_unlimited_svg(
    image_bgr: np.ndarray,
    options: UnlimitedSVGOptions | None = None,
    throttle_sec: float = 0.45,
) -> Iterator[dict]:
    """Stream throttled partial SVG previews during generation, then yield final result."""
    opts = options or UnlimitedSVGOptions()
    h, w = image_bgr.shape[:2]
    model, tokenizer, device = _get_model_and_tokenizer(opts.quantize_4bit)

    import torch
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    orig_generate = model.generate

    def _streaming_generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=max(512, min(32768, int(opts.max_new_tokens))),
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
            streamer=streamer,
        )
        return orig_generate(*args, **kwargs)

    padded = _prepare_padded_image(image_bgr, opts.canvas_size, opts.pad_color)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "input.png"
        padded.save(input_path)

        result_holder: dict[str, object] = {}
        error_holder: list[BaseException] = []
        t0 = time.perf_counter()

        def _worker() -> None:
            with _MODEL_LOCK:
                model.generate = _streaming_generate
                try:
                    with torch.inference_mode():
                        result_holder["raw"] = model.infer(
                            tokenizer,
                            prompt="<image> SVG:",
                            image_file=str(input_path),
                            output_path=str(tmp_path),
                            base_size=opts.canvas_size,
                            image_size=opts.canvas_size,
                            crop_mode=False,
                            eval_mode=True,
                        )
                except BaseException as exc:  # noqa: BLE001
                    error_holder.append(exc)
                    # Unblock streamer iterator if infer fails before generate() starts
                    try:
                        streamer.end()
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    model.generate = orig_generate

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        buffer_parts: list[str] = []
        last_emit = 0.0
        for chunk in streamer:
            buffer_parts.append(chunk)
            if ">" not in chunk:
                continue
            now = time.monotonic()
            if now - last_emit < throttle_sec:
                continue
            partial = _repair_truncated_svg("".join(buffer_parts))
            if partial is None:
                continue
            if opts.crop_to_aspect:
                partial = _adjust_viewbox_for_padding(partial, w, h, opts.canvas_size)
            last_emit = now
            yield {
                "type": "progress",
                "svg": partial,
                "paths": _count_svg_elements(partial),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }

        thread.join()
        if error_holder:
            raise error_holder[0]

        svg = _finalize_svg(result_holder.get("raw"), tmp_path, w, h, opts)
        yield {
            "type": "done",
            "svg": svg,
            "stats": _build_stats(svg, device, opts),
        }
