"""Multi-backend interactive segmenter: CV, MobileSAM, SAM 3, SegFormer, and YOLOE."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import threading
import urllib.request
import uuid

import cv2
import numpy as np

from svgder.engines.floodfill import FloodFillOptions, _compute_floodfill_labels

ENCODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
DECODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx"
ENCODER_FILENAME = "mobile_sam_image_encoder.onnx"
DECODER_FILENAME = "sam_mask_decoder_multi.onnx"

SAM3_REPO = "https://huggingface.co/wkentaro/sam3-onnx-models/resolve/main"
SAM3_URLS = {
    "sam3_image_encoder.onnx": f"{SAM3_REPO}/sam3_image_encoder.onnx",
    "sam3_image_encoder.onnx.data": f"{SAM3_REPO}/sam3_image_encoder.onnx.data",
    "sam3_language_encoder.onnx": f"{SAM3_REPO}/sam3_language_encoder.onnx",
    "sam3_language_encoder.onnx.data": f"{SAM3_REPO}/sam3_language_encoder.onnx.data",
    "sam3_decoder.onnx": f"{SAM3_REPO}/sam3_decoder.onnx",
    "sam3_decoder.onnx.data": f"{SAM3_REPO}/sam3_decoder.onnx.data",
    "tokenizer.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/tokenizer.json",
}

SEGFORMER_URL = "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model.onnx"
SEGFORMER_FILENAME = "segformer_b2_clothes.onnx"
SEGFORMER_CLASSES = (
    "Background", "Hat", "Hair", "Sunglasses", "Upper-clothes",
    "Skirt", "Pants", "Dress", "Belt", "Left-shoe", "Right-shoe",
    "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf",
)

YOLOE_MODEL_NAME = "yoloe-26s-seg.pt"
YOLOE_DEFAULT_PROMPTS = [
    "helmet", "hat", "glasses", "goggles", "mask",
    "jacket", "shirt", "vest", "coat", "pants", "belt",
    "glove", "boots", "sneakers", "backpack", "bag",
    "necklace", "watch", "axe", "knife", "rifle", "gun",
    "shield", "pole", "wrench", "pad", "scarf",
]

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def get_model_cache_dir() -> Path:
    env_dir = os.environ.get("SVGDER_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "svgder" / "models"


def get_backends_status() -> dict:
    """Return availability and tooltip hints for CV, MobileSAM, SAM 3, SegFormer, and YOLOE."""
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    has_tok = importlib.util.find_spec("tokenizers") is not None
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    cache_dir = get_model_cache_dir()

    ms_cached = (cache_dir / ENCODER_FILENAME).is_file() and (cache_dir / DECODER_FILENAME).is_file()
    sam3_dir = cache_dir / "sam3"
    sam3_cached = all((sam3_dir / fname).is_file() for fname in SAM3_URLS)
    sf_cached = (cache_dir / "segformer" / SEGFORMER_FILENAME).is_file()
    yoloe_cached = (cache_dir / "yoloe" / YOLOE_MODEL_NAME).is_file()

    return {
        "cv": {
            "available": True,
            "models_cached": True,
            "tooltip": "Built-in OpenCV (edge-barrier floodfill & GrabCut)",
        },
        "mobilesam": {
            "available": has_ort,
            "models_cached": ms_cached,
            "tooltip": (
                "Ready"
                if has_ort and ms_cached
                else (
                    "MobileSAM ONNX (~40 MB weights download on first use)"
                    if has_ort
                    else "Requires: uv sync --extra segment"
                )
            ),
        },
        "sam3": {
            "available": has_ort and has_tok and sam3_cached,
            "models_cached": sam3_cached,
            "tooltip": (
                "Ready (text + point/box prompts)"
                if has_ort and has_tok and sam3_cached
                else (
                    "Run: python -m svgder --download-sam3 (~3.5 GB)"
                    if has_ort and has_tok
                    else "Requires: uv sync --extra sam3"
                )
            ),
        },
        "segformer": {
            "available": has_ort,
            "models_cached": sf_cached,
            "tooltip": (
                "Ready (18-class body & clothes parser)"
                if has_ort and sf_cached
                else (
                    "SegFormer ONNX (~110 MB weights download on first use)"
                    if has_ort
                    else "Requires: uv sync --extra segformer"
                )
            ),
        },
        "yoloe": {
            "available": has_ort and has_ultralytics,
            "models_cached": yoloe_cached and ms_cached,
            "tooltip": (
                "Ready (YOLOE -> MobileSAM text + auto-parts)"
                if has_ort and has_ultralytics and yoloe_cached and ms_cached
                else (
                    "YOLOE -> MobileSAM (~270 MB weights download on first use)"
                    if has_ort and has_ultralytics
                    else "Requires: uv sync --extra yoloe"
                )
            ),
        },
    }


def is_sam_available() -> dict:
    """Backwards-compatible status summary including all backends."""
    backends = get_backends_status()
    ms = backends["mobilesam"]
    return {
        "installed": ms["available"],
        "models_cached": ms["models_cached"],
        "cache_dir": str(get_model_cache_dir()),
        "hint": ms["tooltip"],
        "backends": backends,
    }


def _download_file(url: str, dest: Path, verbose: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "SVGder/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -1
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if verbose and total > 0:
                    pct = int((done * 100) / total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        print(f"  {dest.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def ensure_sam_models() -> tuple[Path, Path]:
    cache_dir = get_model_cache_dir()
    enc_path = cache_dir / ENCODER_FILENAME
    dec_path = cache_dir / DECODER_FILENAME
    if not enc_path.is_file():
        _download_file(ENCODER_URL, enc_path)
    if not dec_path.is_file():
        _download_file(DECODER_URL, dec_path)
    return enc_path, dec_path


def ensure_segformer_model() -> Path:
    sf_path = get_model_cache_dir() / "segformer" / SEGFORMER_FILENAME
    if not sf_path.is_file():
        _download_file(SEGFORMER_URL, sf_path)
    return sf_path


def download_sam3_models(verbose: bool = True) -> dict[str, Path]:
    """Explicitly download SAM 3 ONNX weights (~3.5 GB) via CLI."""
    sam3_dir = get_model_cache_dir() / "sam3"
    paths: dict[str, Path] = {}
    for fname, url in SAM3_URLS.items():
        p = sam3_dir / fname
        if p.is_file():
            if verbose:
                print(f"[cached] {fname}")
        else:
            if verbose:
                print(f"[downloading] {fname} ...")
            _download_file(url, p, verbose=verbose)
        paths[fname] = p
    return paths


def get_cached_sam3_paths() -> dict[str, Path]:
    sam3_dir = get_model_cache_dir() / "sam3"
    paths = {fname: sam3_dir / fname for fname in SAM3_URLS}
    if not all(p.is_file() for p in paths.values()):
        raise RuntimeError("SAM 3 weights not downloaded. Run: python -m svgder --download-sam3")
    return paths


def preprocess_for_encoder(image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int], float]:
    """Resize longest side to 1024, ImageNet-normalize, and zero-pad bottom/right to 1024x1024 NCHW."""
    h, w = image_bgr.shape[:2]
    scale = 1024.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    normalized = (resized - _IMAGENET_MEAN) / _IMAGENET_STD

    padded = np.zeros((1024, 1024, 3), dtype=np.float32)
    padded[:new_h, :new_w, :] = normalized
    nchw = np.transpose(padded, (2, 0, 1))[None, ...].astype(np.float32)
    return nchw, (h, w), scale


def _compute_border_bg_mask(image_bgr: np.ndarray, tol: float = 12.0) -> np.ndarray | None:
    """Return boolean mask of border-connected background pixels in CIE Lab, or None."""
    h, w = image_bgr.shape[:2]
    m = min(8, max(0, min(h, w) // 40))
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.vstack([lab[m, :], lab[h - 1 - m, :], lab[:, m], lab[:, w - 1 - m]])
    med = np.median(border, axis=0)
    if float(np.mean(np.linalg.norm(border - med, axis=1) < tol)) < 0.55:
        return None
    dist = np.linalg.norm(lab - med[None, None, :], axis=2)
    candidate = (dist <= tol).astype(np.uint8) * 255
    _, labels = cv2.connectedComponents(candidate, connectivity=4)
    border_labels = set(np.unique(labels[m, :]).tolist())
    border_labels.update(np.unique(labels[h - 1 - m, :]).tolist())
    border_labels.update(np.unique(labels[:, m]).tolist())
    border_labels.update(np.unique(labels[:, w - 1 - m]).tolist())
    border_labels.discard(0)
    if not border_labels:
        return None
    return np.isin(labels, list(border_labels))


@dataclass
class SegmentSession:
    session_id: str
    backend: str
    image_bgr: np.ndarray
    embedding: np.ndarray | None
    orig_size: tuple[int, int]  # (h, w)
    scale: float
    bg_mask: np.ndarray | None = None
    cv_labels: np.ndarray | None = None
    cv_auto_labels: np.ndarray | None = None
    auto_candidates: list[tuple[int, np.ndarray]] | None = None
    auto_cache_key: tuple[float, bool] | None = None
    last_auto_params: tuple[int, float, bool] | None = None
    sam3_feats: dict[str, np.ndarray] | None = None
    segformer_pred: np.ndarray | None = None


class SegmentSessionStore:
    """Thread-safe bounded LRU cache for CV, MobileSAM, SAM 3, SegFormer, and YOLOE sessions."""

    def __init__(self, max_sessions: int = 4) -> None:
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, SegmentSession] = OrderedDict()
        self._lock = threading.Lock()
        self._ms_encoder = None
        self._ms_decoder = None
        self._sam3_sessions: dict[str, object] | None = None
        self._sam3_tokenizer = None
        self._sf_session = None
        self._yoloe_model = None

    def _get_mobilesam(self):
        if self._ms_encoder is not None and self._ms_decoder is not None:
            return self._ms_encoder, self._ms_decoder
        if importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError("onnxruntime is not installed. Run: uv sync --extra segment")
        import onnxruntime as ort

        enc_path, dec_path = ensure_sam_models()
        opts = ort.SessionOptions()
        self._ms_encoder = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._ms_decoder = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        return self._ms_encoder, self._ms_decoder

    def _get_sam3(self):
        if self._sam3_sessions is not None and self._sam3_tokenizer is not None:
            return self._sam3_sessions, self._sam3_tokenizer
        if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("tokenizers") is None:
            raise RuntimeError("SAM 3 requires onnxruntime and tokenizers. Run: uv sync --extra sam3")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        paths = get_cached_sam3_paths()
        opts = ort.SessionOptions()
        providers = ["CPUExecutionProvider"]
        self._sam3_sessions = {
            "image_encoder": ort.InferenceSession(str(paths["sam3_image_encoder.onnx"]), sess_options=opts, providers=providers),
            "language_encoder": ort.InferenceSession(str(paths["sam3_language_encoder.onnx"]), sess_options=opts, providers=providers),
            "decoder": ort.InferenceSession(str(paths["sam3_decoder.onnx"]), sess_options=opts, providers=providers),
        }
        self._sam3_tokenizer = Tokenizer.from_file(str(paths["tokenizer.json"]))
        return self._sam3_sessions, self._sam3_tokenizer

    def _get_segformer(self):
        if self._sf_session is not None:
            return self._sf_session
        if importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError("onnxruntime is not installed. Run: uv sync --extra segformer")
        import onnxruntime as ort

        sf_path = ensure_segformer_model()
        self._sf_session = ort.InferenceSession(str(sf_path), providers=["CPUExecutionProvider"])
        return self._sf_session

    def _get_yoloe(self):
        if self._yoloe_model is not None:
            return self._yoloe_model
        if importlib.util.find_spec("ultralytics") is None:
            raise RuntimeError("ultralytics is not installed. Run: uv sync --extra yoloe")
        yoloe_dir = get_model_cache_dir() / "yoloe"
        yoloe_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yoloe_dir))
        from ultralytics import YOLOE

        model_path = yoloe_dir / YOLOE_MODEL_NAME
        self._yoloe_model = YOLOE(str(model_path if model_path.is_file() else model_path))
        return self._yoloe_model

    def _encode_sam3(self, image_bgr: np.ndarray) -> dict[str, np.ndarray]:
        sessions, _ = self._get_sam3()
        enc = sessions["image_encoder"]
        rgb_1008 = cv2.resize(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            (1008, 1008),
            interpolation=cv2.INTER_LINEAR,
        )
        tensor = np.transpose(rgb_1008, (2, 0, 1)).astype(np.uint8)
        outs = enc.run(None, {enc.get_inputs()[0].name: tensor})
        return {meta.name: val for meta, val in zip(enc.get_outputs(), outs)}

    def _encode_mobilesam(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        encoder, _ = self._get_mobilesam()
        h, w = image_bgr.shape[:2]
        scale = 1024.0 / max(h, w)
        enc_input = encoder.get_inputs()[0]
        if len(enc_input.shape) == 3:
            # Acly/MobileSAM 3D encoder expects 1024x1024 top-left padded raw RGB float32
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            tensor = np.zeros((1024, 1024, 3), dtype=np.float32)
            tensor[:new_h, :new_w, :] = resized
        else:
            tensor, _, scale = preprocess_for_encoder(image_bgr)
        embedding = encoder.run(None, {enc_input.name: tensor})[0]
        return embedding, scale

    def init_session(self, image_bgr: np.ndarray, backend: str = "cv") -> SegmentSession:
        if backend not in ("cv", "mobilesam", "sam3", "segformer", "yoloe"):
            raise ValueError(f"Unsupported segmentation backend: {backend}")

        with self._lock:
            h, w = image_bgr.shape[:2]
            scale = 1024.0 / max(h, w)
            embedding = None
            sam3_feats = None

            if backend in ("mobilesam", "yoloe"):
                embedding, scale = self._encode_mobilesam(image_bgr)
            elif backend == "sam3":
                sam3_feats = self._encode_sam3(image_bgr)
            elif backend == "segformer":
                self._get_segformer()

            sid = uuid.uuid4().hex[:12]
            sess = SegmentSession(
                session_id=sid,
                backend=backend,
                image_bgr=image_bgr,
                embedding=embedding,
                orig_size=(h, w),
                scale=scale,
                bg_mask=_compute_border_bg_mask(image_bgr),
                sam3_feats=sam3_feats,
            )
            self._sessions[sid] = sess
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return sess

    def get_session(self, session_id: str) -> SegmentSession | None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                self._sessions.move_to_end(session_id)
            return sess

    def _ensure_cv_labels(self, sess: SegmentSession) -> np.ndarray:
        if sess.cv_labels is None:
            labels, _, _ = _compute_floodfill_labels(
                sess.image_bgr,
                FloodFillOptions(color_tolerance=18.0, edge_sensitivity=26.0, min_area=24.0),
            )
            sess.cv_labels = labels
        return sess.cv_labels

    def _predict_cv(
        self,
        sess: SegmentSession,
        points: list[dict] | None,
        box: list[float] | None,
        punch_bg: bool,
    ) -> np.ndarray:
        h, w = sess.orig_size
        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            rx = max(0, min(w - 2, min(x0, x1)))
            ry = max(0, min(h - 2, min(y0, y1)))
            rw = max(2, min(w - rx, abs(x1 - x0)))
            rh = max(2, min(h - ry, abs(y1 - y0)))
            if punch_bg and sess.bg_mask is not None and not points:
                # Uniform-background sheet: everything inside the box not connected to outer BG
                binary = np.zeros((h, w), dtype=bool)
                binary[ry : ry + rh, rx : rx + rw] = ~sess.bg_mask[ry : ry + rh, rx : rx + rw]
                return binary.astype(np.uint8) * 255
            gc_mask = np.zeros((h, w), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(sess.image_bgr, gc_mask, (rx, ry, rw, rh), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)

            if points:
                for pt in points:
                    px = int(np.clip(pt["x"], 0, w - 1))
                    py = int(np.clip(pt["y"], 0, h - 1))
                    val = cv2.GC_FGD if int(pt.get("label", 1)) == 1 else cv2.GC_BGD
                    cv2.circle(gc_mask, (px, py), 4, val, -1)
                cv2.grabCut(sess.image_bgr, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)

            binary = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        else:
            has_pos = any(int(p.get("label", 1)) == 1 for p in (points or []))
            has_neg = any(int(p.get("label", 1)) == 0 for p in (points or []))

            if has_pos and has_neg:
                # Positive + negative clicks: use GrabCut seeded with fg/bg scribbles for clean sub-parts
                gc_mask = np.full((h, w), cv2.GC_PR_FGD, dtype=np.uint8)
                clicked_bg = bool(
                    punch_bg
                    and sess.bg_mask is not None
                    and any(
                        int(pt.get("label", 1)) == 1
                        and sess.bg_mask[int(np.clip(pt["y"], 0, h - 1)), int(np.clip(pt["x"], 0, w - 1))]
                        for pt in (points or [])
                    )
                )
                if punch_bg and sess.bg_mask is not None and not clicked_bg:
                    gc_mask[sess.bg_mask] = cv2.GC_BGD
                rad = max(4, min(14, min(h, w) // 100))
                for pt in points or []:
                    px = int(np.clip(pt["x"], 0, w - 1))
                    py = int(np.clip(pt["y"], 0, h - 1))
                    val = cv2.GC_FGD if int(pt.get("label", 1)) == 1 else cv2.GC_BGD
                    cv2.circle(gc_mask, (px, py), rad, val, -1)
                bgd_model = np.zeros((1, 65), dtype=np.float64)
                fgd_model = np.zeros((1, 65), dtype=np.float64)
                cv2.grabCut(sess.image_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                binary = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
            else:
                # Positive-only clicks: grab whole character island on multi-island sheets,
                # or merged CV sub-parts on single-character / non-uniform-bg images.
                if punch_bg and sess.bg_mask is not None:
                    fg_u8 = (~sess.bg_mask).astype(np.uint8)
                    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
                    min_island = max(64, int(h * w * 0.002))
                    n_islands = sum(1 for a in stats[1:, cv2.CC_STAT_AREA] if int(a) >= min_island)
                    if n_islands > 1:
                        picked_ccs: set[int] = set()
                        for pt in points or []:
                            px = int(np.clip(pt["x"], 0, w - 1))
                            py = int(np.clip(pt["y"], 0, h - 1))
                            cid = int(cc_labels[py, px])
                            if cid > 0 and int(stats[cid, cv2.CC_STAT_AREA]) < int(h * w * 0.55):
                                picked_ccs.add(cid)
                        if picked_ccs:
                            binary = np.isin(cc_labels, list(picked_ccs))
                            return binary.astype(np.uint8) * 255

                lmap = sess.cv_auto_labels if sess.cv_auto_labels is not None else self._get_cv_auto_labels(sess, punch_bg=punch_bg)
                fg_mask = ~sess.bg_mask if (punch_bg and sess.bg_mask is not None) else None
                merged_segs = self._merge_cv_regions(
                    lmap,
                    min_px=max(40, int(h * w * 0.018 * (0.72 ** 4))),
                    max_px=int(h * w * 0.65),
                    fg_mask=fg_mask,
                )
                binary = np.zeros((h, w), dtype=bool)
                for seg in merged_segs:
                    sm = seg["mask"] > 0
                    if any(
                        int(pt.get("label", 1)) == 1
                        and sm[int(np.clip(pt["y"], 0, h - 1)), int(np.clip(pt["x"], 0, w - 1))]
                        for pt in (points or [])
                    ):
                        binary |= sm

        if punch_bg and sess.bg_mask is not None:
            clicked_bg = any(
                int(pt.get("label", 1)) == 1
                and sess.bg_mask[int(np.clip(pt["y"], 0, h - 1)), int(np.clip(pt["x"], 0, w - 1))]
                for pt in (points or [])
            )
            if not clicked_bg:
                binary &= ~sess.bg_mask
        return binary.astype(np.uint8) * 255

    def predict_mask(
        self,
        session_id: str,
        points: list[dict] | None = None,
        box: list[float] | None = None,
        threshold: float = 0.25,
        punch_bg: bool = True,
    ) -> np.ndarray:
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError(f"Segment session not found or expired: {session_id}")

        if sess.backend == "cv":
            return self._predict_cv(sess, points, box, punch_bg=punch_bg)

        if sess.backend == "segformer":
            return self._predict_segformer(sess, points, box, punch_bg=punch_bg)

        if sess.backend == "sam3":
            h, w = sess.orig_size
            orig_box = box
            if box is None and points:
                xs = [float(p["x"]) for p in points]
                ys = [float(p["y"]) for p in points]
                pad = max(16.0, min(h, w) * 0.04)
                box = [max(0.0, min(xs) - pad), max(0.0, min(ys) - pad), min(float(w - 1), max(xs) + pad), min(float(h - 1), max(ys) + pad)]
            if box is None:
                raise ValueError("Provide a box or point for SAM 3.")
            binary = self._run_sam3_decode(sess, prompt_text="visual", box=box, score_thresh=0.15)
            if orig_box is not None and len(orig_box) == 4:
                bx0, by0, bx1, by1 = [int(round(v)) for v in orig_box]
                clip = np.zeros((h, w), dtype=bool)
                clip[max(0, min(by0, by1) - 8) : min(h, max(by0, by1) + 8), max(0, min(bx0, bx1) - 8) : min(w, max(bx0, bx1) + 8)] = True
                binary &= clip
            if punch_bg and sess.bg_mask is not None:
                binary &= ~sess.bg_mask
            return binary.astype(np.uint8) * 255

        with self._lock:
            _, decoder = self._get_mobilesam()

        h, w = sess.orig_size
        coords: list[list[float]] = []
        labels: list[float] = []

        for pt in points or []:
            px = float(np.clip(pt["x"], 0, w - 1)) * sess.scale
            py = float(np.clip(pt["y"], 0, h - 1)) * sess.scale
            coords.append([px, py])
            labels.append(float(pt.get("label", 1)))

        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = [float(v) for v in box]
            coords.append([float(np.clip(min(x0, x1), 0, w - 1)) * sess.scale, float(np.clip(min(y0, y1), 0, h - 1)) * sess.scale])
            labels.append(2.0)
            coords.append([float(np.clip(max(x0, x1), 0, w - 1)) * sess.scale, float(np.clip(max(y0, y1), 0, h - 1)) * sess.scale])
            labels.append(3.0)
        else:
            coords.append([0.0, 0.0])
            labels.append(-1.0)

        if not coords:
            raise ValueError("Provide at least one point or bounding box.")

        feed = {
            "image_embeddings": sess.embedding,
            "point_coords": np.array([coords], dtype=np.float32),
            "point_labels": np.array([labels], dtype=np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros((1,), dtype=np.float32),
            "orig_im_size": np.array([h, w], dtype=np.float32),
        }
        valid_names = {inp.name for inp in decoder.get_inputs()}
        outputs = decoder.run(None, {k: v for k, v in feed.items() if k in valid_names})
        masks = outputs[0]
        iou_preds = outputs[1] if len(outputs) > 1 else None

        best_idx = 0
        if iou_preds is not None and iou_preds.ndim == 2 and iou_preds.shape[1] > 1:
            best_idx = int(np.argmax(iou_preds[0]))

        raw_mask = masks[0, best_idx]
        if raw_mask.shape != (h, w):
            raw_mask = cv2.resize(raw_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        binary = raw_mask > float(threshold)
        if box is not None and len(box) == 4:
            bx0, by0, bx1, by1 = [int(round(v)) for v in box]
            clip = np.zeros((h, w), dtype=bool)
            clip[max(0, min(by0, by1) - 8) : min(h, max(by0, by1) + 8), max(0, min(bx0, bx1) - 8) : min(w, max(bx0, bx1) + 8)] = True
            binary &= clip
        if punch_bg and sess.bg_mask is not None:
            clicked_bg = any(
                int(pt.get("label", 1)) == 1
                and sess.bg_mask[int(np.clip(pt["y"], 0, h - 1)), int(np.clip(pt["x"], 0, w - 1))]
                for pt in (points or [])
            )
            if not clicked_bg:
                binary &= ~sess.bg_mask
                # Prevent single-point SAM prompts from leaking onto disconnected characters/objects
                if box is None and points:
                    fg_u8 = (~sess.bg_mask).astype(np.uint8)
                    _, cc_labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
                    picked_ccs = {
                        int(cc_labels[int(np.clip(pt["y"], 0, h - 1)), int(np.clip(pt["x"], 0, w - 1))])
                        for pt in points
                        if int(pt.get("label", 1)) == 1
                    }
                    picked_ccs.discard(0)
                    if picked_ccs and all(int(stats[c, cv2.CC_STAT_AREA]) < int(h * w * 0.55) for c in picked_ccs):
                        binary &= np.isin(cc_labels, list(picked_ccs))

        return binary.astype(np.uint8) * 255

    def _run_sam3_decode(
        self,
        sess: SegmentSession,
        prompt_text: str,
        box: list[float] | None = None,
        score_thresh: float = 0.35,
        feats: dict[str, np.ndarray] | None = None,
        orig_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        with self._lock:
            sessions, tokenizer = self._get_sam3()
            lang_enc = sessions["language_encoder"]
            decoder = sessions["decoder"]

        h, w = orig_size if orig_size is not None else sess.orig_size
        enc = tokenizer.encode(prompt_text)
        ids = list(enc.ids[:32])
        if len(ids) < 32:
            pad_id = tokenizer.token_to_id("<|endoftext|>") or 0
            ids.extend([pad_id] * (32 - len(ids)))
        tokens = np.array([ids], dtype=np.int64)
        lang_outs = lang_enc.run(None, {lang_enc.get_inputs()[0].name: tokens})
        lang_map: dict[str, np.ndarray] = {}
        for meta, val in zip(lang_enc.get_outputs(), lang_outs):
            lang_map[meta.name] = val
            if val.dtype == np.bool_ or (val.ndim == 2 and val.shape == (1, 32)):
                lang_map["language_mask"] = val.astype(bool)
            elif val.ndim == 3 and val.shape[-1] == 256:
                lang_map["language_features"] = val.astype(np.float32)

        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = [float(v) for v in box]
            cx = ((min(x0, x1) + max(x0, x1)) * 0.5) / max(1, w)
            cy = ((min(y0, y1) + max(y0, y1)) * 0.5) / max(1, h)
            bw = max(1.0, abs(x1 - x0)) / max(1, w)
            bh = max(1.0, abs(y1 - y0)) / max(1, h)
            box_coords = np.array([[[cx, cy, bw, bh]]], dtype=np.float32)
            box_labels = np.array([[1]], dtype=np.int64)
            box_masks = np.zeros((1, 1), dtype=bool)
        else:
            box_coords = np.zeros((1, 1, 4), dtype=np.float32)
            box_labels = np.ones((1, 1), dtype=np.int64)
            box_masks = np.ones((1, 1), dtype=bool)

        dec_feed = {
            "original_height": np.array(h, dtype=np.int64),
            "original_width": np.array(w, dtype=np.int64),
            "box_coords": box_coords,
            "box_labels": box_labels,
            "box_masks": box_masks,
        }
        use_feats = feats if feats is not None else sess.sam3_feats
        if use_feats:
            dec_feed.update(use_feats)
        dec_feed.update(lang_map)

        valid_names = {inp.name for inp in decoder.get_inputs()}
        outputs = decoder.run(None, {k: v for k, v in dec_feed.items() if k in valid_names})
        out_map = {meta.name: val for meta, val in zip(decoder.get_outputs(), outputs)}
        scores = out_map.get("scores", outputs[1])
        masks = out_map.get("masks", outputs[2])

        binary = np.zeros((h, w), dtype=bool)
        if len(scores) > 0:
            keep = np.where(scores >= score_thresh)[0]
            if len(keep) == 0:
                keep = [int(np.argmax(scores))]
            for k in keep:
                m = masks[k, 0] if masks.ndim == 4 else masks[k]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                binary |= np.asarray(m, dtype=bool)
        return binary

    def _run_segformer_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Run SegFormer-B2-Clothes on a crop, bilinearly upscaling float32 logits before argmax."""
        with self._lock:
            sf_sess = self._get_segformer()
        ch, cw = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]
        logits = sf_sess.run(None, {sf_sess.get_inputs()[0].name: inp})[0][0]
        up = np.stack(
            [cv2.resize(logits[c], (cw, ch), interpolation=cv2.INTER_LINEAR) for c in range(logits.shape[0])],
            axis=0,
        )
        return np.argmax(up, axis=0).astype(np.uint8)

    def _get_fg_islands(self, sess: SegmentSession, min_ratio: float = 0.01) -> list[tuple[int, int, int, int]]:
        """Return reading-order (x0, y0, x1, y1) boxes for multi-character/object sheets."""
        if sess.bg_mask is None:
            return []
        h, w = sess.orig_size
        fg_u8 = (~sess.bg_mask).astype(np.uint8)
        num_cc, _, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        min_area = max(64, int(h * w * min_ratio))
        max_area = int(h * w * 0.55)
        islands: list[tuple[int, int, tuple[int, int, int, int]]] = []
        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[cid]
            islands.append((int(cy // max(1, h // 4)), int(cx), (x, y, x + bw, y + bh)))
        if len(islands) <= 1:
            return []
        islands.sort(key=lambda it: (it[0], it[1]))
        return [it[2] for it in islands]

    def _get_segformer_pred(self, sess: SegmentSession) -> np.ndarray:
        if sess.segformer_pred is not None:
            return sess.segformer_pred
        h, w = sess.orig_size
        islands = self._get_fg_islands(sess, min_ratio=0.01)
        if islands:
            pred = np.zeros((h, w), dtype=np.uint8)
            pad = 24
            for x0, y0, x1, y1 in islands:
                cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
                crop_pred = self._run_segformer_crop(sess.image_bgr[cy0:cy1, cx0:cx1])
                sub = pred[cy0:cy1, cx0:cx1]
                pred[cy0:cy1, cx0:cx1] = np.where(crop_pred > 0, crop_pred, sub)
        else:
            pred = self._run_segformer_crop(sess.image_bgr)
        sess.segformer_pred = pred
        return pred

    def _predict_segformer(
        self,
        sess: SegmentSession,
        points: list[dict] | None,
        box: list[float] | None,
        punch_bg: bool = True,
    ) -> np.ndarray:
        h, w = sess.orig_size
        pred = self._get_segformer_pred(sess)
        binary = np.zeros((h, w), dtype=bool)
        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            bx0, bx1 = max(0, min(x0, x1)), min(w, max(x0, x1))
            by0, by1 = max(0, min(y0, y1)), min(h, max(y0, y1))
            sub = pred[by0:by1, bx0:bx1]
            cids, counts = np.unique(sub[sub > 0], return_counts=True)
            if len(cids) > 0:
                best_cid = int(cids[int(np.argmax(counts))])
                binary[by0:by1, bx0:bx1] = sub == best_cid
        for pt in points or []:
            px = int(np.clip(pt["x"], 0, w - 1))
            py = int(np.clip(pt["y"], 0, h - 1))
            cid = int(pred[py, px])
            if cid <= 0:
                continue
            if int(pt.get("label", 1)) == 1:
                binary |= pred == cid
            else:
                binary &= pred != cid
        if punch_bg and sess.bg_mask is not None:
            binary &= ~sess.bg_mask
        return binary.astype(np.uint8) * 255

    def _yoloe_predict_boxes(
        self,
        sess: SegmentSession,
        prompts: list[str],
        conf: float = 0.12,
    ) -> list[dict]:
        """Run YOLOE text-prompted detection (per-island on sheets) and return box+seed proposals."""
        clean_prompts = [p.strip() for p in prompts if p.strip()]
        if not clean_prompts:
            return []
        with self._lock:
            model = self._get_yoloe()
            model.set_classes(clean_prompts)

        h, w = sess.orig_size
        islands = self._get_fg_islands(sess, min_ratio=0.01)
        regions = (
            [(max(0, x0 - 24), max(0, y0 - 24), min(w, x1 + 24), min(h, y1 + 24)) for x0, y0, x1, y1 in islands]
            if islands
            else [(0, 0, w, h)]
        )

        proposals: list[dict] = []
        for idx_r, (cx0, cy0, cx1, cy1) in enumerate(regions, start=1):
            crop = sess.image_bgr[cy0:cy1, cx0:cx1]
            ch, cw = crop.shape[:2]
            with self._lock:
                res = model.predict(crop, conf=conf, verbose=False)[0]
            if res.boxes is None or res.masks is None:
                continue
            boxes = res.boxes.xyxy.cpu().tolist()
            clss = res.boxes.cls.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            masks = res.masks.data.cpu().numpy()
            for box, cid, score, m_raw in zip(boxes, clss, confs, masks):
                lbl = clean_prompts[cid] if cid < len(clean_prompts) else str(cid)
                m = cv2.resize(m_raw.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR) > 0.5
                ys_m, xs_m = np.where(m)
                pt = (
                    {"x": int(xs_m[len(xs_m) // 2]) + cx0, "y": int(ys_m[len(ys_m) // 2]) + cy0, "label": 1}
                    if len(xs_m)
                    else {"x": int((box[0] + box[2]) * 0.5) + cx0, "y": int((box[1] + box[3]) * 0.5) + cy0, "label": 1}
                )
                gbox = [float(box[0] + cx0), float(box[1] + cy0), float(box[2] + cx0), float(box[3] + cy0)]
                proposals.append({"label": lbl, "conf": float(score), "box": gbox, "pt": pt, "region": idx_r})

        proposals.sort(key=lambda it: it["conf"], reverse=True)
        return proposals

    def _refine_yoloe_proposals(
        self,
        sess: SegmentSession,
        proposals: list[dict],
        punch_bg: bool = True,
    ) -> list[dict]:
        """Refine YOLOE proposals into crisp masks using MobileSAM box+point prompts."""
        results: list[dict] = []
        seen_masks: list[np.ndarray] = []
        for idx, item in enumerate(proposals, start=1):
            m_u8 = self.predict_mask(
                sess.session_id,
                points=[item["pt"]],
                box=item["box"],
                threshold=0.0,
                punch_bg=punch_bg,
            )
            m = m_u8 > 0
            area = int(np.count_nonzero(m))
            if area < 24:
                continue
            dup = False
            for prev in seen_masks:
                inter = int(np.count_nonzero(m & prev))
                if inter > 0 and inter / max(1, int(np.count_nonzero(m | prev))) > 0.80:
                    dup = True
                    break
            if dup:
                continue
            seen_masks.append(m)
            ys_idx, xs_idx = np.where(m)
            results.append({
                "id": f"yoloe-{len(results) + 1}",
                "name": item["label"],
                "mask": m_u8,
                "area_px": area,
                "bbox": [int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max()) + 1, int(ys_idx.max()) + 1],
            })
        return results

    def predict_text_layers(
        self,
        session_id: str,
        prompts: list[str],
        threshold: float = 0.25,
        punch_bg: bool = True,
    ) -> list[dict]:
        """Run SAM 3 or YOLOE -> MobileSAM text-prompted concept segmentation."""
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError(f"Segment session not found or expired: {session_id}")
        if sess.backend == "yoloe":
            conf = max(0.05, min(0.60, 0.12 + (float(threshold) - 0.25) * 0.25))
            proposals = self._yoloe_predict_boxes(sess, prompts, conf=conf)
            return self._refine_yoloe_proposals(sess, proposals, punch_bg=punch_bg)
        if sess.backend != "sam3":
            raise ValueError("Text-prompted layers require the SAM 3 or YOLOE backend.")

        h, w = sess.orig_size
        score_thresh = max(0.1, min(0.8, 0.35 + float(threshold) * 0.1))
        clean_prompts = [p.strip() for p in prompts if p.strip()]
        if not clean_prompts:
            return []

        islands = self._get_fg_islands(sess, min_ratio=0.01)
        if islands:
            region_data: list[tuple[tuple[int, int, int, int], dict[str, np.ndarray], tuple[int, int]]] = []
            for x0, y0, x1, y1 in islands:
                cx0, cy0 = max(0, x0 - 24), max(0, y0 - 24)
                cx1, cy1 = min(w, x1 + 24), min(h, y1 + 24)
                crop = sess.image_bgr[cy0:cy1, cx0:cx1]
                with self._lock:
                    c_feats = self._encode_sam3(crop)
                region_data.append(((cx0, cy0, cx1, cy1), c_feats, crop.shape[:2]))
        else:
            region_data = [((0, 0, w, h), sess.sam3_feats or {}, (h, w))]

        results: list[dict] = []
        seen_masks: list[np.ndarray] = []
        for idx, clean in enumerate(clean_prompts, start=1):
            binary = np.zeros((h, w), dtype=bool)
            for (cx0, cy0, cx1, cy1), r_feats, r_size in region_data:
                sub = self._run_sam3_decode(
                    sess,
                    prompt_text=clean,
                    box=None,
                    score_thresh=score_thresh,
                    feats=r_feats,
                    orig_size=r_size,
                )
                binary[cy0:cy1, cx0:cx1] |= sub
            if punch_bg and sess.bg_mask is not None:
                binary &= ~sess.bg_mask
            area = int(np.count_nonzero(binary))
            if area == 0:
                continue
            if any(
                (inter := int(np.count_nonzero(binary & prev))) > 0
                and inter / max(1, int(np.count_nonzero(binary | prev))) > 0.90
                for prev in seen_masks
            ):
                continue
            seen_masks.append(binary)
            ys_idx, xs_idx = np.where(binary)
            results.append({
                "id": f"sam3-{idx}",
                "name": clean,
                "mask": binary.astype(np.uint8) * 255,
                "area_px": area,
                "bbox": [int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max()) + 1, int(ys_idx.max()) + 1],
            })
        return results

    def _get_cv_auto_labels(self, sess: SegmentSession, punch_bg: bool) -> np.ndarray:
        """Compute and cache fine-grained floodfill labels for CV auto-segmentation."""
        fg_mask = ~sess.bg_mask if (punch_bg and sess.bg_mask is not None) else None
        labels, _, _ = _compute_floodfill_labels(
            sess.image_bgr,
            FloodFillOptions(color_tolerance=12.0, edge_sensitivity=16.0, min_area=32.0),
            fg_mask=fg_mask,
        )
        lmap = labels.astype(np.int32, copy=True)
        if fg_mask is not None:
            lmap[~fg_mask] = 0
            # Assign any tiny unlabeled foreground pixels to adjacent floodfill regions
            missing = fg_mask & (lmap == 0)
            for _ in range(16):
                if not np.any(missing):
                    break
                nbr = np.zeros_like(lmap)
                nbr[:, 1:] = np.where(lmap[:, :-1] > 0, lmap[:, :-1], nbr[:, 1:])
                nbr[:, :-1] = np.where((nbr[:, :-1] == 0) & (lmap[:, 1:] > 0), lmap[:, 1:], nbr[:, :-1])
                nbr[1:, :] = np.where((nbr[1:, :] == 0) & (lmap[:-1, :] > 0), lmap[:-1, :], nbr[1:, :])
                nbr[:-1, :] = np.where((nbr[:-1, :] == 0) & (lmap[1:, :] > 0), lmap[1:, :], nbr[:-1, :])
                fill = missing & (nbr > 0)
                if not np.any(fill):
                    break
                lmap[fill] = nbr[fill]
                missing &= ~fill
        sess.cv_auto_labels = lmap
        return lmap

    @staticmethod
    def _merge_cv_regions(
        lmap: np.ndarray,
        min_px: int,
        max_px: int,
        fg_mask: np.ndarray | None,
    ) -> list[dict]:
        """Merge foreground regions smaller than min_px into their largest touching neighbor."""
        h, w = lmap.shape
        n_lbl = int(lmap.max())
        if n_lbl <= 0:
            return []

        areas = np.bincount(lmap.ravel(), minlength=n_lbl + 1)
        h_diff = (lmap[:, :-1] != lmap[:, 1:]) & (lmap[:, :-1] > 0) & (lmap[:, 1:] > 0)
        v_diff = (lmap[:-1, :] != lmap[1:, :]) & (lmap[:-1, :] > 0) & (lmap[1:, :] > 0)
        u = np.concatenate([lmap[:, :-1][h_diff], lmap[:-1, :][v_diff]])
        v = np.concatenate([lmap[:, 1:][h_diff], lmap[1:, :][v_diff]])
        keys = np.unique(np.minimum(u, v).astype(np.int64) * (n_lbl + 1) + np.maximum(u, v))

        adj: dict[int, set[int]] = {}
        for k in keys.tolist():
            a, b = divmod(k, n_lbl + 1)
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

        parent = list(range(n_lbl + 1))
        size = areas.tolist()

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        heap = [(size[i], i) for i in range(1, n_lbl + 1) if 0 < size[i] < min_px]
        heapq.heapify(heap)
        while heap:
            sz, r = heapq.heappop(heap)
            r = find(r)
            if size[r] != sz or size[r] >= min_px:
                continue
            nbs = {find(nb) for nb in adj.get(r, ())}
            nbs.discard(r)
            if not nbs:
                continue
            target = max(nbs, key=lambda n: size[n])
            parent[r] = target
            size[target] += size[r]
            size[r] = 0
            t_adj = adj.setdefault(target, set())
            for nb in nbs:
                if nb != target:
                    t_adj.add(nb)
                    adj.setdefault(nb, set()).add(target)
            if size[target] < min_px:
                heapq.heappush(heap, (size[target], target))

        lut = np.array([find(i) for i in range(n_lbl + 1)], dtype=np.int32)
        merged = lut[lmap]

        # Fold any isolated tiny regions (< min_px) or remaining unassigned fg pixels into nearest kept region
        kept_ids = [i for i in range(1, n_lbl + 1) if parent[i] == i and min_px <= size[i] <= max_px]
        if kept_ids:
            kept_set = set(kept_ids)
            centroids_kept: list[tuple[int, float, float]] = []
            for kid in kept_ids:
                ys_k, xs_k = np.where(merged == kid)
                if len(ys_k):
                    centroids_kept.append((kid, float(xs_k.mean()), float(ys_k.mean())))
            orphan_ids = [i for i in range(1, n_lbl + 1) if parent[i] == i and 0 < size[i] < min_px]
            for oid in orphan_ids:
                m_o = merged == oid
                ys_o, xs_o = np.where(m_o)
                if not len(ys_o):
                    continue
                ox, oy = float(xs_o.mean()), float(ys_o.mean())
                nearest_kid = min(centroids_kept, key=lambda c: (c[1] - ox) ** 2 + (c[2] - oy) ** 2)[0]
                merged[m_o] = nearest_kid
            if fg_mask is not None:
                rem = fg_mask & (merged == 0)
                if np.any(rem):
                    num_rem, rem_cc = cv2.connectedComponents(rem.astype(np.uint8), connectivity=8)
                    for r_id in range(1, num_rem):
                        m_r = rem_cc == r_id
                        ys_r, xs_r = np.where(m_r)
                        rx, ry = float(xs_r.mean()), float(ys_r.mean())
                        nearest_kid = min(centroids_kept, key=lambda c: (c[1] - rx) ** 2 + (c[2] - ry) ** 2)[0]
                        merged[m_r] = nearest_kid
            final_ids = sorted(kept_set, key=lambda k: int(np.count_nonzero(merged == k)))
        else:
            final_ids = [i for i in range(1, n_lbl + 1) if parent[i] == i and 0 < size[i] <= max_px]
            final_ids.sort(key=lambda k: size[k])

        segments: list[dict] = []
        for lbl in final_ids:
            m = merged == lbl
            area = int(np.count_nonzero(m))
            if area == 0 or area > max_px:
                continue
            ys_idx, xs_idx = np.where(m)
            segments.append({
                "id": f"seg-{len(segments) + 1}",
                "mask": (m.astype(np.uint8) * 255),
                "area_px": area,
                "bbox": [int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max()) + 1, int(ys_idx.max()) + 1],
            })
        return segments

    def _collect_auto_candidates(
        self,
        sess: SegmentSession,
        grid_size: int = 12,
        threshold: float = 0.25,
        punch_bg: bool = True,
    ) -> list[tuple[int, np.ndarray]]:
        cache_key = (round(float(threshold), 3), bool(punch_bg))
        if sess.auto_candidates is not None and sess.auto_cache_key == cache_key:
            return sess.auto_candidates

        h, w = sess.orig_size
        candidates: list[tuple[int, np.ndarray]] = []

        if sess.backend == "cv":
            lmap = self._get_cv_auto_labels(sess, punch_bg=punch_bg)
            for lbl in np.unique(lmap):
                if lbl <= 0:
                    continue
                m = lmap == lbl
                area = int(np.count_nonzero(m))
                if area >= 24:
                    candidates.append((area, m))
            candidates.sort(key=lambda item: item[0])
            sess.auto_candidates = candidates
            sess.auto_cache_key = cache_key
            return candidates

        if sess.backend == "sam3":
            sess.auto_candidates = []
            sess.auto_cache_key = cache_key
            return []

        xs = np.linspace(w * 0.04, w * 0.96, grid_size)
        ys = np.linspace(h * 0.04, h * 0.96, grid_size)
        covered = np.zeros((h, w), dtype=bool)
        min_raw_area = max(32, int(h * w * 0.0005))

        for y in ys:
            for x in xs:
                ix, iy = int(round(x)), int(round(y))
                if sess.bg_mask is not None and sess.bg_mask[iy, ix]:
                    continue
                if covered[iy, ix]:
                    continue
                mask_u8 = self.predict_mask(
                    sess.session_id,
                    points=[{"x": ix, "y": iy, "label": 1}],
                    threshold=threshold,
                    punch_bg=punch_bg,
                )
                m = mask_u8 > 0
                # Keep only the connected component containing the probed point; skip if point isn't in mask
                _, m_cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
                pt_lbl = int(m_cc[iy, ix])
                if pt_lbl <= 0:
                    continue
                m = m_cc == pt_lbl
                if sess.bg_mask is not None:
                    # Clip strictly to the foreground island containing (ix, iy)
                    fg_u8 = (~sess.bg_mask).astype(np.uint8)
                    _, fg_cc = cv2.connectedComponents(fg_u8, connectivity=8)
                    fg_lbl = int(fg_cc[iy, ix])
                    if fg_lbl > 0:
                        m &= (fg_cc == fg_lbl)
                area = int(np.count_nonzero(m))
                if area < min_raw_area:
                    continue
                dup = False
                for _, prev in candidates:
                    inter = int(np.count_nonzero(m & prev))
                    if inter == 0:
                        continue
                    union = int(np.count_nonzero(m | prev))
                    if inter / max(1, union) > 0.72:
                        dup = True
                        break
                if not dup:
                    candidates.append((area, m))
                    if area < int(h * w * 0.25):
                        covered |= m

        if sess.backend == "mobilesam" and len(candidates) <= 2:
            # Point-only prompts on uniform-BG single characters often return the whole silhouette;
            # refine CV-merged part boxes with MobileSAM box+point prompts for clean neural sub-parts.
            lmap = self._get_cv_auto_labels(sess, punch_bg=punch_bg)
            fg_mask = ~sess.bg_mask if (punch_bg and sess.bg_mask is not None) else None
            part_min = max(40, int(h * w * 0.018 * (0.72 ** 4)))
            cv_parts = self._merge_cv_regions(lmap, min_px=part_min, max_px=int(h * w * 0.65), fg_mask=fg_mask)
            refined: list[tuple[int, np.ndarray]] = []
            for part in cv_parts:
                pm = part["mask"] > 0
                ys_p, xs_p = np.where(pm)
                if not len(ys_p):
                    continue
                mid = len(ys_p) // 2
                pt = {"x": int(xs_p[mid]), "y": int(ys_p[mid]), "label": 1}
                # Use tight box without bg_mask clipping to avoid whole-body fallback on single characters
                pred_u8 = self.predict_mask(
                    sess.session_id,
                    points=[pt],
                    box=[float(b) for b in part["bbox"]],
                    threshold=threshold,
                    punch_bg=punch_bg,
                )
                rm = pred_u8 > 0
                r_area = int(np.count_nonzero(rm))
                # If MobileSAM spilled far beyond the part box's area, keep the CV part mask
                if r_area < min_raw_area or r_area > part["area_px"] * 2.2:
                    rm = pm
                    r_area = part["area_px"]
                dup = False
                for _, prev in refined:
                    inter = int(np.count_nonzero(rm & prev))
                    if inter > 0 and inter / max(1, int(np.count_nonzero(rm | prev))) > 0.72:
                        dup = True
                        break
                if not dup:
                    refined.append((r_area, rm))
            if len(refined) > len(candidates):
                candidates = refined

        candidates.sort(key=lambda item: item[0])
        sess.auto_candidates = candidates
        sess.auto_cache_key = cache_key
        return candidates

    def auto_segment(
        self,
        session_id: str,
        detail: int = 5,
        auto_tune: bool = False,
        threshold: float = 0.25,
        punch_bg: bool = True,
    ) -> tuple[int, list[dict]]:
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError(f"Segment session not found or expired: {session_id}")

        h, w = sess.orig_size
        total_px = h * w
        tuned_punch_bg = (sess.bg_mask is not None) if auto_tune else bool(punch_bg)
        tuned_threshold = (0.5 if tuned_punch_bg else 0.0) if auto_tune else float(threshold)

        if sess.backend == "segformer":
            pred = self._get_segformer_pred(sess)
            fg_mask = ~sess.bg_mask if (tuned_punch_bg and sess.bg_mask is not None) else None
            d_clamped = 4 if auto_tune else max(1, min(10, int(detail)))
            min_px = max(32, int(total_px * (0.004 * (0.72 ** (d_clamped - 1)))))
            segs: list[dict] = []
            for cid in range(1, len(SEGFORMER_CLASSES)):
                m = pred == cid
                if fg_mask is not None:
                    m = m & fg_mask
                area = int(np.count_nonzero(m))
                if area < min_px:
                    continue
                ys_f, xs_f = np.where(m)
                segs.append({
                    "id": f"sf-{len(segs) + 1}",
                    "name": SEGFORMER_CLASSES[cid],
                    "mask": (m.astype(np.uint8) * 255),
                    "area_px": area,
                    "bbox": [int(xs_f.min()), int(ys_f.min()), int(xs_f.max()) + 1, int(ys_f.max()) + 1],
                })
            sess.last_auto_params = (d_clamped, tuned_threshold, tuned_punch_bg)
            return d_clamped, segs

        if sess.backend == "yoloe":
            conf = 0.12 if auto_tune else max(0.05, min(0.60, 0.12 + (float(tuned_threshold) - 0.25) * 0.25))
            proposals = self._yoloe_predict_boxes(sess, YOLOE_DEFAULT_PROMPTS, conf=conf)
            segs = self._refine_yoloe_proposals(sess, proposals, punch_bg=tuned_punch_bg)
            chosen_d = 5 if auto_tune else max(1, min(10, int(detail)))
            sess.last_auto_params = (chosen_d, tuned_threshold, tuned_punch_bg)
            return chosen_d, segs

        if sess.backend != "sam3" and sess.bg_mask is not None and tuned_punch_bg and (auto_tune or int(detail) <= 5):
            fg_u8 = (~sess.bg_mask).astype(np.uint8)
            num_cc, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
            min_island = max(64, int(total_px * 0.002))
            islands: list[tuple[int, int, int, np.ndarray]] = []
            for cid in range(1, num_cc):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < min_island or area > int(total_px * 0.55):
                    continue
                cx, cy = centroids[cid]
                # Sort in reading order (row-major bands)
                islands.append((int(cy // max(1, h // 4)), int(cx), area, cc_labels == cid))
            if len(islands) > 1:
                islands.sort(key=lambda it: (it[0], it[1]))
                segs = []
                for _, _, area, island_mask in islands:
                    ys_idx, xs_idx = np.where(island_mask)
                    bbox = [int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max()) + 1, int(ys_idx.max()) + 1]
                    if sess.backend == "cv":
                        m = island_mask
                    else:
                        # Refine island using backend box prompt (without bg_mask clipping so white clothes
                        # are preserved and floor shadows are cleanly excluded by the neural decoder)
                        pad = 12
                        pbox = [
                            float(max(0, bbox[0] - pad)),
                            float(max(0, bbox[1] - pad)),
                            float(min(w, bbox[2] + pad)),
                            float(min(h, bbox[3] + pad)),
                        ]
                        pred_u8 = self.predict_mask(
                            sess.session_id,
                            box=pbox,
                            threshold=tuned_threshold,
                            punch_bg=False,
                        )
                        pred_m = pred_u8 > 0
                        m = pred_m if int(np.count_nonzero(pred_m)) >= int(area * 0.35) else island_mask
                    final_area = int(np.count_nonzero(m))
                    ys_f, xs_f = np.where(m)
                    segs.append({
                        "id": f"seg-{len(segs) + 1}",
                        "mask": (m.astype(np.uint8) * 255),
                        "area_px": final_area,
                        "bbox": [int(xs_f.min()), int(ys_f.min()), int(xs_f.max()) + 1, int(ys_f.max()) + 1],
                    })
                chosen_d = 3 if auto_tune else max(1, min(10, int(detail)))
                sess.last_auto_params = (chosen_d, tuned_threshold, tuned_punch_bg)
                return chosen_d, segs

        cache_key = (round(float(tuned_threshold), 3), bool(tuned_punch_bg))
        if sess.backend == "cv":
            if sess.cv_auto_labels is None or sess.auto_cache_key != cache_key:
                self._get_cv_auto_labels(sess, punch_bg=tuned_punch_bg)
                sess.auto_cache_key = cache_key
            fg_mask = ~sess.bg_mask if (tuned_punch_bg and sess.bg_mask is not None) else None

            def _build_for_detail(d: int) -> list[dict]:
                d_clamped = max(1, min(10, int(d)))
                min_ratio = 0.018 * (0.72 ** (d_clamped - 1))
                min_px = max(40, int(total_px * min_ratio))
                max_px = int(total_px * 0.65)
                assert sess.cv_auto_labels is not None
                return self._merge_cv_regions(sess.cv_auto_labels, min_px=min_px, max_px=max_px, fg_mask=fg_mask)

            if auto_tune:
                chosen_d = 5
                sess.last_auto_params = (chosen_d, tuned_threshold, tuned_punch_bg)
                return chosen_d, _build_for_detail(chosen_d)

            chosen_d = max(1, min(10, int(detail)))
            sess.last_auto_params = (chosen_d, tuned_threshold, tuned_punch_bg)
            return chosen_d, _build_for_detail(detail)

        candidates = self._collect_auto_candidates(sess, threshold=tuned_threshold, punch_bg=tuned_punch_bg)

        def _build_for_detail(d: int) -> list[dict]:
            d_clamped = max(1, min(10, int(d)))
            min_ratio = 0.018 * (0.72 ** (d_clamped - 1))
            min_px = max(40, int(total_px * min_ratio))
            max_px = int(total_px * 0.65)

            claimed = np.zeros((h, w), dtype=bool)
            segments: list[dict] = []
            for area_raw, m in candidates:
                if area_raw > max_px:
                    continue
                exclusive = m & ~claimed
                area = int(np.count_nonzero(exclusive))
                if area < min_px:
                    continue
                claimed |= exclusive
                ys_idx, xs_idx = np.where(exclusive)
                bbox = [int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max()) + 1, int(ys_idx.max()) + 1]
                segments.append({
                    "id": f"seg-{len(segments) + 1}",
                    "mask": (exclusive.astype(np.uint8) * 255),
                    "area_px": area,
                    "bbox": bbox,
                })
            return segments

        if auto_tune:
            # Pick the coarsest detail (3..8) that still covers >= 88% of recoverable foreground
            candidates_by_d = [(d, _build_for_detail(d)) for d in range(3, 9)]
            max_cov = max((sum(s["area_px"] for s in segs) for _, segs in candidates_by_d), default=0)
            for d, segs in candidates_by_d:
                cov = sum(s["area_px"] for s in segs)
                if segs and cov >= max_cov * 0.88:
                    sess.last_auto_params = (d, tuned_threshold, tuned_punch_bg)
                    return d, segs
            sess.last_auto_params = (5, tuned_threshold, tuned_punch_bg)
            return 5, _build_for_detail(5)

        chosen_d = max(1, min(10, int(detail)))
        sess.last_auto_params = (chosen_d, tuned_threshold, tuned_punch_bg)
        return chosen_d, _build_for_detail(detail)


_GLOBAL_STORE = SegmentSessionStore(max_sessions=4)


def get_session_store() -> SegmentSessionStore:
    return _GLOBAL_STORE
