"""PP-OCRv6 model pool.

Models are built at import time so a cold worker loads them while RunPod is
still bringing the container up, rather than on the first request. The pool
holds POOL_SIZE independent PaddleOCR instances so CONCURRENCY requests can
share one GPU without serialising on a single model.

Two things here exist for tuning rather than for serving:

* ``reconfigure()`` rebuilds the pool in place. Pool size, batch size and the
  weights themselves are constructor-level settings, so sweeping them would
  otherwise cost one 3-minute cold start per data point. Rebuilding on a warm
  worker turns a whole sweep into a single cold start.
* ``recognize(..., overrides=...)`` forwards per-call detection parameters to
  ``predict()``, which PaddleOCR 3.x accepts and documents as taking precedence
  over the constructor values.

Both are gated by the handler behind OCR_ALLOW_TUNE.
"""

from __future__ import annotations

import gc
import os
import queue
import threading
import time
from contextlib import contextmanager

import numpy as np
from PIL import Image

# Detection parameters PaddleOCR 3.x accepts on predict(). Anything outside this
# set is rejected rather than silently ignored -- a typo in a sweep script must
# not quietly measure the default twice.
PREDICT_OVERRIDES = frozenset(
    {
        "text_det_limit_side_len",
        "text_det_limit_type",
        "text_det_thresh",
        "text_det_box_thresh",
        "text_det_unclip_ratio",
        "text_rec_score_thresh",
    }
)

# Constructor-level settings. Changing any of these means rebuilding the pool.
_DEFAULTS = {
    "det_model": os.environ.get("OCR_DET_MODEL", "PP-OCRv6_medium_det"),
    "rec_model": os.environ.get("OCR_REC_MODEL", "PP-OCRv6_medium_rec"),
    "limit_side_len": int(os.environ.get("OCR_LIMIT_SIDE_LEN", "1600")),
    "limit_type": os.environ.get("OCR_LIMIT_TYPE", "max"),
    "rec_batch_size": int(os.environ.get("OCR_REC_BATCH_SIZE", "2")),
    "pool_size": max(1, int(os.environ.get("OCR_POOL_SIZE", "2"))),
    "input_max_edge": int(os.environ.get("OCR_INPUT_MAX_EDGE", "1600")),
    "input_max_pixels": int(os.environ.get("OCR_INPUT_MAX_PIXELS", "4000000")),
    "input_mode": os.environ.get("OCR_INPUT_MODE", "ndarray"),
}

# Settings baked into the PaddleOCR instances themselves. Changing any of these
# means rebuilding the pool; the rest only affect how a page is prepared, so
# they take effect on the next request without touching the models.
_CONSTRUCTOR_KEYS = frozenset(
    {"det_model", "rec_model", "limit_side_len", "limit_type", "rec_batch_size", "pool_size"}
)

DEVICE = os.environ.get("OCR_DEVICE", "gpu:0")

_config = dict(_DEFAULTS)
_pool: "queue.Queue" = queue.Queue()
# Held while the pool is being replaced, so a rebuild cannot race a borrow.
_pool_lock = threading.RLock()
_load_seconds = 0.0


def config() -> dict:
    """The settings the pool was actually built with."""
    return dict(_config)


def load_seconds() -> float:
    return _load_seconds


def _build_one(cfg: dict):
    from paddleocr import PaddleOCR

    return PaddleOCR(
        device=DEVICE,
        text_detection_model_name=cfg["det_model"],
        text_recognition_model_name=cfg["rec_model"],
        text_det_limit_side_len=cfg["limit_side_len"],
        text_det_limit_type=cfg["limit_type"],
        text_recognition_batch_size=cfg["rec_batch_size"],
        # The desktop client does not run these either; they cost time and the
        # documents this serves are already upright.
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_hpi=False,
    )


def _release_gpu_memory() -> None:
    """Return the previous pool's device memory before allocating the next one.

    A sweep rebuilds the pool a dozen times on one warm worker. Without this the
    old instances linger until Python happens to collect them, and eight medium
    models per generation is enough device memory that a later rebuild in the
    sweep would fail for reasons that have nothing to do with the config being
    measured. Best effort: if paddle ever moves this call, serving must not stop.
    """
    gc.collect()
    try:
        import paddle

        paddle.device.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print(f"empty_cache unavailable: {type(exc).__name__}: {exc}", flush=True)


def _rebuild(cfg: dict) -> float:
    """Replace the pool with instances built from cfg. Returns seconds spent."""
    global _pool, _config, _load_seconds
    started = time.perf_counter()
    _pool = queue.Queue()
    _release_gpu_memory()
    fresh: "queue.Queue" = queue.Queue()
    for index in range(cfg["pool_size"]):
        fresh.put(_build_one(cfg))
        print(f"model {index + 1}/{cfg['pool_size']} ready", flush=True)
    _pool = fresh
    _config = dict(cfg)
    _load_seconds = time.perf_counter() - started
    return _load_seconds


def warm_up() -> float:
    """Build the pool from the environment. Returns seconds spent."""
    with _pool_lock:
        return _rebuild(dict(_DEFAULTS))


def reconfigure(changes: dict) -> dict:
    """Rebuild the pool with some settings changed. Returns the new config.

    Draining happens implicitly: the old queue is dropped once the new one is in
    place, and in-flight requests keep the instance they already borrowed. They
    return it to a queue nobody reads again, so those instances become garbage
    as soon as their request finishes.
    """
    global _config, _load_seconds
    unknown = set(changes) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    with _pool_lock:
        cfg = dict(_config)
        cfg.update(changes)
        needs_rebuild = any(cfg[key] != _config[key] for key in _CONSTRUCTOR_KEYS)
        if needs_rebuild:
            _rebuild(cfg)
        else:
            _config = cfg
            _load_seconds = 0.0
        return dict(_config)


@contextmanager
def _borrow():
    with _pool_lock:
        pool = _pool
    model = pool.get()
    try:
        yield model
    finally:
        pool.put(model)


def _downscale(image: Image.Image, cfg: dict) -> tuple[Image.Image, list[int], list[int]]:
    """Match the desktop client's pre-OCR bound: <=4MP and <=1600px long edge."""
    original = [image.width, image.height]
    pixels = image.width * image.height
    longest = max(image.width, image.height)
    max_pixels = cfg["input_max_pixels"]
    max_edge = cfg["input_max_edge"]
    area_scale = (max_pixels / pixels) ** 0.5 if pixels > max_pixels else 1.0
    edge_scale = max_edge / longest if longest > max_edge else 1.0
    scale = min(area_scale, edge_scale)
    if scale >= 1.0:
        return image, original, original
    resized = image.convert("RGB").resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    return resized, original, [resized.width, resized.height]


def _as_predict_input(image: Image.Image, cfg: dict):
    """Hand PaddleOCR the page in whichever form the config asks for.

    ``ndarray`` skips a PNG encode, a tmpfs write and paddle's own imread, which
    on a page this size is real CPU time that concurrent requests fight over.
    PaddleX treats an ndarray the way it treats cv2.imread output, so the array
    must be BGR; ``file`` stays available to prove the two paths agree.
    """
    if cfg["input_mode"] == "file":
        import tempfile

        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        image.save(handle.name, format="PNG", optimize=False)
        return handle.name, handle.name

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    # ascontiguousarray, not just the reversed view: the slice leaves a negative
    # stride, and OpenCV -- which every downstream PaddleX transform runs on --
    # rejects those outright rather than copying for us.
    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1]), None


def recognize(image: Image.Image, overrides: dict | None = None) -> dict:
    """OCR one page image. Returns markdown + per-line layout + timings."""
    cfg = config()
    overrides = overrides or {}
    unknown = set(overrides) - PREDICT_OVERRIDES
    if unknown:
        raise ValueError(f"unsupported predict overrides: {sorted(unknown)}")

    preprocess_started = time.perf_counter()
    prepared, original_size, processed_size = _downscale(image, cfg)
    payload, temp_path = _as_predict_input(prepared, cfg)
    preprocess_ms = round((time.perf_counter() - preprocess_started) * 1000, 2)

    try:
        inference_started = time.perf_counter()
        with _borrow() as model:
            result = list(model.predict(payload, **overrides))[0].json.get("res", {})
        processing_ms = round((time.perf_counter() - inference_started) * 1000, 2)
    finally:
        if temp_path:
            from pathlib import Path

            Path(temp_path).unlink(missing_ok=True)

    texts = [str(value) for value in result.get("rec_texts", [])]
    scores = [float(value) for value in result.get("rec_scores", [])]
    boxes = result.get("rec_boxes", [])
    if hasattr(boxes, "tolist"):
        boxes = boxes.tolist()

    layout = [
        {
            "text": text,
            "score": scores[index] if index < len(scores) else None,
            "box": boxes[index] if index < len(boxes) else None,
        }
        for index, text in enumerate(texts)
    ]
    return {
        "markdown": "\n".join(texts),
        "layout_json": layout,
        "processing_ms": processing_ms,
        "preprocess_ms": preprocess_ms,
        "original_size": original_size,
        "processed_size": processed_size,
        "text_count": len(texts),
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
    }
