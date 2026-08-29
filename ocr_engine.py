"""PP-OCRv6 model pool.

Models are built at import time so a cold worker loads them while RunPod is
still bringing the container up, rather than on the first request. The pool
holds OCR_POOL_SIZE independent PaddleOCR instances so CONCURRENCY requests can
share one GPU without serialising on a single model.
"""

from __future__ import annotations

import os
import queue
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

DET_MODEL = os.environ.get("OCR_DET_MODEL", "PP-OCRv6_medium_det")
REC_MODEL = os.environ.get("OCR_REC_MODEL", "PP-OCRv6_medium_rec")
LIMIT_SIDE_LEN = int(os.environ.get("OCR_LIMIT_SIDE_LEN", "1600"))
MAX_PIXELS = int(os.environ.get("OCR_MAX_PIXELS", "4000000"))
REC_BATCH_SIZE = int(os.environ.get("OCR_REC_BATCH_SIZE", "2"))
POOL_SIZE = max(1, int(os.environ.get("OCR_POOL_SIZE", "2")))
DEVICE = os.environ.get("OCR_DEVICE", "gpu:0")

_POOL: "queue.Queue" = queue.Queue(maxsize=POOL_SIZE)


def _build_one():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        device=DEVICE,
        text_detection_model_name=DET_MODEL,
        text_recognition_model_name=REC_MODEL,
        text_det_limit_side_len=LIMIT_SIDE_LEN,
        text_det_limit_type="max",
        text_recognition_batch_size=REC_BATCH_SIZE,
        # The desktop client does not run these either; they cost time and the
        # documents this serves are already upright.
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_hpi=False,
    )


def warm_up() -> float:
    """Build the pool. Returns seconds spent."""
    started = time.perf_counter()
    for index in range(POOL_SIZE):
        _POOL.put(_build_one())
        print(f"model {index + 1}/{POOL_SIZE} ready", flush=True)
    return time.perf_counter() - started


@contextmanager
def _borrow():
    model = _POOL.get()
    try:
        yield model
    finally:
        _POOL.put(model)


def _downscale(image: Image.Image) -> tuple[Image.Image, list[int], list[int]]:
    """Match the desktop client's pre-OCR bound: <=4MP and <=1600px long edge."""
    original = [image.width, image.height]
    pixels = image.width * image.height
    longest = max(image.width, image.height)
    area_scale = (MAX_PIXELS / pixels) ** 0.5 if pixels > MAX_PIXELS else 1.0
    edge_scale = LIMIT_SIDE_LEN / longest if longest > LIMIT_SIDE_LEN else 1.0
    scale = min(area_scale, edge_scale)
    if scale >= 1.0:
        return image, original, original
    resized = image.convert("RGB").resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    return resized, original, [resized.width, resized.height]


def recognize(image: Image.Image) -> dict:
    """OCR one page image. Returns markdown + per-line layout + timings."""
    preprocess_started = time.perf_counter()
    prepared, original_size, processed_size = _downscale(image)
    preprocess_ms = round((time.perf_counter() - preprocess_started) * 1000, 2)

    # PaddleOCR.predict wants a path; writing to tmpfs keeps this off disk.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        path = handle.name
    try:
        prepared.save(path, format="PNG", optimize=False)
        inference_started = time.perf_counter()
        with _borrow() as model:
            result = list(model.predict(path))[0].json.get("res", {})
        processing_ms = round((time.perf_counter() - inference_started) * 1000, 2)
    finally:
        Path(path).unlink(missing_ok=True)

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
    }
