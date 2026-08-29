"""RunPod Serverless handler for PP-OCRv6 (paddleocr, GPU).

Accepts a single image or a PDF and returns page-wise markdown plus per-line
layout. Models are loaded at import time, before RunPod starts dispatching, so
a warm worker answers in milliseconds.
"""

from __future__ import annotations

import io
import os
import socket
import time

import runpod
from PIL import Image

import ocr_engine
from image_input import is_pdf, resolve_payload
from pdf_input import page_count, render_pages

CONCURRENCY = max(1, int(os.environ.get("CONCURRENCY", "2")))
PDF_MAX_EDGE = int(os.environ.get("PDF_MAX_EDGE", "1600"))
PDF_MAX_PAGES = int(os.environ.get("PDF_MAX_PAGES", "50"))
MAX_INPUT_BYTES = int(os.environ.get("MAX_INPUT_BYTES", str(10 * 1024 * 1024)))
WORKER_ID = os.environ.get("RUNPOD_POD_ID", socket.gethostname())

print("loading PP-OCRv6 models...", flush=True)
_LOAD_SECONDS = ocr_engine.warm_up()
print(f"models ready in {_LOAD_SECONDS:.1f}s", flush=True)


def _meta(started: float, pages: int, truncated: bool, extra: dict) -> dict:
    return {
        "model": ocr_engine.REC_MODEL.replace("_rec", ""),
        "det_model": ocr_engine.DET_MODEL,
        "rec_model": ocr_engine.REC_MODEL,
        "device": ocr_engine.DEVICE,
        "page_count": pages,
        "pages_truncated": truncated,
        "total_ms": round((time.perf_counter() - started) * 1000, 2),
        "model_load_seconds": round(_LOAD_SECONDS, 2),
        "worker_concurrency": CONCURRENCY,
        "recognition_batch_size": ocr_engine.REC_BATCH_SIZE,
        "pool_size": ocr_engine.POOL_SIZE,
        "worker_id": WORKER_ID,
        **extra,
    }


def _handle_pdf(data: bytes, started: float) -> dict:
    total_pages = page_count(data)
    pages = []
    processing_ms = 0.0
    preprocess_ms = 0.0
    for index, image in render_pages(data, PDF_MAX_EDGE, PDF_MAX_PAGES):
        result = ocr_engine.recognize(image)
        image.close()
        processing_ms += result["processing_ms"]
        preprocess_ms += result["preprocess_ms"]
        pages.append(
            {
                "page_index": index,
                "markdown": result["markdown"],
                "layout_json": result["layout_json"],
                "text_count": result["text_count"],
                "processing_ms": result["processing_ms"],
            }
        )

    markdown = "\n\n".join(page["markdown"] for page in pages)
    return {
        "markdown": markdown,
        "layout_json": [line for page in pages for line in page["layout_json"]],
        "pages": pages,
        "meta": _meta(
            started,
            len(pages),
            total_pages > len(pages),
            {
                "input_type": "pdf",
                "pdf_total_pages": total_pages,
                "processing_ms": round(processing_ms, 2),
                "preprocess_ms": round(preprocess_ms, 2),
                "text_count": sum(page["text_count"] for page in pages),
                "pdf_render_max_edge": PDF_MAX_EDGE,
            },
        ),
    }


def _handle_image(data: bytes, started: float) -> dict:
    with Image.open(io.BytesIO(data)) as image:
        result = ocr_engine.recognize(image.convert("RGB"))
    return {
        "markdown": result["markdown"],
        "layout_json": result["layout_json"],
        "pages": [
            {
                "page_index": 0,
                "markdown": result["markdown"],
                "layout_json": result["layout_json"],
                "text_count": result["text_count"],
                "processing_ms": result["processing_ms"],
            }
        ],
        "meta": _meta(
            started,
            1,
            False,
            {
                "input_type": "image",
                "processing_ms": result["processing_ms"],
                "preprocess_ms": result["preprocess_ms"],
                "original_size": result["original_size"],
                "processed_size": result["processed_size"],
                "text_count": result["text_count"],
            },
        ),
    }


def handler(event):
    started = time.perf_counter()
    job_input = event.get("input") or {}
    if not isinstance(job_input, dict):
        return {"error": "input must be an object"}

    try:
        data = resolve_payload(job_input, MAX_INPUT_BYTES)
    except ValueError as exc:
        return {"error": str(exc)}

    try:
        if is_pdf(data):
            return _handle_pdf(data, started)
        return _handle_image(data, started)
    except Exception as exc:  # surface the real cause instead of a bare timeout
        return {"error": f"{type(exc).__name__}: {exc}"}


def adjust_concurrency(_current: int) -> int:
    return CONCURRENCY


runpod.serverless.start({"handler": handler, "concurrency_modifier": adjust_concurrency})
