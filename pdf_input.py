"""Render PDF pages to images for OCR.

Uses pypdfium2 so page rasterisation matches the desktop client, which renders
through pdfium-render. The long-edge target mirrors OCR_RENDER_MAX_EDGE = 1600
in linkly-ai-desktop-v3 (src-tauri/src/extractor/pdf.rs:25).

**Every pdfium call in this module holds a process-wide lock.** PDFium is not
thread-safe -- upstream states it is "not allowed to call pdfium functions
simultaneously across different threads, not even with different documents",
and that doing so "would crash or corrupt the process". The handler serves
CONCURRENCY requests at once via asyncio.to_thread, so without this lock the
render path is exactly the violation upstream warns about. The sibling
PaddleOCR-VL worker hit it for real: at concurrency 4 the process took a
SIGSEGV, and at concurrency 2 valid files started failing with "PDFium: Data
format error" and kept failing until the container restarted, because what is
damaged is process memory rather than any one request (pypdfium2 issue #309).
This worker never crashed in 288 measured requests, but it runs the same
unsynchronised calls -- the difference is luck, not design.

The lock covers rasterisation only. Recognition happens outside it, so requests
still overlap where the time actually goes -- rendering a page costs tens of
milliseconds against a multi-hundred-millisecond recognition.
"""

from __future__ import annotations

import threading
from typing import Iterator

import pypdfium2 as pdfium
from PIL import Image

# One lock for the whole process: pdfium's constraint is global, not per-document.
_PDFIUM_LOCK = threading.Lock()


def _detach(image: Image.Image) -> Image.Image:
    """Return an image that owns its pixels.

    to_pil() hands back a PIL image sharing the bitmap's buffer for RGBA/RGBX/L,
    and closing a bitmap "while other objects still depend on its buffer" is
    explicitly unsafe. Converting to RGB normally allocates, but relying on that
    would make correctness depend on which format pdfium happened to pick, so
    copy when the mode already matches.
    """
    return image.convert("RGB") if image.mode != "RGB" else image.copy()


def render_pages(
    data: bytes, max_edge: int, max_pages: int
) -> tuple[int, Iterator[tuple[int, Image.Image]]]:
    """Return (total_pages, generator of (page_index, image)).

    Page count comes from the document this function already has open; the
    caller used to obtain it by opening the file a second time, which doubled
    the pdfium work per request for a number the first open already knew.

    Pages are rendered one at a time so peak memory stays at a single page.
    """
    with _PDFIUM_LOCK:
        document = pdfium.PdfDocument(data)
        total = len(document)

    def pages() -> Iterator[tuple[int, Image.Image]]:
        try:
            for index in range(min(total, max_pages)):
                with _PDFIUM_LOCK:
                    page = document[index]
                    width, height = page.get_size()
                    longest = max(width, height)
                    # pdfium renders at 72 DPI when scale=1, so scale is the
                    # ratio of the desired pixel edge to the page's point size.
                    scale = (max_edge / longest) if longest > 0 else 1.0
                    bitmap = page.render(scale=scale)
                    image = _detach(bitmap.to_pil())
                    bitmap.close()
                    page.close()
                # Yield outside the lock: recognition must not serialise.
                yield index, image
        finally:
            with _PDFIUM_LOCK:
                document.close()

    return total, pages()
