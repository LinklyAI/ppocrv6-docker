"""Render PDF pages to images for OCR.

Uses pypdfium2 so page rasterisation matches the desktop client, which renders
through pdfium-render. The long-edge target mirrors OCR_RENDER_MAX_EDGE = 1600
in linkly-ai-desktop-v3 (src-tauri/src/extractor/pdf.rs:25).
"""

from __future__ import annotations

from typing import Iterator

import pypdfium2 as pdfium
from PIL import Image


def page_count(data: bytes) -> int:
    document = pdfium.PdfDocument(data)
    try:
        return len(document)
    finally:
        document.close()


def render_pages(data: bytes, max_edge: int, max_pages: int) -> Iterator[tuple[int, Image.Image]]:
    """Yield (page_index, image) one page at a time.

    Rendering lazily keeps peak memory at one page rather than the whole
    document, which matters for the 16-page bursts this endpoint is measured on.
    """
    document = pdfium.PdfDocument(data)
    try:
        total = min(len(document), max_pages)
        for index in range(total):
            page = document[index]
            width, height = page.get_size()
            longest = max(width, height)
            # pdfium renders at 72 DPI when scale=1, so scale is the ratio of
            # the desired pixel edge to the page's point size.
            scale = (max_edge / longest) if longest > 0 else 1.0
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil().convert("RGB")
            bitmap.close()
            page.close()
            yield index, image
    finally:
        document.close()
