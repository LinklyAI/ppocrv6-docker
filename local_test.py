#!/usr/bin/env python3
"""Local smoke test. Exercises input decoding, PDF rendering and (optionally) OCR.

Without a GPU, run with OCR_DEVICE=cpu to check the whole path, or pass
--no-ocr to verify only decoding and rendering.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from image_input import is_pdf, resolve_payload  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--max-edge", type=int, default=1600)
    args = parser.parse_args()

    raw = args.path.read_bytes()
    payload = {"file_base64": base64.b64encode(raw).decode()}
    data = resolve_payload(payload, 10 * 1024 * 1024)
    assert data == raw, "resolve_payload round-trip mismatch"
    print(f"input   : {args.path.name}  {len(data)/1024:.1f} KB")
    print(f"detected: {'PDF' if is_pdf(data) else 'image'}")

    if is_pdf(data):
        from pdf_input import render_pages

        total, page_images = render_pages(data, args.max_edge, 50)
        print(f"pages   : {total}")
        for index, image in page_images:
            print(f"  page {index}: rendered {image.width}x{image.height}")
            image.close()

    if args.no_ocr:
        print("\nOK (decode + render only)")
        return 0

    import ocr_engine

    print(f"\nloading models on {ocr_engine.DEVICE} ...")
    print(f"loaded in {ocr_engine.warm_up():.1f}s")

    import handler

    result = handler.handler({"input": payload})
    if "error" in result:
        print("ERROR:", result["error"])
        return 1
    print(json.dumps(result["meta"], ensure_ascii=False, indent=2))
    print("--- markdown ---")
    print(result["markdown"][:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
