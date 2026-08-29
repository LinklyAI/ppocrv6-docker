"""Build-time weight download.

Instantiating PaddleOCR pulls the det/rec weights into the PaddleX model cache.
The build host has no GPU, so this runs on CPU purely for the side effect. If
the cache ends up empty the build must fail loudly -- otherwise the download
silently moves to the first request on every cold worker, which is exactly the
cost this image exists to remove.
"""

import os
import sys
from pathlib import Path

DET = os.environ["OCR_DET_MODEL"]
REC = os.environ["OCR_REC_MODEL"]
CACHE = Path.home() / ".paddlex" / "official_models"

print(f"Downloading weights: det={DET} rec={REC}", flush=True)

from paddleocr import PaddleOCR

PaddleOCR(
    device="cpu",
    text_detection_model_name=DET,
    text_recognition_model_name=REC,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_hpi=False,
)

if not CACHE.is_dir():
    sys.exit(f"FATAL: model cache {CACHE} was never created")

missing = [name for name in (DET, REC) if not (CACHE / name).is_dir()]
if missing:
    have = sorted(p.name for p in CACHE.iterdir())
    sys.exit(f"FATAL: weights missing from cache: {missing}; cache holds {have}")

total = sum(f.stat().st_size for f in CACHE.rglob("*") if f.is_file())
print(f"OK: cached {total / 1024 / 1024:.1f} MB into {CACHE}", flush=True)
for name in (DET, REC):
    size = sum(f.stat().st_size for f in (CACHE / name).rglob("*") if f.is_file())
    print(f"  {name}: {size / 1024 / 1024:.1f} MB", flush=True)
