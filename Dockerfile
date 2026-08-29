# PP-OCRv6 medium on RunPod Serverless.
#
# Everything the worker needs at runtime is baked in at build time: the Paddle
# GPU runtime comes from the official image, and the OCR weights are downloaded
# during the build. A cold worker therefore only pays for the image pull plus
# model load, never a 1.2GB pip install.
FROM paddlepaddle/paddle:3.2.0-gpu-cuda12.6-cudnn9.5

ARG PADDLEOCR_VERSION=3.7.0
ARG RUNPOD_VERSION=1.7.6
ARG PILLOW_VERSION=12.3.0
ARG PYPDFIUM2_VERSION=5.13.0

# libgl / libglib are required by opencv, which paddleocr pulls in.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Pin every runtime dependency so rebuilding this image cannot silently change
# them, then assert the resolved versions match (same guard as ocr-docker).
RUN pip install --no-cache-dir \
      "paddleocr==${PADDLEOCR_VERSION}" \
      "runpod==${RUNPOD_VERSION}" \
      "pillow==${PILLOW_VERSION}" \
      "pypdfium2==${PYPDFIUM2_VERSION}" \
 && python3 -c "from importlib.metadata import version; expected = {'paddleocr': '${PADDLEOCR_VERSION}', 'runpod': '${RUNPOD_VERSION}', 'pillow': '${PILLOW_VERSION}', 'pypdfium2': '${PYPDFIUM2_VERSION}'}; actual = {name: version(name) for name in expected}; assert actual == expected, actual"

# Fetch weights from Baidu BOS rather than the default source, and skip the
# source reachability probe so a cold worker never phones home.
ENV PADDLE_PDX_MODEL_SOURCE=BOS
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# Model identifiers are build args so a rebuild can switch medium <-> small
# without editing the handler.
ARG OCR_DET_MODEL=PP-OCRv6_medium_det
ARG OCR_REC_MODEL=PP-OCRv6_medium_rec
ENV OCR_DET_MODEL=${OCR_DET_MODEL}
ENV OCR_REC_MODEL=${OCR_REC_MODEL}

# Bake the weights into the image. The build host has no GPU, so instantiate on
# CPU purely to trigger the download, then assert the cache is actually
# populated -- a silent miss here would push the cost back to the cold start.
COPY download_models.py /build/download_models.py
RUN python3 -u /build/download_models.py && rm -rf /build

# Tunables. Defaults mirror the desktop client (linkly-ai-desktop-v3):
# OCR_RENDER_MAX_EDGE=1600 in src-tauri/src/extractor/pdf.rs.
ENV OCR_LIMIT_SIDE_LEN=1600
ENV OCR_MAX_PIXELS=4000000
ENV OCR_REC_BATCH_SIZE=2
ENV OCR_POOL_SIZE=2
ENV CONCURRENCY=2
ENV PDF_MAX_EDGE=1600
ENV PDF_MAX_PAGES=50
ENV MAX_INPUT_BYTES=10485760

COPY ocr_engine.py pdf_input.py image_input.py handler.py /

CMD ["python3", "-u", "/handler.py"]
