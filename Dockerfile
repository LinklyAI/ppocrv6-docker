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
# curl fetches the model archives below.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 curl \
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
# Pin the cache root explicitly. PaddleX defaults it to ~/.paddlex, which would
# move if HOME differs at runtime and silently miss the baked-in weights.
ENV PADDLE_PDX_CACHE_HOME=/root/.paddlex

# Model identifiers are build args so a rebuild can switch medium <-> small
# without editing the handler.
ARG OCR_DET_MODEL=PP-OCRv6_medium_det
ARG OCR_REC_MODEL=PP-OCRv6_medium_rec
ENV OCR_DET_MODEL=${OCR_DET_MODEL}
ENV OCR_REC_MODEL=${OCR_REC_MODEL}

# Bake the weights into the image.
#
# The archives are fetched directly rather than by instantiating PaddleOCR: the
# GPU build of paddle fails to import on a build host with no NVIDIA driver
# ("ImportError: libcuda.so.1"), and `device="cpu"` does not avoid that because
# the import happens before any device is selected.
#
# The layout below reproduces exactly what PaddleX's download_and_extract would
# have written -- see paddlex/inference/utils/official_models.py: the archive is
# {base_url}/paddle3.0.0/{model}_infer.tar and it lands in
# {PADDLE_PDX_CACHE_HOME}/official_models/{model}/ with the `_infer` suffix
# stripped. PaddleX skips downloading when that directory already exists, so the
# names must match or every cold worker would re-download the weights.
ARG PADDLEX_MODEL_BASE=https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0
RUN set -eux; \
    models_dir="${PADDLE_PDX_CACHE_HOME}/official_models"; \
    mkdir -p "${models_dir}"; \
    for model in "${OCR_DET_MODEL}" "${OCR_REC_MODEL}"; do \
        curl -fsSL "${PADDLEX_MODEL_BASE}/${model}_infer.tar" -o /tmp/model.tar; \
        tar -xf /tmp/model.tar -C /tmp; \
        mv "/tmp/${model}_infer" "${models_dir}/${model}"; \
        rm -f /tmp/model.tar; \
        for required in inference.pdiparams inference.json inference.yml; do \
            test -s "${models_dir}/${model}/${required}"; \
        done; \
    done; \
    du -sh "${models_dir}"/*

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
