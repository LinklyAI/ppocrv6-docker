# PP-OCRv6 on RunPod Serverless.
#
# Everything the worker needs at runtime is baked in at build time: the Paddle
# GPU runtime and the OCR weights. A cold worker only pays for the image pull
# plus model load, never a download.
#
# The base image is the CUDA runtime, not paddlepaddle/paddle. The official
# Paddle image is 12.6 GB compressed, and on RunPod Serverless that is not a
# convenience -- it is the cold start. A worker landing on a node without the
# image cached pulls the whole thing before it can answer anything, which is
# most of the 221s measured on the previous build. Installing the same Paddle
# runtime from its wheel onto nvidia/cuda:12.6.3-cudnn-runtime (2.1 GB) keeps
# the CUDA and cuDNN majors identical while dropping the build toolchain,
# training extras and sample data that the image was carrying for nothing.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ARG PADDLE_VERSION=3.2.0
ARG PADDLEOCR_VERSION=3.7.0
ARG RUNPOD_VERSION=1.7.6
ARG PILLOW_VERSION=12.3.0
ARG PYPDFIUM2_VERSION=5.13.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Ubuntu 22.04 ships Python 3.10, which is what the cp310 Paddle wheel targets.
# libgl / libglib are required by opencv, which paddleocr pulls in; curl fetches
# the model archives below.
# libgomp1 is Paddle's OpenMP runtime. The Paddle base image had it; a bare CUDA
# base does not, and its absence would only show up as a cold worker failing to
# import paddle -- which is why the next step checks the linkage at build time.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-distutils \
      libgl1 libglib2.0-0 libgomp1 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3 /usr/local/bin/python

# Paddle publishes its GPU wheels on its own index, keyed by CUDA version; the
# extra index is where everything else (numpy, protobuf, ...) comes from.
ARG PADDLE_INDEX=https://www.paddlepaddle.org.cn/packages/stable/cu126/
RUN pip install --no-cache-dir \
      -i "${PADDLE_INDEX}" --extra-index-url https://pypi.org/simple \
      "paddlepaddle-gpu==${PADDLE_VERSION}"

# Moving off the Paddle base image means the system libraries paddle links
# against are now this Dockerfile's responsibility, and a missing one is invisible
# until a cold worker tries to import paddle -- minutes of pull time to learn
# what ldd knows here. libcuda and libnvidia come from the host driver at
# runtime, so those two are the only names allowed to be unresolved.
RUN set -eux; \
    so="$(python3 -c "import importlib.util, os, glob; base = os.path.dirname(importlib.util.find_spec('paddle').origin); print(glob.glob(os.path.join(base, 'base', 'libpaddle*.so'))[0])")"; \
    echo "checking ${so}"; \
    missing="$(ldd "${so}" | awk '/not found/ {print $1}' | grep -Ev '^(libcuda\.so|libnvidia)' || true)"; \
    if [ -n "${missing}" ]; then echo "unresolved shared libraries: ${missing}"; exit 1; fi

# Pin every runtime dependency so rebuilding this image cannot silently change
# them, then assert the resolved versions match (same guard as ocr-docker).
RUN pip install --no-cache-dir \
      "paddleocr==${PADDLEOCR_VERSION}" \
      "runpod==${RUNPOD_VERSION}" \
      "pillow==${PILLOW_VERSION}" \
      "pypdfium2==${PYPDFIUM2_VERSION}" \
 && python3 -c "from importlib.metadata import version; expected = {'paddleocr': '${PADDLEOCR_VERSION}', 'runpod': '${RUNPOD_VERSION}', 'pillow': '${PILLOW_VERSION}', 'pypdfium2': '${PYPDFIUM2_VERSION}', 'paddlepaddle-gpu': '${PADDLE_VERSION}'}; actual = {name: version(name) for name in expected}; assert actual == expected, actual" \
 && rm -rf /root/.cache

# Compile the bytecode at build time rather than on every cold worker. paddle
# and paddlex are thousands of modules; without a warm __pycache__ the first
# import of a fresh container pays to compile all of them, which lands squarely
# in the cold start this image exists to shorten. The caches cost image size,
# which is the other half of the same cold start -- hence the measurement.
RUN python3 -m compileall -q /usr/local/lib/python3.10/dist-packages > /dev/null 2>&1 || true

# Fetch weights from Baidu BOS rather than the default source, and skip the
# source reachability probe so a cold worker never phones home.
ENV PADDLE_PDX_MODEL_SOURCE=BOS
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
# Pin the cache root explicitly. PaddleX defaults it to ~/.paddlex, which would
# move if HOME differs at runtime and silently miss the baked-in weights.
ENV PADDLE_PDX_CACHE_HOME=/root/.paddlex

# Bake in both weight sizes: 171 MB total, against a cold start measured in
# minutes. Having both lets a warm worker switch between them through the tune
# path instead of paying a rebuild and a cold start per comparison.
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
ARG BAKED_MODELS="PP-OCRv6_small_det PP-OCRv6_small_rec PP-OCRv6_medium_det PP-OCRv6_medium_rec"
RUN set -eux; \
    models_dir="${PADDLE_PDX_CACHE_HOME}/official_models"; \
    mkdir -p "${models_dir}"; \
    for model in ${BAKED_MODELS}; do \
        curl -fsSL "${PADDLEX_MODEL_BASE}/${model}_infer.tar" -o /tmp/model.tar; \
        tar -xf /tmp/model.tar -C /tmp; \
        mv "/tmp/${model}_infer" "${models_dir}/${model}"; \
        rm -f /tmp/model.tar; \
        for required in inference.pdiparams inference.json inference.yml; do \
            test -s "${models_dir}/${model}/${required}"; \
        done; \
    done; \
    du -sh "${models_dir}"/*

# Tunables.
#
# Defaults are the small weights at PaddleOCR's own detection bound (960), not
# the desktop client's 1600: this endpoint serves bulk indexing, where the cost
# per page is what matters and a little recall on small glyphs is an accepted
# trade. OCR_INPUT_MAX_EDGE stays at 1600 so the page handed to detection is
# still the desktop-sized render -- detection downsamples it internally, and
# recognition crops come from the larger image.
ENV OCR_DET_MODEL=PP-OCRv6_small_det
ENV OCR_REC_MODEL=PP-OCRv6_small_rec
ENV OCR_LIMIT_SIDE_LEN=960
ENV OCR_LIMIT_TYPE=max
ENV OCR_REC_BATCH_SIZE=16
ENV OCR_POOL_SIZE=8
ENV OCR_INPUT_MAX_EDGE=1600
ENV OCR_INPUT_MAX_PIXELS=4000000
ENV OCR_INPUT_MODE=ndarray
ENV CONCURRENCY=8
ENV PDF_MAX_EDGE=1600
ENV PDF_MAX_PAGES=50
ENV MAX_INPUT_BYTES=10485760
# Lets a caller rebuild the model pool at runtime. Off unless a tuning run
# turns it on for the duration of that run.
ENV OCR_ALLOW_TUNE=0

# Print where the image size actually sits. Cold start is dominated by the pull,
# and the registry does not expose the pushed size to the API, so the build log
# is the only place this number can be read back from.
RUN set -eux; \
    du -sh /usr/local/lib/python3.10/dist-packages 2>/dev/null || true; \
    du -sh /usr/local/lib/python3.10/dist-packages/* 2>/dev/null | sort -rh | head -12; \
    du -sh "${PADDLE_PDX_CACHE_HOME}" /usr/local/cuda* 2>/dev/null || true

COPY ocr_engine.py pdf_input.py image_input.py handler.py /

CMD ["python3", "-u", "/handler.py"]
