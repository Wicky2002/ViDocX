# ViDocX backend image. Sep 2's hosting decision locked GPU as a hard
# requirement (CPU measured 33.7x slower per Tier 2 call) -- this image
# is only useful run with GPU passthrough (`docker compose` handles this
# via the `deploy.resources.reservations.devices` block in
# docker-compose.yml; standalone: `docker run --gpus all ...`).
#
# Base is plain python:3.12-slim, not an nvidia/cuda base image -- the
# PyTorch cu128 wheel installed below already bundles its own CUDA
# runtime libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12, etc. as pip
# dependencies), so a full CUDA toolkit base isn't needed, only the host
# driver exposed through the container runtime (`--gpus all` /
# nvidia-container-toolkit) -- live-verified working on this dev
# machine's Docker Desktop + RTX 2060 on Sep 3 via
# `docker run --gpus all nvidia/cuda:... nvidia-smi`.
FROM python:3.12-slim-bookworm

# ffmpeg: required by pydub for the binaural audio combining pipeline
# (spatial_audio.py's _verify_ffmpeg already just relies on `ffmpeg`
# being resolvable on PATH -- no code changes needed for Linux, unlike
# the Windows-only hardcoded-path fallback documented in FFMPEG_SETUP.md).
# tesseract-ocr(+eng): OCR fallback for scanned/image-only pages.
# curl: fetches sin.traineddata below, and doubles as the compose
# healthcheck's HTTP client.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tesseract-ocr \
    tesseract-ocr-eng \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Reproduces DEMO_RUNBOOK.md's documented tessdata recipe (backend/data/
# tessdata/ is deliberately gitignored -- ~16MB third-party binary data,
# not authored by this project) so a fresh image build doesn't silently
# lose Sinhala OCR support the way a plain `COPY backend/` from a fresh
# git clone would. eng/osd come from the tesseract-ocr apt package's own
# data dir; sin.traineddata isn't packaged for Debian at all, so it's
# fetched from the same upstream source DEMO_RUNBOOK.md already points at.
RUN mkdir -p /app/data/tessdata && \
    TESSDATA_SRC=$(dirname "$(find /usr/share/tesseract-ocr -name eng.traineddata | head -n1)") && \
    cp "$TESSDATA_SRC/eng.traineddata" /app/data/tessdata/ && \
    curl -sL -o /app/data/tessdata/osd.traineddata "https://github.com/tesseract-ocr/tessdata/raw/main/osd.traineddata" && \
    curl -sL -o /app/data/tessdata/sin.traineddata "https://github.com/tesseract-ocr/tessdata_fast/raw/main/sin.traineddata" && \
    curl -sL -o /app/data/tessdata/tam.traineddata "https://github.com/tesseract-ocr/tessdata_fast/raw/main/tam.traineddata"

# CUDA-enabled torch, installed separately from requirements.txt: PyPI's
# bare `torch==` pin only resolves to CPU wheels, and Sep 2's hosting
# decision means a CPU build would be silently, catastrophically wrong
# for this image's one real job. Version matches Jul 29's proven-working
# dev-GPU install exactly (torch 2.11.0+cu128).
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Build context is the repo ROOT (see docker-compose.yml's `context: .`),
# not backend/ -- requirements.txt lives one level above backend/ as this
# project's single shared source of truth, so it isn't reachable if the
# context is scoped to backend/ alone (a real, live-caught build failure
# on Sep 3, not a hypothetical one).
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Static reference data ships in the image (small, authored/curated by
# this project). Generated/runtime data (audio, the Qwen LoRA adapter,
# the HF hub model cache) is bind-mounted instead, via docker-compose.yml
# -- see that file's comments for why.
COPY backend/ /app/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
