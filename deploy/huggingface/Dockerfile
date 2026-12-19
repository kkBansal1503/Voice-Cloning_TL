# Model server for Hugging Face Spaces (Docker SDK, free CPU: 2 vCPU, 16 GB).
# Built from the repository by deploy/deploy.py, which copies this file to the Space as "Dockerfile".
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml LICENSE README.md ./
COPY voiceclone ./voiceclone
COPY site/assets/audio ./site/assets/audio
RUN pip install --no-cache-dir --no-deps -e . && chown -R app:app /app

USER app
ENV PYTHONUNBUFFERED=1 \
    TORCHDYNAMO_DISABLE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    ECAPA_DIR=/home/app/.cache/ecapa \
    STUDIO_WORK_DIR=/tmp/voiceclone \
    VOICECLONE_REQUIRE_SPOKEN_CONSENT=1 \
    VOICECLONE_CLONE_LIMIT=5 \
    VOICECLONE_MAX_WAITING=2 \
    VOICECLONE_TRUST_PROXY=1 \
    VOICECLONE_TORCH_THREADS=2
# VOICECLONE_CORS_ORIGINS (the Vercel address) is set as a Space variable.
EXPOSE 7860
CMD ["uvicorn", "voiceclone.api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
