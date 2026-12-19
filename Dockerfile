# Voice Cloning Studio: the web app and its HTTP API on one port, CPU.
#   docker build -t voiceclone .
#   docker run -p 8000:8000 -v voiceclone-models:/home/app/.cache voiceclone      # then open http://localhost:8000
# Cloning model: Chatterbox (Resemble AI, MIT licence). Models download on first use into the mounted cache volume.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml LICENSE README.md ./
COPY voiceclone ./voiceclone
COPY week3/studio.py ./week3/studio.py
COPY site/assets/audio ./site/assets/audio
RUN pip install --no-cache-dir --no-deps -e . && chown -R app:app /app

USER app
ENV PYTHONUNBUFFERED=1 \
    TORCHDYNAMO_DISABLE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    ECAPA_DIR=/home/app/.cache/ecapa \
    STUDIO_WORK_DIR=/tmp/voiceclone
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# One worker: rate limits, consent phrases and the queue are held in process memory.
CMD ["uvicorn", "voiceclone.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
