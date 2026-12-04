FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_DEFAULT_TIMEOUT=600
ENV PIP_RETRIES=15

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    espeak-ng \
    tesseract-ocr \
    tesseract-ocr-ara \
    tesseract-ocr-eng \
    fonts-dejavu-core \
    libraqm0 \
    libfribidi0 \
    libharfbuzz0b \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 --shell /bin/bash appuser

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary --timeout 600 --retries 15 --upgrade pip && \
    pip install --prefer-binary --timeout 600 --retries 15 -r requirements.txt

COPY config.py app.py ./
COPY .streamlit/ ./.streamlit/
COPY schemas/ ./schemas/
COPY db/ ./db/
COPY ingest/ ./ingest/
COPY planning/ ./planning/
COPY engine/ ./engine/
COPY llm/ ./llm/
COPY audio/ ./audio/
COPY visuals/ ./visuals/
COPY video/ ./video/
COPY assets/ ./assets/
COPY api/ ./api/
COPY ui/ ./ui/

RUN mkdir -p /app/fonts /app/output_courses /app/assets/packs /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=60s --timeout=10s --start-period=20s --retries=3 \
    CMD python -m engine.cli --doctor >/dev/null || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
