FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_DEFAULT_TIMEOUT=300
ENV PIP_RETRIES=5

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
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
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py app.py ./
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

RUN mkdir -p /app/fonts /app/output_courses /app/assets /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
