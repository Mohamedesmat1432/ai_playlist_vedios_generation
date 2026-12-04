# Turbo AI Course Studio

Streamlit application that turns Arabic/English PDF course material into lesson
plans, narrated slide videos, SRT subtitles, and a ZIP export.

## Files

- `app.py` — Streamlit UI entry point.
- `config.py` — workspace, font, cache, and logging configuration.
- `schemas/`, `db/`, `ingest/`, `llm/`, `audio/`, `visuals/`, `video/` — modular processing packages.
- `requirements.txt` & `pyproject.toml` — Python dependencies and dev configuration.
- `.env.example` — environment variable template.
- `Dockerfile` & `docker-compose.yml` — optional container setup.

## Requirements

- Python 3.10 or newer (Python 3.11 recommended).
- FFmpeg (`ffmpeg` and `ffprobe` commands).
- Tesseract OCR, with Arabic language data if processing Arabic scans.
- A valid Groq API key and a model currently enabled for your Groq account.

The application uses the OpenAI-compatible Groq endpoint:
`https://api.groq.com/openai/v1/chat/completions`

Model IDs and supported features can change. Confirm the model ID in the Groq
console/docs. The default models in this project are configurable examples;
enter a custom model ID in the sidebar or set `GROQ_MODEL` if needed.

## Install on Ubuntu / Debian

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Set your key in the shell (recommended; do not commit it to source control):

```bash
export GROQ_API_KEY="your_groq_api_key"
streamlit run app.py
```

Then open the local URL printed by Streamlit.

## Open from Mobile / Local Network

[`.streamlit/config.toml`](.streamlit/config.toml) configures Streamlit to listen on `0.0.0.0:8501` by default so other devices on your Wi-Fi can connect:

1. Ensure your computer and phone are on the **same Wi-Fi network** (not mobile data, and without client isolation / VPN blocking LAN traffic).
2. Start the app:
   ```bash
   streamlit run app.py
   ```
3. Find your computer's local IP address (`hostname -I` on Linux, `ipconfig` on Windows) and open `http://<YOUR_PC_IP>:8501` in your mobile browser (do **not** use `localhost` or `127.0.0.1` on the phone).
4. On Ubuntu/Debian, allow port `8501` if `ufw` is active:
   ```bash
   sudo ufw allow 8501/tcp
   ```
5. If accessing through a reverse proxy or tunnel (e.g., ngrok or Cloudflare Tunnel) and the page stalls on loading, pass `--server.enableCORS=false --server.enableXsrfProtection=false`. If using the optional FastAPI server (`api/server.py`), start `uvicorn` with `--host 0.0.0.0`.

## Windows

1. Install Python 3.10+.
2. Install FFmpeg and add its `bin` directory to PATH.
3. Install Tesseract OCR. For Arabic PDFs, install the Arabic language data.
4. Open PowerShell in this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:GROQ_API_KEY="your_groq_api_key"
streamlit run app.py
```

## Docker

Build and run:

```bash
docker build -t course-studio .
docker run --rm -p 8501:8501 \
  -e GROQ_API_KEY="your_groq_api_key" \
  -v "$(pwd)/output_courses:/app/output_courses" \
  course-studio
```

## Recovery and checkpoints

Each PDF/idea is assigned a project directory based on its source digest and settings. The app saves:

- `studio.db` — SQLite WAL database storing projects, LLM chunk checkpoints, and asset cache metadata.
- `playlist_plan.json` — generated lesson plan.
- MP4 and optional SRT files — completed lesson outputs.
- `Full_Course_Playlist.zip` — downloadable export archive.

If production is interrupted, re-run with the same inputs: completed LLM chunks are resumed from SQLite `chunk_progress`, and existing non-empty MP4 files are skipped unless **إعادة إنتاج الفيديوهات** is enabled.

## Important operational notes

- Groq API model availability, rate limits (RPM/TPM), and token limits depend on
  the model and your account tier. The model ID is configurable in the sidebar.
- Edge TTS requires internet access. Voice availability may change.
- Web image search is best-effort. A slide is still rendered if no illustration
  can be downloaded.
- The optional background bed is generated from simple tones locally. It is not
  a licensed commercial music track.
- OCR quality depends on scan resolution and installed Tesseract language packs.
- Large PDFs can take time and consume memory. Start with a small test PDF.
- Keep API keys private. Do not publish `.env` or commit credentials.

## Configuration

Optional environment variables:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq API key |
| `GROQ_MODEL` | Default custom Groq model ID |
| `GROQ_BASE_URL` | Override Groq-compatible OpenAI base URL |
| `COURSE_OUTPUT_DIR` | Output directory |
| `COURSE_FONT_BOLD` | Path to a bold TTF font |
| `COURSE_FONT_REGULAR` | Path to a regular TTF font |
| `LOG_LEVEL` | Logging level, e.g. `INFO` or `DEBUG` |
