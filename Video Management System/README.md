## POC: Video → Transcript → Search (optional AI answers)

- Upload video; provide transcript (SRT/TXT) for instant ready, or use local transcription (whisper.cpp).
- Transcript chunks are stored in SQLite and indexed with **FTS5**.
- **Query**: keyword search returns relevant snippets + timestamps. Optional **AI answer** (RAG): if `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set, the app sends top chunks + question to the LLM and shows a short, direct answer; otherwise a concise snippet from the best match is shown.
- UI: **answer card**, **key moments** (click to seek), **suggestions** (click to ask follow-up).
- Progress logs and per-step timings for pipeline.

### Setup

```cmd
py -3.12 -m venv venv
.\venv\Scripts\pip install -r requirements.txt
.\venv\Scripts\python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/`.

### Environment

Create/modify `.env` in project root:

#### Local transcription (recommended)

- `WHISPERCPP_BIN=...` (path to whisper.cpp exe, e.g. `C:\whispercpp\main.exe`)
- `WHISPERCPP_MODEL=...` (path to model: .gguf or .bin, e.g. `C:\whispercpp\models\ggml-small.en-q5_1.bin`)
- `WHISPERCPP_THREADS=4` (optional, increase for speed)

If you don't upload a transcript file, the backend will run local transcription using whisper.cpp.

#### Optional: smarter answers (AI)

- `ANTHROPIC_API_KEY` — use Claude to summarize answers from transcript chunks (recommended).
- `OPENAI_API_KEY` — or use GPT (hosted). If neither is set, answers are built from the top matching snippet only.
- **Self-hosted LLM (vLLM)**: set:
  - `OPENAI_BASE_URL=http://<GPU_SERVER_IP>:8000`
  - `OPENAI_MODEL=Qwen/Qwen2.5-7B-Instruct`
  - `OPENAI_API_KEY=` (can be empty for vLLM)

See `docs/INTELLIGENT_SEARCH.md` for more options and future improvements.

### Key moments / seeking stuck at 0:00

- The pipeline **remuxes `.mp4` / `.m4v` with `-movflags +faststart`** (moov at the beginning) so browsers can seek before the whole file is downloaded. **Re-upload** older videos if they were ingested before this change.
- If a file still won’t seek, remux locally:  
  `ffmpeg -i input.mp4 -c copy -movflags +faststart output.mp4` then upload `output.mp4`.

### API

- `POST /videos` (multipart `file`, optional `transcript`)
- `GET /videos/{id}` status + progress + timings
- `POST /videos/{id}/query` `{ "question": "..." }`

