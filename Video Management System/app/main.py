import asyncio
import json
import threading
from pathlib import Path
from uuid import uuid4

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, FileResponse
from starlette.routing import Route

from dotenv import load_dotenv

from . import db
from .progress import get as progress_get
from .mp4_faststart import try_faststart_inplace
from .processing import run_pipeline
from .search import (
    build_fts_queries,
    suggestions_from_results,
    format_snippet_answer,
    reorder_for_explanation,
    rerank_matches,
    is_answerable,
)
from .answer import answer_with_llm

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "videos"

SUPPORTED_CONTENT_TYPES = {
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-msvideo",
}


async def lifespan(app):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    yield


async def health(request: Request):
    return JSONResponse({"status": "ok"})


async def home(request: Request):
    index_path = BASE_DIR / "static" / "index.html"
    return FileResponse(str(index_path), media_type="text/html")


async def upload_video(request: Request):
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type:
        return JSONResponse({"detail": "Expected multipart/form-data"}, status_code=400)
    form = await request.form()
    file = form.get("file")
    if not file or not getattr(file, "filename", None):
        return JSONResponse({"detail": "Missing file in form (field 'file')"}, status_code=400)
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        return JSONResponse({"detail": "Unsupported format. Use MP4/WebM/MOV/AVI."}, status_code=400)

    video_id = str(uuid4())
    ext = Path(file.filename).suffix or ".mp4"
    path = UPLOAD_DIR / f"{video_id}{ext}"
    body = await file.read()
    path.write_bytes(body)

    # optional transcript
    transcript_file = form.get("transcript")
    transcript_bytes = await transcript_file.read() if transcript_file and getattr(transcript_file, "read", None) else None

    status = "uploaded"
    db.insert_video(video_id, str(path), file.content_type, status)
    # MP4 moov-at-end breaks <video> seeking until fully buffered; remux is copy-only and fast.
    try_faststart_inplace(str(path))

    if transcript_bytes:
        # Accept SRT or plain text. We store as a single chunk if plain text.
        text = transcript_bytes.decode("utf-8", errors="replace").strip()
        segments = []
        if "-->" in text:
            # very small SRT parser (POC)
            import re

            blocks = re.split(r"\n\s*\n", text.strip())
            for b in blocks:
                lines = [x.strip() for x in b.splitlines() if x.strip()]
                if not lines:
                    continue
                tl = next((x for x in lines if "-->" in x), None)
                if not tl:
                    continue
                m = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", tl)
                if not m:
                    continue
                s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
                e = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
                txt = " ".join(x for x in lines if x != tl and not x.isdigit()).strip()
                if txt:
                    segments.append((s, e, txt))
        else:
            segments = [(0.0, 0.0, text)]
        db.insert_chunks(video_id, segments)
        db.update_video(video_id, status="ready", timings_json=json.dumps({"total_sec": 0.0}))
        return JSONResponse({"video_id": video_id, "status": "ready"})

    # Run pipeline (extract audio + STT + index) in background
    threading.Thread(target=run_pipeline, args=(video_id, str(path)), daemon=True).start()
    return JSONResponse({"video_id": video_id, "status": "uploaded"})


async def status(request: Request):
    video_id = request.path_params["video_id"]
    v = db.get_video(video_id)
    if not v:
        return JSONResponse({"detail": "Not found"}, status_code=404)
    out = {"video_id": v["id"], "status": v["status"]}
    if v["error"]:
        out["error"] = v["error"]
    if v["timings_json"]:
        try:
            out["processing_timings"] = json.loads(v["timings_json"])
        except Exception:
            pass
    p = progress_get(video_id)
    if p:
        out["progress_message"] = p.get("message", "")
        out["progress_logs"] = p.get("logs", [])
        out["progress_started_at"] = p.get("started_at")
    return JSONResponse(out)


async def query(request: Request):
    video_id = request.path_params["video_id"]
    v = db.get_video(video_id)
    if not v:
        return JSONResponse({"detail": "Not found"}, status_code=404)
    if v["status"] != "ready":
        return JSONResponse({"detail": f"Video not ready (status: {v['status']})"}, status_code=409)
    body = await request.json()
    q = (body.get("question") or body.get("q") or "").strip()
    if not q:
        return JSONResponse({"detail": "Missing question"}, status_code=400)

    # Cache: return instantly for repeated questions on same video
    cached = db.cache_get(video_id, q)
    if cached:
        try:
            refs = json.loads(cached["refs_json"]) if cached["refs_json"] else []
        except Exception:
            refs = []
        try:
            llm_meta = json.loads(cached["llm_meta_json"]) if cached["llm_meta_json"] else {}
        except Exception:
            llm_meta = {}
        return JSONResponse(
            {
                "scope": "answerable",
                "answer": cached["answer"],
                "answer_source": cached["answer_source"],
                "llm_meta": llm_meta,
                "references": refs,
                "suggestions": [],
                "matches": [],
                "cached": True,
            }
        )

    # Retrieve more context so the AI can answer beyond the intro.
    # For "explain X" questions, we try a few different FTS queries and merge results.
    merged: list[dict] = []
    seen = set()
    for fts_q in build_fts_queries(q):
        for r in db.search_chunks(video_id, fts_q, limit=25):
            key = (float(r["start"]), float(r["end"]), (r["text"] or "")[:80])
            if key in seen:
                continue
            seen.add(key)
            merged.append(
                {"text": r["text"], "start": float(r["start"]), "end": float(r["end"]), "score": float(r["score"])}
            )
        if len(merged) >= 30:
            break
    results = merged[:30]
    # For "explain X" / "what is X" style questions, prefer chunks that contain definitions
    results = reorder_for_explanation(q, results)
    results = rerank_matches(q, results)

    if not results:
        return JSONResponse({"scope": "out_of_scope", "message": "No matches found in transcript.", "answer": None, "references": [], "suggestions": []})

    if not is_answerable(q, results):
        sugg = suggestions_from_results(results, q)
        refs = [{"timestamp_start": r["start"], "timestamp_end": r["end"]} for r in results[:5]]
        return JSONResponse(
            {
                "scope": "out_of_scope",
                "message": "This question doesn't seem to be covered in the uploaded video transcript.",
                "answer": None,
                "references": refs,
                "suggestions": sugg,
                "matches": results[:8],
            }
        )

    refs = [{"timestamp_start": r["start"], "timestamp_end": r["end"]} for r in results[:10]]
    # Prefer LLM answer (RAG) when API key is set; else concise snippet answer
    loop = asyncio.get_event_loop()
    llm_text, llm_meta = await loop.run_in_executor(None, lambda: answer_with_llm(q, results[:18]))
    answer_source = "llm" if llm_text else "snippet"
    answer_text = llm_text or format_snippet_answer(results, q)
    sugg = suggestions_from_results(results, q)
    # Store cache (refs+meta as JSON)
    try:
        db.cache_put(
            video_id=video_id,
            question=q,
            answer=answer_text,
            answer_source=answer_source,
            refs_json=json.dumps(refs),
            llm_meta_json=json.dumps(llm_meta) if llm_meta else None,
        )
    except Exception:
        pass
    return JSONResponse(
        {
            "scope": "answerable",
            "answer": answer_text,
            "answer_source": answer_source,
            "llm_meta": llm_meta,
            "references": refs,
            "suggestions": sugg,
            "matches": results,
            "cached": False,
        }
    )


async def summary(request: Request):
    video_id = request.path_params["video_id"]
    v = db.get_video(video_id)
    if not v:
        return JSONResponse({"detail": "Not found"}, status_code=404)
    if v["status"] != "ready":
        return JSONResponse({"detail": f"Video not ready (status: {v['status']})"}, status_code=409)

    # Build a compact context from the first N chunks (ordered), then summarize with citations.
    rows = db.list_chunks(video_id, limit=120, offset=0)
    chunks = [{"start": float(r["start"]), "end": float(r["end"]), "text": r["text"], "score": 0.0} for r in rows]
    prompt_q = "Summarize this video for a student. Give 5-8 bullet key takeaways. Include timestamp citations like [m:ss]."
    loop = asyncio.get_event_loop()
    llm_text, llm_meta = await loop.run_in_executor(None, lambda: answer_with_llm(prompt_q, chunks[:40]))
    if not llm_text:
        return JSONResponse(
            {
                "detail": "Summary unavailable (LLM not configured or error).",
                "llm_meta": llm_meta,
            },
            status_code=503,
        )
    return JSONResponse({"video_id": video_id, "summary": llm_text, "llm_meta": llm_meta})


async def video_file(request: Request):
    video_id = request.path_params["video_id"]
    v = db.get_video(video_id)
    if not v:
        return JSONResponse({"detail": "Not found"}, status_code=404)
    path = Path(v["filename"])
    if not path.exists():
        return JSONResponse({"detail": "File missing"}, status_code=404)
    return FileResponse(str(path), media_type=v["content_type"] or "video/mp4")


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/", home, methods=["GET"]),
    Route("/videos", upload_video, methods=["POST"]),
    Route("/videos/{video_id}", status, methods=["GET"]),
    Route("/videos/{video_id}/file", video_file, methods=["GET"]),
    Route("/videos/{video_id}/query", query, methods=["POST"]),
    Route("/videos/{video_id}/summary", summary, methods=["GET"]),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(debug=True, routes=routes, middleware=middleware, lifespan=lifespan)
