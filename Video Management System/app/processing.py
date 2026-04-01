import json
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

from . import db
from .audio_extract import extract_audio_16k_mono
from .transcribe import transcribe_whispercpp
from .progress import start as progress_start, log as progress_log, clear as progress_clear


def _chunks_with_overlap(
    segments: List[Dict[str, Any]], *, window_sec: float = 20.0, overlap_sec: float = 5.0
) -> List[Tuple[float, float, str]]:
    """
    Build time-based chunks with overlap so retrieval finds the right moment.
    Assumes segments contain {start,end,text} seconds.
    """
    if not segments:
        return []
    segs = [
        {"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)), "text": (s.get("text") or "").strip()}
        for s in segments
        if (s.get("text") or "").strip()
    ]
    if not segs:
        return []
    segs.sort(key=lambda x: (x["start"], x["end"]))

    t_start = segs[0]["start"]
    t_end = max(s["end"] for s in segs)
    step = max(1.0, window_sec - overlap_sec)

    out: List[Tuple[float, float, str]] = []
    t = t_start
    i = 0
    while t <= t_end:
        w_s = t
        w_e = t + window_sec
        parts: List[str] = []
        # advance i to first seg that could overlap
        while i < len(segs) and segs[i]["end"] < w_s:
            i += 1
        j = i
        last_end = w_s
        while j < len(segs) and segs[j]["start"] <= w_e:
            parts.append(segs[j]["text"])
            last_end = max(last_end, segs[j]["end"])
            j += 1
        txt = " ".join(parts).strip()
        if txt:
            out.append((w_s, max(w_e, last_end), txt))
        t += step
        if len(out) > 5000:  # safety
            break
    return out


def run_pipeline(video_id: str, video_path: str) -> None:
    """
    Pipeline with per-step timings stored in videos.timings_json:
      1) extract_audio_sec
      2) stt_sec
      3) merge_sec
      4) index_sec
      total_sec
    """
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    progress_start(video_id)
    try:
        db.update_video(video_id, status="processing", error=None, timings_json=None)

        # Step 1: extract audio (required — whisper.cpp expects WAV, not MP4)
        progress_log(video_id, "Extracting audio…", "Step 1: ffmpeg → 16 kHz mono WAV")
        audio_path, extract_sec = extract_audio_16k_mono(video_path, out_dir=Path(video_path).parent)
        timings["extract_audio_sec"] = extract_sec
        if not audio_path:
            # Defensive (audio_extract now raises on failure)
            raise RuntimeError("Audio extraction failed (no WAV produced).")
        progress_log(video_id, "Transcribing…", f"Step 1 done in {extract_sec}s")

        # Step 2: Local STT (whisper.cpp) — expects 16 kHz mono WAV
        progress_log(video_id, "Transcribing…", "Step 2: Speech-to-text (local whisper.cpp)")
        segments, stt_sec = transcribe_whispercpp(audio_path)
        timings["stt_sec"] = stt_sec
        progress_log(video_id, "Indexing…", f"Step 2 done in {timings['stt_sec']}s ({len(segments)} segments)")

        # Step 3: chunk transcript for retrieval
        merge_start = time.perf_counter()
        merged = _chunks_with_overlap(segments, window_sec=20.0, overlap_sec=5.0)
        timings["merge_sec"] = round(time.perf_counter() - merge_start, 2)
        progress_log(video_id, "Indexing…", f"Step 3 done in {timings['merge_sec']}s ({len(merged)} chunks)")

        # Step 4: index (insert into SQLite + FTS)
        idx_start = time.perf_counter()
        db.insert_chunks(video_id, merged)
        timings["index_sec"] = round(time.perf_counter() - idx_start, 2)
        timings["total_sec"] = round(time.perf_counter() - t0, 2)
        db.update_video(video_id, status="ready", timings_json=json.dumps(timings))
        progress_log(video_id, "Ready", f"Pipeline complete in {timings['total_sec']}s")
    except Exception as e:
        db.update_video(video_id, status="failed", error=str(e), timings_json=json.dumps(timings) if timings else None)
        progress_log(video_id, "Failed", str(e))
        raise
    finally:
        progress_clear(video_id)
