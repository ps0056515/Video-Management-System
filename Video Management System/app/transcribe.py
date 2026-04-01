import os
import json
import re
import subprocess
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional


def transcribe_fireworks(path: str) -> Tuple[List[Dict[str, Any]], float]:
    """
    Fireworks whisper-v3-turbo (OpenAI-compatible) transcription.
    Returns (segments, elapsed_seconds). Segments: [{start,end,text}, ...]
    """
    key = os.getenv("FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY not set")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    import httpx

    url = "https://audio-turbo.api.fireworks.ai/v1/audio/transcriptions"
    with open(p, "rb") as f:
        file_bytes = f.read()
    files = {"file": (p.name, file_bytes, "application/octet-stream")}
    data = {"model": "whisper-v3-turbo", "response_format": "verbose_json", "timestamp_granularities": "segment"}

    start = time.perf_counter()
    with httpx.Client(timeout=300.0) as client:
        r = client.post(url, headers={"Authorization": f"Bearer {key}"}, data=data, files=files)
    r.raise_for_status()
    out = r.json()
    segments = out.get("segments") or []
    parsed = [
        {"start": s["start"], "end": s["end"], "text": (s.get("text") or "").strip()}
        for s in segments
        if (s.get("text") or "").strip()
    ]
    return parsed, round(time.perf_counter() - start, 2)


def transcribe_whispercpp(wav_path: str) -> Tuple[List[Dict[str, Any]], float]:
    """
    Local transcription using whisper.cpp.

    Requires:
      - WHISPERCPP_BIN: path to whisper.cpp executable (e.g. whisper-cli.exe or main.exe)
      - WHISPERCPP_MODEL: path to model file (.gguf or .bin, e.g. ggml-small.en-q5_1.gguf or ggml-small.en-q5_1.bin)

    Output: segments [{start,end,text}, ...] with seconds.
    """
    bin_path = os.getenv("WHISPERCPP_BIN")
    model_path = os.getenv("WHISPERCPP_MODEL")
    if not bin_path or not model_path:
        raise RuntimeError("WHISPERCPP_BIN and WHISPERCPP_MODEL must be set for local transcription.")

    # Detect placeholder or invalid paths so we can show a clear message
    def _bad_path(label: str, val: str, path: Optional[Path]) -> Optional[str]:
        if not val or not val.strip():
            return f"{label} is empty. Set it in .env to your actual path."
        if "path" in val.lower() and ("to" in val.lower() or "\\model" in val or "/model" in val):
            return f"{label} looks like a placeholder. In .env set it to your real path, e.g. C:\\whispercpp\\models\\ggml-small.en-q5_1.bin"
        if path and not path.exists():
            return f"{label} file not found: {path}. Fix the path in .env (use .bin or .gguf)."
        return None

    p = Path(wav_path)
    if not p.exists():
        raise FileNotFoundError(wav_path)
    m = Path(model_path) if model_path else None
    err = _bad_path("WHISPERCPP_MODEL", model_path or "", m)
    if err:
        raise RuntimeError(err)
    mb = Path(bin_path) if bin_path else None
    err_bin = _bad_path("WHISPERCPP_BIN", bin_path or "", mb)
    if err_bin:
        raise RuntimeError(err_bin)

    out_json = p.with_suffix(".whisper.json")
    threads = int(os.getenv("WHISPERCPP_THREADS", "4"))
    lang = os.getenv("WHISPERCPP_LANG", "en")

    start = time.perf_counter()
    # whisper.cpp CLI variants differ slightly; we try common flags:
    # -m model, -f file, -l language, -t threads, -oj json output
    cmd = [str(bin_path), "-m", str(m), "-f", str(p), "-l", lang, "-t", str(threads), "-oj", "-of", str(out_json.with_suffix("").as_posix())]
    # The -of flag is base path (without extension) in many builds; it will create <base>.json
    try:
        # On Windows, whisper-cli.exe often depends on DLLs placed beside the exe (e.g. whisper.dll).
        # Run from the exe's directory and prepend it to PATH so dependent DLLs can be found.
        exe_dir = str(Path(bin_path).resolve().parent)
        env = dict(os.environ)
        env["PATH"] = exe_dir + os.pathsep + env.get("PATH", "")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
            encoding="utf-8",
            errors="replace",
            cwd=exe_dir,
            env=env,
        )
        if result.returncode != 0:
            combined = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
            msg = combined or f"exit code {result.returncode}"
            # Newer whisper.cpp builds ship a deprecated main.exe that only prints a warning and exits.
            if "deprecated" in msg.lower() and "whisper-cli.exe" in msg.lower():
                raise RuntimeError(
                    "whisper.cpp binary is 'main.exe' which is deprecated in your build. "
                    "Download/use 'whisper-cli.exe' instead and set WHISPERCPP_BIN to its full path."
                )
            raise RuntimeError(f"whisper.cpp failed: {msg}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("whisper.cpp timed out (audio may be too long).") from None
    except FileNotFoundError:
        raise RuntimeError("whisper.cpp executable not found. Check WHISPERCPP_BIN in .env.") from None
    except Exception as e:
        if "whisper.cpp failed:" in str(e):
            raise
        raise RuntimeError(f"whisper.cpp failed: {e}") from e

    # locate produced json
    produced = None
    if out_json.exists():
        produced = out_json
    else:
        # some builds produce <base>.json when -of used
        candidate = Path(str(out_json.with_suffix("").as_posix()) + ".json")
        if candidate.exists():
            produced = candidate
    if not produced:
        raise RuntimeError("whisper.cpp did not produce JSON output.")

    data = json.loads(produced.read_text(encoding="utf-8", errors="replace"))

    # whisper.cpp builds emit slightly different JSON shapes.
    # Common cases:
    # 1) s = { "start": <sec>, "end": <sec>, "text": "..." }
    # 2) s = { "text": "...", "timestamps": { "from": "HH:MM:SS,mmm", "to": "..." }, ... }
    # 3) s = { "text": "...", "offsets": { "from": <samples>, "to": <samples> }, ... }  (assume 16k)
    segs = data.get("segments") or data.get("transcription") or []

    def _parse_ts(ts: str) -> Optional[float]:
        # Supports:
        # - "00:00:05,120" (HH:MM:SS,mmm)
        # - "00:05,120" (MM:SS,mmm)  (less common)
        # - "00:00:05.120" (dot instead of comma)
        ts = (ts or "").strip()
        if not ts:
            return None
        m = re.match(r"^(?:(\d+):)?(\d{2}):(\d{2})[,.](\d{1,3})$", ts)
        if not m:
            return None
        if m.group(1) is None:
            # format: MM:SS,mmm
            minutes = int(m.group(2))
            seconds = int(m.group(3))
            ms = int(m.group(4).ljust(3, "0")[:3])
            return minutes * 60 + seconds + ms / 1000.0
        hours = int(m.group(1))
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        ms = int(m.group(4).ljust(3, "0")[:3])
        return hours * 3600 + minutes * 60 + seconds + ms / 1000.0

    parsed: List[Dict[str, Any]] = []
    for s in segs:
        text = (s.get("text") or "").strip()
        if not text:
            continue

        # Case 1: explicit start/end seconds
        if "start" in s or "end" in s:
            st = s.get("start", 0.0)
            en = s.get("end", 0.0)
            try:
                parsed.append({"start": float(st), "end": float(en), "text": text})
                continue
            except Exception:
                pass

        # Case 2: timestamps strings
        ts = s.get("timestamps") or {}
        st_ts = _parse_ts(ts.get("from", ""))
        en_ts = _parse_ts(ts.get("to", ""))
        if st_ts is not None and en_ts is not None:
            parsed.append({"start": float(st_ts), "end": float(en_ts), "text": text})
            continue

        # Case 3: offsets in samples (assume 16k because we extracted 16k WAV)
        offs = s.get("offsets") or {}
        try:
            st_off = offs.get("from", None)
            en_off = offs.get("to", None)
            if st_off is not None and en_off is not None:
                parsed.append({"start": float(st_off) / 16000.0, "end": float(en_off) / 16000.0, "text": text})
                continue
        except Exception:
            pass

        # If we can't parse times, skip (better than producing bogus 0s).
        continue

    return parsed, round(time.perf_counter() - start, 2)
