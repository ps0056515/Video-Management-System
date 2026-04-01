import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple


def extract_audio_16k_mono(video_path: str, out_dir: Path) -> Tuple[Optional[str], float]:
    """
    Extract audio to 16 kHz mono WAV using ffmpeg.
    Returns (wav_path or None, elapsed_seconds).
    """
    start = time.perf_counter()
    src = Path(video_path)
    if not src.exists():
        return None, 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}.16k.wav"
    try:
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(out),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        if r.returncode != 0:
            msg = (r.stderr or r.stdout or "").strip() or f"exit code {r.returncode}"
            raise RuntimeError(f"ffmpeg failed: {msg}")
        if out.exists() and out.stat().st_size > 0:
            return str(out), round(time.perf_counter() - start, 2)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg and ensure it is on PATH for the process running the server "
            "(restart the terminal / server after updating PATH)."
        ) from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("ffmpeg timed out while extracting audio.") from e
    except Exception:
        # Let the caller surface the message (includes stderr).
        raise

    raise RuntimeError("ffmpeg did not produce audio output (WAV file missing or empty).")
