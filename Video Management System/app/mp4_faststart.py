"""
Remux MP4 with moov at the beginning so browsers can seek before downloading
the whole file (fixes <video> currentTime / key moments stuck at 0:00).
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def try_faststart_inplace(video_path: str) -> bool:
    """
    If path looks like MP4, run ffmpeg -c copy -movflags +faststart.
    Replaces file in place on success. Returns True if remuxed, False if skipped or failed.
    """
    p = Path(video_path)
    if p.suffix.lower() not in (".mp4", ".m4v"):
        return False
    if not p.exists() or p.stat().st_size == 0:
        return False
    tmp = p.with_name(p.stem + ".faststart" + p.suffix)
    try:
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(p),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            return False
        tmp.replace(p)
        return True
    except FileNotFoundError:
        # ffmpeg missing — pipeline will fail later on extract anyway
        tmp.unlink(missing_ok=True)
        return False
    except Exception:
        tmp.unlink(missing_ok=True)
        return False
