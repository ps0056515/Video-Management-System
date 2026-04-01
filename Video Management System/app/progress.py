import threading
import time
from typing import Dict, Any, Optional, List

_lock = threading.Lock()
_store: Dict[str, Dict[str, Any]] = {}


def start(video_id: str) -> None:
    with _lock:
        _store[video_id] = {
            "started_at": time.time(),
            "message": "",
            "logs": [],
        }


def log(video_id: str, message: str, line: Optional[str] = None) -> None:
    with _lock:
        if video_id not in _store:
            start(video_id)
        _store[video_id]["message"] = message
        if line:
            elapsed = time.time() - _store[video_id]["started_at"]
            _store[video_id]["logs"].append(f"[{elapsed:.0f}s] {line}")


def get(video_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        p = _store.get(video_id)
        if not p:
            return None
        return {
            "started_at": p.get("started_at"),
            "message": p.get("message", ""),
            "logs": list(p.get("logs") or []),
        }


def clear(video_id: str) -> None:
    with _lock:
        _store.pop(video_id, None)
