"""
Optional LLM-powered answer from transcript chunks (RAG-style).
Uses ANTHROPIC_API_KEY or OPENAI_API_KEY from env. Falls back to None if missing or on error.
"""
import os
import re
from typing import List, Dict, Any, Optional, Tuple

import httpx


def _fmt_chunks_for_prompt(matches: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    out = []
    total = 0
    for m in matches:
        start, end = m.get("start", 0), m.get("end", 0)
        text = (m.get("text") or "").strip()
        if not text:
            continue
        line = f"[{int(start)//60}:{int(start)%60:02d}–{int(end)//60}:{int(end)%60:02d}] {text}"
        if total + len(line) > max_chars:
            break
        out.append(line)
        total += len(line)
    return "\n\n".join(out) if out else ""


def _anthropic_list_models(api_key: str) -> List[str]:
    """
    Ask Anthropic which model IDs are available for this API key.
    Returns a list of model IDs (strings), most recent first.
    """
    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.get(
                "https://api.anthropic.com/v1/models?limit=50",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
            )
        if r.status_code != 200:
            return []
        data = r.json()
        models = []
        for m in data.get("data", []) or []:
            mid = (m.get("id") or "").strip()
            if mid:
                models.append(mid)
        return models
    except Exception:
        return []


def answer_with_llm(question: str, matches: List[Dict[str, Any]]) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Call Anthropic or OpenAI to synthesize a short, direct answer from transcript chunks.
    Returns (answer_text_or_None, meta).
    """
    transcript = _fmt_chunks_for_prompt(matches)
    if not transcript:
        return None, {"attempted": False, "provider": None, "status_code": None, "error": "no transcript context"}

    prompt = f"""You are a helpful video Q&A assistant. Answer the user's question using ONLY the transcript excerpts below. Be concise (2–4 sentences). Do not add information not in the transcript.

You MUST cite timestamps inline using the bracketed excerpt timestamps, like: "... platform independent. [1:26]" or "... runs on JVM. [2:03–2:10]".
If the transcript does not support the question, say: "This isn't covered in the uploaded video transcript." and cite the closest relevant excerpt if any.

Transcript excerpts (with [min:sec] timestamps):
{transcript}

User question: {question}

Answer:"""

    # Prefer Anthropic, then OpenAI
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if api_key:
        # Some accounts/environments have different Claude model availability.
        # First try to discover available models, then fall back to a small guess list.
        preferred = os.getenv("ANTHROPIC_MODEL", "").strip()
        discovered = _anthropic_list_models(api_key)
        model_candidates = [m for m in [preferred] if m] + discovered + [
            # Common "latest" aliases
            "claude-3-5-haiku-latest",
            "claude-3-5-sonnet-latest",
            # Dated IDs (older but still commonly enabled)
            "claude-3-5-haiku-20241022",
            "claude-3-5-sonnet-20241022",
            # Short IDs (some docs reference these)
            "claude-3-5-haiku",
            "claude-3-5-sonnet",
        ]
        # De-dupe preserving order
        seen_models = set()
        models: list[str] = []
        for m in model_candidates:
            if m in seen_models:
                continue
            seen_models.add(m)
            models.append(m)

        meta = {
            "attempted": True,
            "provider": "anthropic",
            "status_code": None,
            "error": None,
            "model": None,
            "discovered_models_count": len(discovered),
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                last_err: Optional[str] = None
                last_status: Optional[int] = None
                for model in models:
                    meta["model"] = model
                    r = client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={
                            "x-api-key": api_key,
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json",
                        },
                        json={
                            "model": model,
                            "max_tokens": 512,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    meta["status_code"] = r.status_code
                    if r.status_code == 200:
                        data = r.json()
                        for block in data.get("content", []):
                            if block.get("type") == "text":
                                return (block.get("text") or "").strip(), meta
                    # If model not found, try the next candidate
                    if r.status_code == 404 and "model" in (r.text or "").lower():
                        last_status = r.status_code
                        last_err = (r.text or "").strip()[:400] or f"HTTP {r.status_code}"
                        continue
                    # Other errors: stop (auth, rate limit, etc.)
                    meta["error"] = (r.text or "").strip()[:400] or f"HTTP {r.status_code}"
                    return None, meta

                # All candidates failed with model-not-found
                meta["status_code"] = last_status
                meta["error"] = last_err or "No compatible Claude model found for this API key. Set ANTHROPIC_MODEL in .env."
        except Exception:
            meta["error"] = "request failed"
        return None, meta

    # OpenAI-compatible endpoint (can be self-hosted vLLM)
    # - If OPENAI_BASE_URL is set, use it (e.g. http://<gpu-ip>:8000)
    # - Otherwise default to OpenAI's hosted API.
    base_url = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
    url = (base_url + "/v1/chat/completions") if base_url else "https://api.openai.com/v1/chat/completions"
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    # For self-hosted vLLM, API key is typically optional. If missing, omit Authorization header.
    if api_key or base_url:
        meta = {
            "attempted": True,
            "provider": "openai_compatible" if base_url else "openai",
            "status_code": None,
            "error": None,
            "base_url": base_url or None,
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                r = client.post(
                    url,
                    headers={
                        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                        "Content-Type": "application/json",
                    },
                    json={
                        # For vLLM, OPENAI_MODEL should match the served model name.
                        "model": os.getenv("OPENAI_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
                        "max_tokens": 512,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                meta["status_code"] = r.status_code
                if r.status_code == 200:
                    data = r.json()
                    msg = (data.get("choices") or [{}])[0].get("message", {})
                    return (msg.get("content") or "").strip(), meta
                meta["error"] = (r.text or "").strip()[:400] or f"HTTP {r.status_code}"
        except Exception:
            meta["error"] = "request failed"
        return None, meta

    return None, {"attempted": False, "provider": None, "status_code": None, "error": "no API key configured"}
