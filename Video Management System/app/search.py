import re
from typing import List, Dict, Any

STOP = {
    "the","a","an","and","or","to","of","in","on","for","with","is","are","was","were","be","as","at","by","it","this","that","from"
}

def query_terms(question: str) -> List[str]:
    return [w.lower() for w in re.split(r"\W+", question) if len(w) > 2 and w.lower() not in STOP]


def normalize_query(q: str) -> str:
    # FTS5 query: join words with OR to be forgiving
    words = [w.lower() for w in re.split(r"\W+", q) if len(w) > 1]
    words = [w for w in words if w not in STOP]
    if not words:
        return q.strip()
    return " OR ".join(words[:12])


def build_fts_queries(question: str) -> List[str]:
    """
    Build one or more FTS queries. For explanation-style questions, add queries that
    bias toward definitional phrases (e.g. "java is", "java means").
    """
    base = normalize_query(question)
    queries = [base]
    topic = _topic_from_question(question)
    if topic:
        t = topic.lower()
        # Phrase queries in FTS5 use quotes. Keep them simple to avoid syntax errors.
        queries.extend(
            [
                f"\"{t} is\"",
                f"\"{t} means\"",
                f"\"{t} refers\"",
                f"{t} OR \"{t} is\"",
            ]
        )
    # De-dupe while preserving order
    seen = set()
    out: List[str] = []
    for q in queries:
        q = (q or "").strip()
        if not q or q in seen:
            continue
        seen.add(q)
        out.append(q)
    return out[:5]

# Patterns that suggest the user wants an explanation/definition (not just any mention)
EXPLAIN_PREFIXES = ("explain", "what is", "whats", "define", "meaning of", "how does", "why is", "tell me about")


def _topic_from_question(question: str) -> str:
    """Extract main topic for 'explain X' / 'what is X' style questions."""
    q = question.lower().strip()
    for prefix in EXPLAIN_PREFIXES:
        if q.startswith(prefix):
            rest = q[len(prefix):].strip()
            words = [w for w in re.split(r"\W+", rest) if len(w) > 1 and w not in STOP]
            return words[0] if words else ""
    return ""


def reorder_for_explanation(question: str, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    For 'explain X' / 'what is X' style questions, put chunks that look like definitions first.
    E.g. chunks containing 'X is', 'X means', 'X refers to' so the snippet is actually explanatory.
    """
    topic = _topic_from_question(question)
    if not topic or not matches:
        return matches
    topic_lower = topic.lower()
    # Phrases that usually introduce a definition in the transcript
    definition_phrases = (
        f" {topic_lower} is ",
        f" {topic_lower} means ",
        f" {topic_lower} refer",
        f" {topic_lower} work",
        f"{topic_lower} is ",
        f"{topic_lower} means ",
    )
    def definition_score(m: Dict[str, Any]) -> int:
        text = (m.get("text") or "").lower()
        if not text:
            return 0
        return sum(1 for p in definition_phrases if p in text)
    scored = [(definition_score(m), m) for m in matches]
    scored.sort(key=lambda x: (-x[0], x[1].get("score", 0)))
    return [m for _, m in scored]


def rerank_matches(question: str, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Lightweight reranker on top of FTS bm25:
    - boosts chunks that contain more query terms
    - boosts definitional phrasing for explain/what-is questions
    """
    terms = query_terms(question)
    if not matches or not terms:
        return matches
    topic = _topic_from_question(question)
    t = (topic or "").lower()
    def_phrases = (
        f" {t} is ",
        f" {t} means ",
        f" {t} refers",
        f"{t} is ",
        f"{t} means ",
    ) if t else tuple()

    def score(m: Dict[str, Any]) -> float:
        txt = (m.get("text") or "").lower()
        if not txt:
            return 0.0
        hit = sum(1 for w in terms if w in txt)
        def_boost = sum(1 for p in def_phrases if p and p in txt)
        # bm25 is negative in sqlite fts5; lower is better. Convert to positive relevance.
        bm25 = float(m.get("score", 0.0))
        bm25_rel = -bm25
        return (hit * 2.0) + (def_boost * 3.0) + (bm25_rel * 0.2)

    scored = [(score(m), m) for m in matches]
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored]


def is_answerable(question: str, matches: List[Dict[str, Any]]) -> bool:
    """
    Scope filter: if top matches barely contain query terms, treat as not covered.
    """
    terms = query_terms(question)
    if not terms:
        return True
    top = matches[:5]
    if not top:
        return False
    hits = 0
    for m in top:
        txt = (m.get("text") or "").lower()
        hits += sum(1 for w in terms if w in txt)
    # Require at least a small number of term hits across top chunks
    return hits >= max(2, min(6, len(terms)))


def format_snippet_answer(matches: List[Dict[str, Any]], question: str, max_sentences: int = 3) -> str:
    """Build a concise answer from the top match, preferring a snippet around query terms."""
    if not matches:
        return "No matching moments in the transcript."
    text = (matches[0].get("text") or "").strip()
    if not text:
        return "Relevant moments are in the transcript; use the timestamps below to jump."
    # Prefer a snippet that contains the query: find where query words appear and show sentences around that
    qwords = [w.lower() for w in re.split(r"\W+", question) if len(w) > 1 and w.lower() not in STOP]
    text_lower = text.lower()
    best_start = 0
    if qwords:
        pos = -1
        for w in qwords:
            i = text_lower.find(w)
            if i >= 0 and (pos < 0 or i < pos):
                pos = i
        if pos >= 0:
            # Start snippet a bit before the first query hit (by sentence)
            best_start = max(0, pos - 200)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    # Pick the span that includes best_start
    cum = 0
    start_idx = 0
    for i, s in enumerate(sentences):
        if cum + len(s) + 1 > best_start:
            start_idx = i
            break
        cum += len(s) + 1
    excerpt_sentences = sentences[start_idx : start_idx + max_sentences]
    excerpt = " ".join(excerpt_sentences)
    if excerpt and not excerpt.endswith((".", "!", "?")):
        excerpt += "…"
    return excerpt + " See the timestamps below for more context."


def suggestions_from_results(results: List[Dict[str, Any]], question: str) -> List[str]:
    """Suggest follow-up topics from top results (no AI)."""
    qwords = set(w.lower() for w in re.split(r"\W+", question) if len(w) > 1)
    freq = {}
    for r in results[:6]:
        txt = (r.get("text") or "").lower()
        for w in re.split(r"\W+", txt):
            if len(w) < 4:
                continue
            if w in STOP or w in qwords:
                continue
            freq[w] = freq.get(w, 0) + 1
    top = sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:8]
    return [f"What is {w}?" if w not in ("what", "how", "why") else f"Tell me more about {w}" for w, _ in top[:6]]
