# Smarter search and answers

## What’s in place now

1. **Optional AI answer (RAG)**  
   If `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set in `.env`, the app sends the **top FTS chunks + your question** to the LLM and shows a short, direct answer (2–4 sentences).  
   - Uses transcript only (no extra knowledge).  
   - Fallback: if no key or API error, a **snippet answer** is built from the best matching chunk (first few sentences + “See timestamps below”).

2. **Snippet answer when no LLM**  
   `format_snippet_answer()` takes the first few sentences from the top match so the answer feels like a direct reply instead of “here are matches.”

3. **Better suggestions**  
   “You might also ask” is built from frequent terms in the results (e.g. “What is JVM?”, “Tell me more about course”). Clicking a suggestion runs that question.

4. **UI**  
   - Answer is shown in a card with a badge: “Summarized from transcript with AI” vs “From transcript (keyword match)”.  
   - “Key moments” = clickable timestamps.  
   - Suggestions are clickable and re-run search.

## Options to improve further

- **Query expansion**  
  Before FTS, expand the question with synonyms or related terms (e.g. “Java” → “JVM”, “JDK”) so more relevant chunks are found.

- **Re-ranking**  
  After FTS, re-rank by relevance to the question (e.g. simple keyword overlap, or a small cross-encoder) so the best snippet is first.

- **Highlighting**  
  In “Top matches”, highlight the query terms (or the part of the snippet that best matches the question).

- **Follow-up with context**  
  Send the last answer + last question as context to the LLM for follow-up questions (“And what about multithreading?”).

- **Stricter scope**  
  Use the LLM to decide “answerable from transcript vs not” and return a clear “out of scope” message when the question isn’t about the video.

- **Local LLM**  
  Use a small local model (e.g. Ollama) instead of Anthropic/OpenAI for privacy and no API cost.

- **Caching**  
  Cache LLM answers by `(video_id, question)` to avoid repeated API calls for the same question.

- **Streaming**  
  Stream the LLM reply token-by-token so the answer appears progressively.

## Env (optional AI)

- `ANTHROPIC_API_KEY` — preferred; uses Claude (default model: `claude-3-5-haiku`; override with `ANTHROPIC_MODEL`).
- `OPENAI_API_KEY` — fallback; uses GPT (default: `gpt-4o-mini`; override with `OPENAI_MODEL`).

If neither is set, the app still works with snippet answers and keyword search.
