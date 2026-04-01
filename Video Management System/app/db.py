import sqlite3
from pathlib import Path
from typing import Optional, Any, Iterable, Tuple, List


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "vms.sqlite"


def get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """
    Initialize SQLite tables.
    Uses FTS5 for fast transcript search.
    """
    conn = get_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS videos (
              id TEXT PRIMARY KEY,
              filename TEXT NOT NULL,
              content_type TEXT NOT NULL,
              status TEXT NOT NULL,
              error TEXT NULL,
              timings_json TEXT NULL,
              created_at TEXT NOT NULL
            );
            """
        )
        # Lightweight migration for older DBs (add missing columns)
        try:
            info = conn.execute("PRAGMA table_info(videos)").fetchall()
            cols = {row["name"] for row in info} if info else set()
            if "error" not in cols:
                conn.execute("ALTER TABLE videos ADD COLUMN error TEXT NULL")
            if "timings_json" not in cols:
                conn.execute("ALTER TABLE videos ADD COLUMN timings_json TEXT NULL")
            if "created_at" not in cols:
                conn.execute("ALTER TABLE videos ADD COLUMN created_at TEXT NOT NULL DEFAULT (datetime('now'))")
        except Exception:
            pass
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              video_id TEXT NOT NULL,
              start REAL NOT NULL,
              end REAL NOT NULL,
              text TEXT NOT NULL
            );
            """
        )
        # If an older chunks schema exists, recreate it (POC simplicity).
        try:
            cinfo = conn.execute("PRAGMA table_info(chunks)").fetchall()
            ccols = {row["name"] for row in cinfo} if cinfo else set()
            if "start" not in ccols or "end" not in ccols:
                conn.execute("DROP TABLE IF EXISTS chunks")
                conn.execute(
                    """
                    CREATE TABLE chunks (
                      id INTEGER PRIMARY KEY AUTOINCREMENT,
                      video_id TEXT NOT NULL,
                      start REAL NOT NULL,
                      end REAL NOT NULL,
                      text TEXT NOT NULL
                    );
                    """
                )
        except Exception:
            pass
        # FTS table. We keep metadata duplicated for simplicity.
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(text, video_id UNINDEXED, start UNINDEXED, end UNINDEXED);
            """
        )
        # Recreate FTS too if needed.
        try:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        except Exception:
            try:
                conn.execute("DROP TABLE IF EXISTS chunks_fts")
                conn.execute(
                    "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, video_id UNINDEXED, start UNINDEXED, end UNINDEXED);"
                )
            except Exception:
                pass
        conn.commit()

        # Cache for Q&A results so repeated questions return instantly.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS qa_cache (
              video_id TEXT NOT NULL,
              question TEXT NOT NULL,
              answer TEXT NOT NULL,
              answer_source TEXT NOT NULL,
              refs_json TEXT NOT NULL,
              llm_meta_json TEXT NULL,
              created_at TEXT NOT NULL DEFAULT (datetime('now')),
              PRIMARY KEY (video_id, question)
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def insert_video(video_id: str, filename: str, content_type: str, status: str) -> None:
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO videos(id, filename, content_type, status, error, timings_json, created_at) VALUES(?,?,?,?,?,?,datetime('now'))",
            (video_id, filename, content_type, status, None, None),
        )
        conn.commit()
    finally:
        conn.close()


def update_video(video_id: str, *, status: Optional[str] = None, error: Optional[str] = None, timings_json: Optional[str] = None) -> None:
    fields = []
    params: List[Any] = []
    if status is not None:
        fields.append("status=?")
        params.append(status)
    if error is not None:
        fields.append("error=?")
        params.append(error)
    if timings_json is not None:
        fields.append("timings_json=?")
        params.append(timings_json)
    if not fields:
        return
    params.append(video_id)
    conn = get_conn()
    try:
        conn.execute(f"UPDATE videos SET {', '.join(fields)} WHERE id=?", params)
        conn.commit()
    finally:
        conn.close()


def get_video(video_id: str) -> Optional[sqlite3.Row]:
    conn = get_conn()
    try:
        cur = conn.execute("SELECT * FROM videos WHERE id=?", (video_id,))
        row = cur.fetchone()
        return row
    finally:
        conn.close()


def insert_chunks(video_id: str, segments: Iterable[Tuple[float, float, str]]) -> None:
    conn = get_conn()
    try:
        for start, end, text in segments:
            conn.execute(
                "INSERT INTO chunks(video_id, start, end, text) VALUES(?,?,?,?)",
                (video_id, float(start), float(end), text),
            )
            conn.execute(
                "INSERT INTO chunks_fts(text, video_id, start, end) VALUES(?,?,?,?)",
                (text, video_id, float(start), float(end)),
            )
        conn.commit()
    finally:
        conn.close()


def search_chunks(video_id: str, query: str, limit: int = 8) -> List[sqlite3.Row]:
    conn = get_conn()
    try:
        cur = conn.execute(
            """
            SELECT text, start, end, bm25(chunks_fts) AS score
            FROM chunks_fts
            WHERE chunks_fts MATCH ? AND video_id = ?
            ORDER BY score
            LIMIT ?;
            """,
            (query, video_id, int(limit)),
        )
        return cur.fetchall()
    finally:
        conn.close()


def list_chunks(video_id: str, limit: int = 120, offset: int = 0) -> List[sqlite3.Row]:
    conn = get_conn()
    try:
        cur = conn.execute(
            "SELECT start, end, text FROM chunks WHERE video_id=? ORDER BY start ASC LIMIT ? OFFSET ?",
            (video_id, int(limit), int(offset)),
        )
        return cur.fetchall()
    finally:
        conn.close()

def cache_get(video_id: str, question: str) -> Optional[sqlite3.Row]:
    conn = get_conn()
    try:
        cur = conn.execute(
            "SELECT answer, answer_source, refs_json, llm_meta_json FROM qa_cache WHERE video_id=? AND question=?",
            (video_id, question),
        )
        return cur.fetchone()
    finally:
        conn.close()


def cache_put(
    video_id: str,
    question: str,
    answer: str,
    answer_source: str,
    refs_json: str,
    llm_meta_json: Optional[str],
) -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO qa_cache(video_id, question, answer, answer_source, refs_json, llm_meta_json)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(video_id, question) DO UPDATE SET
              answer=excluded.answer,
              answer_source=excluded.answer_source,
              refs_json=excluded.refs_json,
              llm_meta_json=excluded.llm_meta_json,
              created_at=datetime('now')
            """,
            (video_id, question, answer, answer_source, refs_json, llm_meta_json),
        )
        conn.commit()
    finally:
        conn.close()
