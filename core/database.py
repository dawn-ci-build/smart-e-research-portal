"""
core/database.py — SQLite + Milvus Lite initialisation
Key fixes vs original:
  1. EMBEDDING_DIM = 384  (all-MiniLM-L6-v2 native, no padding)
  2. Milvus connection uses keepalive params to prevent ENHANCE_YOUR_CALM / too_many_pings
  3. Collection creation guarded by dimension check — drops & recreates if stale
  4. insert() uses list-of-dicts format (correct pymilvus API)
"""
import sqlite3
import logging
import os
from pymilvus import (
    connections, FieldSchema, CollectionSchema,
    DataType, Collection, utility
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SQLITE_PATH   = "users.db"
# Local runs use Milvus Lite (a file). CI points the same code at a real
# Milvus server with PORTAL_MILVUS_URI=http://localhost:19530.
# (Not MILVUS_URI: pymilvus reads that itself and rejects a file path.)
MILVUS_URI    = os.getenv("PORTAL_MILVUS_URI", "./milvus_face.db")
UPLOADS_DIR   = "./uploads"

# ── Single source of truth for embedding dimension ───────────────────────────
# Must match core/ai.py EMBEDDING_DIM.  Change both together (and drop collections).
EMBEDDING_DIM = 384    # all-MiniLM-L6-v2

os.makedirs(UPLOADS_DIR, exist_ok=True)


def get_db_connection():
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Milvus helpers ────────────────────────────────────────────────────────────
def _connect_milvus():
    """
    Opens a Milvus connection (Lite file or server URI) with conservative
    keepalive settings to avoid gRPC ENHANCE_YOUR_CALM / too_many_pings errors.
    """
    if connections.has_connection("default"):
        return
    connections.connect(
        alias="default",
        uri=MILVUS_URI,
        # Extreme keepalive tuning for local Lite instance
        keepalive_time_ms=900_000,      # 15 minutes
        keepalive_timeout_ms=30_000,     # 30 seconds
        keepalive_permit_without_calls=False,
    )


def _get_dim(collection_name: str) -> int | None:
    """Returns the embedding dim of an existing collection, or None."""
    try:
        col = Collection(collection_name)
        for f in col.schema.fields:
            if f.dtype == DataType.FLOAT_VECTOR:
                return f.params.get("dim")
    except Exception:
        pass
    return None


def _ensure_collection(name: str, fields: list, desc: str, expected_dim: int) -> Collection:
    """
    Creates collection if missing.  If it exists but has the wrong embedding dim,
    drops it first so a fresh one is created with the correct dimension.
    """
    if utility.has_collection(name):
        existing_dim = _get_dim(name)
        if existing_dim != expected_dim:
            logger.warning(
                f"Collection '{name}' has dim={existing_dim}, expected {expected_dim}. "
                "Dropping and recreating …"
            )
            utility.drop_collection(name)

    if not utility.has_collection(name):
        schema = CollectionSchema(fields, desc)
        col = Collection(name, schema)
        col.create_index(
            "embedding",
            {
                "index_type": "IVF_FLAT",
                "metric_type": "COSINE",
                "params": {"nlist": 128},
            },
        )
        logger.info(f"Created collection '{name}' with dim={expected_dim}")

    return Collection(name)


# ── Public API ────────────────────────────────────────────────────────────────
def init_db():
    """Initialises SQLite tables and Milvus collections."""
    # ... (SQLite tables omitted for brevity)
    conn = get_db_connection()
    cur  = conn.cursor()

    cur.execute("""CREATE TABLE IF NOT EXISTS users (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        name         TEXT NOT NULL,
        email        TEXT UNIQUE,
        role         TEXT DEFAULT 'user',
        study_streak INTEGER DEFAULT 0,
        created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS papers (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        title          TEXT NOT NULL,
        authors        TEXT,
        year           TEXT,
        category       TEXT DEFAULT 'General',
        abstract       TEXT,
        file_name      TEXT,
        file_path      TEXT,
        full_text      TEXT,
        download_count INTEGER DEFAULT 0,
        created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS question_papers (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        subject        TEXT NOT NULL,
        code           TEXT,
        year           TEXT,
        semester       TEXT,
        exam_type      TEXT,
        file_name      TEXT,
        file_path      TEXT,
        full_text      TEXT,
        created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS paper_tags (
        paper_id INTEGER,
        tag      TEXT,
        PRIMARY KEY (paper_id, tag),
        FOREIGN KEY (paper_id) REFERENCES papers(id)
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS user_library (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id  INTEGER,
        paper_id INTEGER,
        is_read  INTEGER DEFAULT 0,
        notes    TEXT,
        handwritten_notes TEXT,
        saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(user_id, paper_id),
        FOREIGN KEY (user_id)  REFERENCES users(id),
        FOREIGN KEY (paper_id) REFERENCES papers(id)
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS saved_papers (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id    INTEGER,
        title      TEXT,
        link       TEXT,
        summary    TEXT,
        category   TEXT DEFAULT 'research',
        is_read    INTEGER DEFAULT 0,
        notes      TEXT,
        handwritten_notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""")

    # Migration: Ensure columns exist
    try:
        cur.execute("ALTER TABLE user_library ADD COLUMN notes TEXT")
    except Exception: pass
    try:
        cur.execute("ALTER TABLE user_library ADD COLUMN handwritten_notes TEXT")
    except Exception: pass
    try:
        cur.execute("ALTER TABLE saved_papers ADD COLUMN notes TEXT")
    except Exception: pass
    try:
        cur.execute("ALTER TABLE saved_papers ADD COLUMN handwritten_notes TEXT")
    except Exception: pass

    cur.execute("""CREATE TABLE IF NOT EXISTS flashcards (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        paper_id        INTEGER,
        question        TEXT,
        answer          TEXT,
        correct_count   INTEGER DEFAULT 0,
        total_attempts  INTEGER DEFAULT 0,
        sm2_interval    INTEGER DEFAULT 1,
        sm2_easiness    REAL    DEFAULT 2.5,
        sm2_repetitions INTEGER DEFAULT 0,
        next_review     TIMESTAMP,
        FOREIGN KEY (paper_id) REFERENCES papers(id)
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS local_repository (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        title    TEXT NOT NULL,
        link     TEXT NOT NULL,
        summary  TEXT,
        category TEXT DEFAULT 'custom',
        tags     TEXT
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS quizzes (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        paper_ids      TEXT NOT NULL,
        title          TEXT,
        difficulty     TEXT DEFAULT 'medium',
        questions_json TEXT NOT NULL,
        created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS quiz_attempts (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        quiz_id      INTEGER,
        user_id      INTEGER,
        score        INTEGER,
        total        INTEGER,
        percentage   REAL,
        attempted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (quiz_id) REFERENCES quizzes(id),
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""")

    conn.commit()
    conn.close()

    # ── Milvus ────────────────────────────────────────────────────────────────
    _connect_milvus()

    # Face embeddings — InsightFace outputs 512-dim (unchanged)
    _ensure_collection(
        "face_embeddings",
        [
            FieldSchema(name="user_id",   dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=512),
        ],
        "Face vectors",
        512
    )

    # PDF chunks — 384-dim (was incorrectly 3072)
    _ensure_collection(
        "pdf_chunks",
        [
            FieldSchema(name="id",        dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="paper_id",  dtype=DataType.INT64),
            FieldSchema(name="text",      dtype=DataType.VARCHAR, max_length=1500),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        ],
        "PDF text chunks",
        EMBEDDING_DIM
    )

    # Question-paper chunks — 384-dim
    _ensure_collection(
        "question_paper_chunks",
        [
            FieldSchema(name="id",        dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="qp_id",     dtype=DataType.INT64),
            FieldSchema(name="text",      dtype=DataType.VARCHAR, max_length=1500),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        ],
        "Question-paper text chunks",
        EMBEDDING_DIM
    )

    # Load all collections into memory
    for col_name in ("face_embeddings", "pdf_chunks", "question_paper_chunks"):
        Collection(col_name).load()

    logger.info("✅  All database systems initialised and loaded.")


def get_collections():
    return (
        Collection("face_embeddings"),
        Collection("pdf_chunks"),
        Collection("question_paper_chunks"),
    )


# ── Seeding helpers ───────────────────────────────────────────────────────────
def is_seeded() -> bool:
    try:
        conn  = get_db_connection()
        count = conn.execute(
            "SELECT COUNT(*) FROM local_repository WHERE category IN ('research','question_paper')"
        ).fetchone()[0]
        conn.close()
        return count > 0
    except Exception:
        return False


def auto_seed_if_empty():
    if is_seeded():
        logger.info("📦  Data already seeded — skipping.")
        return
    try:
        import seed_data, asyncio
        conn = get_db_connection()
        conn.execute(
            "INSERT OR IGNORE INTO users (id, name, email, role) VALUES (1,'Admin','admin@portal.com','admin')"
        )
        conn.commit()
        asyncio.run(seed_data.seed(conn, user_id=1, vectorize=True))
        conn.close()
        logger.info("✅  Auto-seed complete.")
    except Exception as e:
        logger.warning(f"⚠️   Auto-seed skipped: {e}")


# ── Vector cleanup ────────────────────────────────────────────────────────────
def delete_paper_vectors(paper_id: int):
    try:
        col = Collection("pdf_chunks")
        col.delete(f"paper_id == {paper_id}")
        col.flush()
        logger.info(f"Deleted Milvus vectors for paper_id={paper_id}")
    except Exception as e:
        logger.error(f"Failed to delete vectors for paper {paper_id}: {e}")


def delete_question_paper_vectors(qp_id: int):
    try:
        col = Collection("question_paper_chunks")
        col.delete(f"qp_id == {qp_id}")
        col.flush()
        logger.info(f"Deleted Milvus vectors for question_paper id={qp_id}")
    except Exception as e:
        logger.error(f"Failed to delete vectors for question paper {qp_id}: {e}")