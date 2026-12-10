"""
core/watcher.py — Private Library Watcher
==========================================
Watches the  private_library/  folder for new PDFs and auto-indexes them.

Rules:
  - Files whose names contain exam keywords → question_papers table + milvus_qp
  - Everything else                         → papers table       + milvus_rag
  - Uses local sentence-transformer embeddings (384-dim) — no external API, no quota
  - Runs as a background asyncio task inside the FastAPI lifespan (not a separate script)

Usage (in app.py lifespan):
    from core.watcher import start_watcher
    watcher_task = asyncio.create_task(start_watcher(milvus_rag, milvus_qp))
"""

import os
import re
import asyncio
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

PRIVATE_LIBRARY_DIR = "./private_library"
UPLOADS_DIR         = "./uploads"
SQLITE_PATH         = "./users.db"
POLL_INTERVAL       = 5   # seconds between scans

# Keywords that classify a PDF as a question paper
QP_KEYWORDS = {
    "gate", "jee", "upsc", "exam", "question", "paper",
    "previous", "pyq", "test", "mock", "sample"
}

os.makedirs(PRIVATE_LIBRARY_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)


def _get_db():
    import sqlite3
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _is_question_paper(filename: str) -> bool:
    """Classify by filename keywords."""
    lower = filename.lower()
    return any(kw in lower for kw in QP_KEYWORDS)


async def _process_pdf(file_path: str, milvus_rag, milvus_qp):
    """Extract text, store in SQLite, vectorize into Milvus."""
    from core.ai import generate_text_embedding

    filename  = os.path.basename(file_path)
    safe_name = re.sub(r"[^\w\-.]", "_", filename)
    dest_path = os.path.join(UPLOADS_DIR, safe_name)

    # Move file from private_library → uploads
    try:
        shutil.move(file_path, dest_path)
    except Exception as e:
        logger.error(f"Watcher: failed to move {filename}: {e}")
        return

    # Extract text using smart OCR/Digital detection
    from core.ocr import extract_text_smart
    extraction = extract_text_smart(dest_path)
    full_text = extraction["text"]
    method = extraction["method"]
    
    if not extraction["success"]:
        logger.error(f"Watcher: text extraction failed for {filename}")

    stem  = Path(safe_name).stem.replace("_", " ").title()
    is_qp = _is_question_paper(filename)

    conn = _get_db()
    record_id = None

    try:
        cur = conn.cursor()
        if is_qp:
            cur.execute(
                "INSERT INTO question_papers (subject, file_name, file_path, full_text) VALUES (?,?,?,?)",
                (stem, safe_name, dest_path, full_text),
            )
            record_id = cur.lastrowid
            logger.info(f"Watcher: question paper '{stem}' → id={record_id}")
        else:
            cur.execute(
                """INSERT INTO papers
                   (title, authors, year, category, abstract, file_name, file_path, full_text)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (stem, "Unknown", "", "General", "", safe_name, dest_path, full_text),
            )
            record_id = cur.lastrowid
            logger.info(f"Watcher: research paper '{stem}' → id={record_id}")
        conn.commit()
    except Exception as e:
        logger.error(f"Watcher: SQLite error for {filename}: {e}")
        conn.close()
        return
    finally:
        conn.close()

    # Vectorize
    if not full_text or not record_id:
        logger.warning(f"Watcher: skipping Milvus indexing for {filename} — no text")
        return

    try:
        chunks = [
            full_text[i : i + 600].strip()
            for i in range(0, len(full_text), 500)
        ][:100]
        chunks = [c for c in chunks if c]

        rows = []
        for chunk in chunks:
            emb = await generate_text_embedding(chunk)
            if is_qp:
                rows.append({"qp_id": record_id, "text": chunk[:1400], "embedding": emb})
            else:
                rows.append({"paper_id": record_id, "text": chunk[:1400], "embedding": emb})

        if rows:
            col = milvus_qp if is_qp else milvus_rag
            col.insert(rows)
            col.flush()
            logger.info(f"Watcher: indexed {len(rows)} chunks for '{stem}'")
    except Exception as e:
        logger.error(f"Watcher: Milvus indexing error for {filename}: {e}")


async def start_watcher(milvus_rag, milvus_qp):
    """
    Async polling loop — drop-in for asyncio.create_task().
    Scans private_library/ every POLL_INTERVAL seconds.
    Waits for file to finish writing (stable size) before processing.
    """
    logger.info(f"📂  Private library watcher active → {os.path.abspath(PRIVATE_LIBRARY_DIR)}")
    seen: dict[str, int] = {}   # filename → stable-size count

    while True:
        try:
            files = [
                f for f in os.listdir(PRIVATE_LIBRARY_DIR)
                if f.lower().endswith(".pdf")
            ]
            for fname in files:
                fpath = os.path.join(PRIVATE_LIBRARY_DIR, fname)
                try:
                    size = os.path.getsize(fpath)
                except OSError:
                    continue

                prev_size = seen.get(fname, -1)
                if size == prev_size:
                    # File hasn't grown — safe to process
                    seen.pop(fname, None)
                    logger.info(f"Watcher: detected stable file → {fname}")
                    await _process_pdf(fpath, milvus_rag, milvus_qp)
                else:
                    seen[fname] = size   # still writing — check next cycle

        except Exception as e:
            logger.error(f"Watcher polling error: {e}")

        await asyncio.sleep(POLL_INTERVAL)