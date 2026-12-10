"""
repair_and_reindex.py
=====================
Run this ONCE to fix all database issues found in the audit:
  1. Fixes users with NULL role
  2. Removes duplicate papers (keeps lowest id)
  3. Re-vectorizes ALL papers with full_text into Milvus (pdf_chunks)
  4. Re-vectorizes ALL question papers into Milvus (question_paper_chunks)

Usage:
    cd ~/Desktop/Major_project
    source venv/bin/activate
    python repair_and_reindex.py
"""
import sqlite3, asyncio, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SQLITE_PATH = "./users.db"
MILVUS_URI  = "./milvus_face.db"

def get_conn():
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ── Step 1: Fix NULL roles ────────────────────────────────────────────────────
def fix_null_roles():
    conn = get_conn()
    result = conn.execute("UPDATE users SET role='user' WHERE role IS NULL")
    conn.commit()
    logger.info(f"Fixed {result.rowcount} users with NULL role")
    conn.close()

# ── Step 2: Remove duplicate papers ──────────────────────────────────────────
def remove_duplicates():
    conn = get_conn()
    # Find duplicate titles — keep the one with lowest id
    dupes = conn.execute("""
        SELECT title, MIN(id) as keep_id, COUNT(*) as cnt
        FROM papers
        GROUP BY title
        HAVING cnt > 1
    """).fetchall()

    total_removed = 0
    for d in dupes:
        # Delete all except the lowest id
        result = conn.execute(
            "DELETE FROM papers WHERE title=? AND id != ?",
            (d["title"], d["keep_id"])
        )
        total_removed += result.rowcount
        logger.info(f"Removed {result.rowcount} duplicates of '{d['title']}' (kept id={d['keep_id']})")

    # Same for question papers
    qp_dupes = conn.execute("""
        SELECT subject, MIN(id) as keep_id, COUNT(*) as cnt
        FROM question_papers
        GROUP BY subject
        HAVING cnt > 1
    """).fetchall()

    for d in qp_dupes:
        result = conn.execute(
            "DELETE FROM question_papers WHERE subject=? AND id != ?",
            (d["subject"], d["keep_id"])
        )
        total_removed += result.rowcount
        logger.info(f"Removed {result.rowcount} duplicates of QP '{d['subject']}' (kept id={d['keep_id']})")

    conn.commit()
    conn.close()
    logger.info(f"Total duplicates removed: {total_removed}")

# ── Step 3: Re-vectorize everything ──────────────────────────────────────────
async def reindex_all():
    # Import after path is set
    from pymilvus import connections, Collection, utility
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    logger.info(f"Model loaded — dim={model.get_sentence_embedding_dimension()}")

    # Connect Milvus
    connections.connect(alias="default", uri=MILVUS_URI,
        keepalive_time_ms=60000, keepalive_timeout_ms=20000,
        keepalive_permit_without_calls=False)

    rag_col = Collection("pdf_chunks")
    qp_col  = Collection("question_paper_chunks")

    def embed(text):
        return model.encode(text, normalize_embeddings=True).tolist()

    def chunk(text):
        return [text[i:i+600].strip() for i in range(0, len(text), 500) if text[i:i+600].strip()][:100]

    conn = get_conn()

    # ── Papers ────────────────────────────────────────────────────────────────
    papers = conn.execute(
        "SELECT id, title, full_text FROM papers WHERE full_text IS NOT NULL AND full_text != ''"
    ).fetchall()

    logger.info(f"Re-indexing {len(papers)} papers into Milvus...")
    for p in papers:
        try:
            # Delete existing vectors for this paper first
            rag_col.delete(f"paper_id == {p['id']}")
            rag_col.flush()

            chunks = chunk(p["full_text"])
            if not chunks:
                logger.warning(f"Paper {p['id']} '{p['title']}': no chunks")
                continue

            rows = []
            for c in chunks:
                rows.append({
                    "paper_id":  p["id"],
                    "text":      c[:1400],
                    "embedding": embed(c)
                })

            rag_col.insert(rows)
            rag_col.flush()
            logger.info(f"✅ Paper {p['id']} '{p['title']}': {len(rows)} chunks indexed")
        except Exception as e:
            logger.error(f"Failed to index paper {p['id']}: {e}")

    # ── Question Papers ───────────────────────────────────────────────────────
    qps = conn.execute(
        "SELECT id, subject, full_text FROM question_papers WHERE full_text IS NOT NULL AND full_text != ''"
    ).fetchall()

    logger.info(f"Re-indexing {len(qps)} question papers into Milvus...")
    for qp in qps:
        try:
            qp_col.delete(f"qp_id == {qp['id']}")
            qp_col.flush()

            chunks = chunk(qp["full_text"])
            if not chunks:
                logger.warning(f"QP {qp['id']} '{qp['subject']}': no chunks")
                continue

            rows = []
            for c in chunks:
                rows.append({
                    "qp_id":     qp["id"],
                    "text":      c[:1400],
                    "embedding": embed(c)
                })

            qp_col.insert(rows)
            qp_col.flush()
            logger.info(f"✅ QP {qp['id']} '{qp['subject']}': {len(rows)} chunks indexed")
        except Exception as e:
            logger.error(f"Failed to index QP {qp['id']}: {e}")

    conn.close()

    # Final count
    rag_col.load()
    qp_col.load()
    logger.info(f"\n{'='*50}")
    logger.info(f"pdf_chunks:             {rag_col.num_entities} vectors")
    logger.info(f"question_paper_chunks:  {qp_col.num_entities} vectors")
    logger.info("✅ Re-indexing complete!")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("RESEARCH PORTAL — Full Repair & Reindex")
    print("="*50 + "\n")

    print("Step 1: Fixing NULL roles...")
    fix_null_roles()

    print("\nStep 2: Removing duplicate papers...")
    remove_duplicates()

    print("\nStep 3: Re-vectorizing all papers into Milvus...")
    asyncio.run(reindex_all())

    print("\n✅ All repairs complete. Restart your server now.")
    