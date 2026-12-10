
import sqlite3
import os
from pymilvus import connections, Collection

# DB and Milvus Config
SQLITE_PATH = "./users.db"
MILVUS_URI = "./milvus_face.db" # Based on app.py import logic

def cleanup():
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()
    
    # Connect to Milvus
    connections.connect(alias="default", uri=MILVUS_URI)
    milvus_rag = Collection("pdf_chunks")
    
    # 1. Identify duplicates (same title)
    # We keep the one with the lowest ID (usually the original or seed)
    cur.execute("""
        SELECT title, MIN(id), COUNT(*) 
        FROM papers 
        GROUP BY title 
        HAVING COUNT(*) > 1
    """)
    duplicates = cur.fetchall()
    
    deleted_count = 0
    vector_deleted_count = 0
    
    for title, min_id, count in duplicates:
        # Get all IDs for this title except the min_id
        cur.execute("SELECT id FROM papers WHERE title = ? AND id != ?", (title, min_id))
        ids_to_delete = [r[0] for r in cur.fetchall()]
        
        for pid in ids_to_delete:
            # Delete from Milvus
            try:
                expr = f"paper_id == {pid}"
                milvus_rag.delete(expr)
                vector_deleted_count += 1
            except Exception as e:
                print(f"Error deleting vectors for ID {pid}: {e}")
            
            # Delete from SQLite
            cur.execute("DELETE FROM papers WHERE id = ?", (pid,))
            deleted_count += 1
            
        print(f"Cleaned up {len(ids_to_delete)} duplicates for: {title}")

    conn.commit()
    conn.close()
    print(f"\n✅ Done! Deleted {deleted_count} duplicate paper records.")
    print(f"✅ Deleted associated vectors for those records.")

if __name__ == "__main__":
    cleanup()
