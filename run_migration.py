"""
run_migration.py
================
Run this ONCE before restarting the server after applying the ai.py / database.py fixes.

What it does:
  1. Connects to your Milvus Lite file
  2. Drops pdf_chunks and question_paper_chunks if they have the wrong dim (3072)
  3. Lets init_db() recreate them at 384-dim on the next server start

Usage:
    cd ~/Desktop/Major_project
    source venv/bin/activate
    python run_migration.py
"""

from pymilvus import connections, Collection, utility, DataType

MILVUS_URI    = "./milvus_face.db"
EMBEDDING_DIM = 384   # target dimension

def get_dim(name: str):
    try:
        col = Collection(name)
        for f in col.schema.fields:
            if f.dtype == DataType.FLOAT_VECTOR:
                return f.params.get("dim")
    except Exception:
        return None

def main():
    print("Connecting to Milvus Lite …")
    connections.connect(
        alias="default",
        uri=MILVUS_URI,
        keepalive_time_ms=60_000,
        keepalive_timeout_ms=20_000,
        keepalive_permit_without_calls=False,
    )

    to_check = ["pdf_chunks", "question_paper_chunks"]

    for name in to_check:
        if not utility.has_collection(name):
            print(f"  [{name}] does not exist — will be created fresh on startup.")
            continue

        dim = get_dim(name)
        if dim == EMBEDDING_DIM:
            print(f"  [{name}] already at correct dim={dim} ✅")
        else:
            print(f"  [{name}] dim={dim} — dropping (will recreate at {EMBEDDING_DIM}) …")
            utility.drop_collection(name)
            print(f"  [{name}] dropped ✅")

    print("\nMigration complete.")
    print("Now restart the server with:  python main.py  (or uvicorn app:app ...)")
    print("init_db() will recreate the collections at dim=384 automatically.")

if __name__ == "__main__":
    main()