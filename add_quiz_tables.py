import sqlite3

SQLITE_PATH = "./users.db"

def migrate():
    conn = sqlite3.connect(SQLITE_PATH)
    cur  = conn.cursor()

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

    # --- SM-2 Migration for flashcards table ---
    try:
        cur.execute("ALTER TABLE flashcards ADD COLUMN sm2_interval INTEGER DEFAULT 1")
    except Exception: pass
    try:
        cur.execute("ALTER TABLE flashcards ADD COLUMN sm2_easiness REAL DEFAULT 2.5")
    except Exception: pass
    try:
        cur.execute("ALTER TABLE flashcards ADD COLUMN sm2_repetitions INTEGER DEFAULT 0")
    except Exception: pass

    conn.commit()
    conn.close()
    print("✅ Quiz tables created successfully.")

if __name__ == "__main__":
    migrate()
