import sqlite3
import os

db_path = "./data/users.db"
if not os.path.exists("./data"):
    os.makedirs("./data")

conn = sqlite3.connect(db_path)
name = input("Enter the name you registered with: ").strip()
cur  = conn.execute("UPDATE users SET role='admin' WHERE name=?", (name,))
conn.commit()
conn.close()
print(f"Done — {cur.rowcount} user(s) updated to admin.")
