
import os
import sqlite3
import asyncio
import re
from pathlib import Path
from core.database import get_db_connection, UPLOADS_DIR
from app import process_paper_background, process_qp_background

async def import_folder(folder_path, category="General", is_exam_paper=False):
    """
    Imports all PDFs from a folder into the portal.
    """
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return

    conn = get_db_connection()
    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
    
    print(f"📂 Found {len(files)} PDFs in {folder_path}. Starting import...")

    for filename in files:
        file_path = os.path.join(folder_path, filename)
        safe_name = re.sub(r"[^\w\-.]", "_", filename)
        dest_path = os.path.join(UPLOADS_DIR, safe_name)
        
        # Copy file to uploads directory
        with open(file_path, "rb") as f_in:
            with open(dest_path, "wb") as f_out:
                f_out.write(f_in.read())

        title = Path(filename).stem.replace("_", " ").title()
        
        try:
            cur = conn.cursor()
            if is_exam_paper:
                # Question Paper Logic
                cur.execute(
                    "INSERT INTO question_papers (subject, year, category, file_name, file_path) VALUES (?,?,?,?,?)",
                    (title, "2024", category, safe_name, dest_path)
                )
                paper_id = cur.lastrowid
                print(f"✅ Imported Question Paper: {title}")
                # Process in background (extract text/vectorize)
                await process_qp_background(paper_id, dest_path)
            else:
                # Research Paper Logic
                cur.execute(
                    "INSERT INTO papers (title, authors, year, category, file_name, file_path) VALUES (?,?,?,?,?,?)",
                    (title, "Unknown", "2024", category, safe_name, dest_path)
                )
                paper_id = cur.lastrowid
                print(f"✅ Imported Research Paper: {title}")
                # Process in background (extract text/vectorize)
                await process_paper_background(paper_id, dest_path)
            
            conn.commit()
        except Exception as e:
            print(f"❌ Failed to import {filename}: {e}")

    conn.close()
    print("\n🚀 Bulk import complete!")

if __name__ == "__main__":
    # EDIT THESE PATHS
    RESEARCH_DIR = "./my_new_papers"
    EXAM_DIR     = "./competitive_exams"

    # Create directories if they don't exist for you to put files in
    os.makedirs(RESEARCH_DIR, exist_ok=True)
    os.makedirs(EXAM_DIR, exist_ok=True)

    print("--- BULK IMPORTER ---")
    print(f"1. Place Research PDFs in: {RESEARCH_DIR}")
    print(f"2. Place Exam/Competitive PDFs in: {EXAM_DIR}")
    
    choice = input("\nImport Research(r) or Exam(e) papers? ").lower()
    if choice == 'r':
        asyncio.run(import_folder(RESEARCH_DIR, is_exam_paper=False))
    elif choice == 'e':
        asyncio.run(import_folder(EXAM_DIR, is_exam_paper=True))
