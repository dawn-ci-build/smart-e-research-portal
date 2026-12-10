import os
import re
import json
import jwt
import logging
import datetime
import requests
import uvicorn
import xml.etree.ElementTree as ET
from fastapi import FastAPI, HTTPException, Body, Response, Request, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse

from core.database import init_db, get_db_connection, get_collections
from core.ai import generate_ai_content, generate_text_embedding
from core.face_id import face_service

init_db()
milvus_face, milvus_rag, milvus_qp = get_collections()

app = FastAPI(title="Smart E-Research Portal")
app.mount("/static", StaticFiles(directory="static"), name="static")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Security ──────────────────────────────────────────────────────────────────
SECRET_KEY = os.getenv("SECRET_KEY", "")
if not SECRET_KEY:
    logger.critical("⚠️  SECRET_KEY not set in .env — using insecure default. SET THIS IN PRODUCTION.")
    SECRET_KEY = "insecure-default-change-me"

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24


# ── XSS Protection ────────────────────────────────────────────────────────────
def sanitize(text: str) -> str:
    """Strip HTML tags and escape dangerous characters to prevent XSS."""
    if not text:
        return ""
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', str(text))
    # Escape remaining dangerous chars
    text = text.replace('&', '&amp;').replace('"', '&quot;').replace("'", '&#x27;')
    return text.strip()


# ── Auth Helpers ──────────────────────────────────────────────────────────────
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(request: Request):
    token = request.cookies.get("access_token")
    if not token:
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("user_id")
        conn = get_db_connection()
        user = conn.execute("SELECT id, name FROM users WHERE id = ?", (user_id,)).fetchone()
        conn.close()
        return user
    except Exception as e:
        logger.warning(f"Token decode error: {e}")
        return None


def require_user(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


# ── Core Routes ───────────────────────────────────────────────────────────────
@app.get("/")
def home(request: Request):
    return RedirectResponse("/dashboard") if get_current_user(request) else FileResponse("static/index.html")

@app.get("/dashboard")
def dashboard(request: Request):
    return FileResponse("static/dashboard.html") if get_current_user(request) else RedirectResponse("/")


# ── Face ID ───────────────────────────────────────────────────────────────────
@app.post("/api/register")
async def register(data: dict = Body(...)):
    name = sanitize(data.get("name", ""))
    if not name:
        return {"success": False, "message": "Name is required"}
    img = face_service.decode_image(data.get("image", ""))
    emb = face_service.get_embedding(img)
    if emb is None:
        return {"success": False, "message": "No face detected. Please ensure your face is clearly visible."}
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO users (name) VALUES (?)", (name,))
        user_id = cur.lastrowid
        milvus_face.insert([[user_id], [emb.tolist()]])
        milvus_face.flush()
        conn.commit()
        return {"success": True}
    except Exception as e:
        logger.error(f"Register error: {e}")
        return {"success": False, "message": "Registration failed. Please try again."}
    finally:
        conn.close()


@app.post("/api/login")
async def login(response: Response, data: dict = Body(...)):
    # NOTE: is_blink is a placeholder — replace with real eye-aspect-ratio detection
    if data.get("is_blink"):
        return {"success": True}
    img = face_service.decode_image(data.get("image", ""))
    emb = face_service.get_embedding(img)
    if emb is None:
        return {"success": False, "message": "No face detected"}
    results = milvus_face.search(
        data=[emb.tolist()], anns_field="embedding",
        param={"metric_type": "COSINE"}, limit=1
    )
    if results and results[0] and results[0][0].distance > 0.6:
        user_id = results[0][0].id
        token = create_access_token({"user_id": user_id})
        response.set_cookie("access_token", token, httponly=True, samesite="strict")
        return {"success": True}
    return {"success": False, "message": "Face not recognized"}


# ── BUG FIX: was `return HTTPException(401)` — must be raise ─────────────────
@app.get("/api/me")
def get_me(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": {"name": user["name"]}}

@app.get("/api/logout")
def logout(response: Response):
    response.delete_cookie("access_token")
    return RedirectResponse("/")


# ── Search ────────────────────────────────────────────────────────────────────
@app.get("/api/search")
async def search_papers(q: str, request: Request):
    require_user(request)
    q = sanitize(q)
    results = []
    try:
        ar_res = requests.get(
            f"http://export.arxiv.org/api/query?search_query=all:{q}&max_results=5", timeout=5
        )
        root = ET.fromstring(ar_res.content)
        for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
            title   = entry.find('{http://www.w3.org/2005/Atom}title').text.strip()
            summary = entry.find('{http://www.w3.org/2005/Atom}summary').text.strip()
            results.append({
                "title": f"🌐 {title}",
                "link": entry.find('{http://www.w3.org/2005/Atom}id').text,
                "summary": summary, "category": "global"
            })
    except Exception as e:
        logger.warning(f"ArXiv error: {e}")
    try:
        emb = await generate_text_embedding(q)
        mil_res = milvus_rag.search(
            data=[emb], anns_field="embedding",
            param={"metric_type": "COSINE"}, limit=3,
            output_fields=["text", "paper_id"]
        )
        for hit in mil_res[0]:
            if hit.distance > 0.4:
                results.append({
                    "title": "🔍 AI Matched Content", "link": "#",
                    "summary": hit.entity.get("text", "")[:300], "category": "ai"
                })
    except Exception as e:
        logger.warning(f"Milvus search error: {e}")
    return {"results": results}


# ── Library: Save / Add / Mark Read ──────────────────────────────────────────
@app.post("/api/save_paper")
async def save_paper(request: Request, data: dict = Body(...)):
    user = require_user(request)
    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO saved_papers (user_id, title, link, summary, category) VALUES (?, ?, ?, ?, ?)",
            (user["id"], sanitize(data.get("title","Untitled")), sanitize(data.get("link","#")),
             sanitize(data.get("summary","")), sanitize(data.get("category","research")))
        )
        conn.commit()
        return {"success": True}
    finally:
        conn.close()


@app.post("/api/add_paper")
async def add_paper(request: Request, data: dict = Body(...)):
    user = require_user(request)
    title   = sanitize(data.get("title",""))
    link    = sanitize(data.get("link",""))
    summary = sanitize(data.get("summary",""))
    tags    = sanitize(data.get("tags",""))
    if not title or not link:
        raise HTTPException(400, "Title and link are required")
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO saved_papers (user_id, title, link, summary, category) VALUES (?, ?, ?, ?, 'custom')",
            (user["id"], title, link, summary)
        )
        paper_id = cur.lastrowid
        conn.execute(
            "INSERT INTO local_repository (title, link, summary, tags) VALUES (?, ?, ?, ?)",
            (title, link, summary, tags)
        )
        conn.commit()
        if summary:
            chunks = [summary[i:i+600] for i in range(0, len(summary), 400)]
            embeddings = [await generate_text_embedding(c) for c in chunks]
            # BUG FIX: explicit loop not list comprehension with await
            embeddings = []
            for c in chunks:
                embeddings.append(await generate_text_embedding(c))
            milvus_rag.insert([[paper_id]*len(chunks), chunks, embeddings])
            milvus_rag.flush()
        return {"success": True, "paper_id": paper_id}
    finally:
        conn.close()


@app.post("/api/mark_read/{paper_id}")
async def mark_read(paper_id: int, request: Request, data: dict = Body(...)):
    user = require_user(request)
    is_read = 1 if data.get("is_read") else 0
    conn = get_db_connection()
    try:
        result = conn.execute(
            "UPDATE saved_papers SET is_read=? WHERE id=? AND user_id=?",
            (is_read, paper_id, user["id"])
        )
        if is_read:
            conn.execute("UPDATE users SET study_streak=study_streak+1 WHERE id=?", (user["id"],))
        conn.commit()
        if result.rowcount == 0:
            raise HTTPException(404, "Paper not found")
        return {"success": True}
    finally:
        conn.close()


@app.get("/api/my_library")
def library(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    try:
        papers = conn.execute(
            "SELECT * FROM saved_papers WHERE user_id=? ORDER BY created_at DESC", (user["id"],)
        ).fetchall()
        return {"papers": [dict(p) for p in papers]}
    finally:
        conn.close()


# ── Smart Sync ────────────────────────────────────────────────────────────────
@app.post("/api/smart_sync")
async def smart_sync(request: Request, data: dict = Body(...)):
    user = require_user(request)
    topic = sanitize(data.get("topic", "AI"))
    limit = min(int(data.get("limit", 3)), 10)
    try:
        ar_res = requests.get(
            f"http://export.arxiv.org/api/query?search_query=all:{topic}&max_results={limit}", timeout=10
        )
        root = ET.fromstring(ar_res.content)
    except Exception as e:
        raise HTTPException(502, f"ArXiv unavailable: {e}")
    conn = get_db_connection()
    synced = 0
    try:
        for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
            title   = entry.find('{http://www.w3.org/2005/Atom}title').text.strip()
            summary = entry.find('{http://www.w3.org/2005/Atom}summary').text.strip()
            link    = entry.find('{http://www.w3.org/2005/Atom}id').text
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO saved_papers (user_id, title, link, summary, category) VALUES (?, ?, ?, ?, 'synced')",
                (user["id"], title, link, summary)
            )
            paper_id = cur.lastrowid
            # BUG FIX: explicit loop — await in list comprehension is a SyntaxError
            chunks = [summary[i:i+600] for i in range(0, len(summary), 400)]
            embeddings = []
            for chunk in chunks:
                embeddings.append(await generate_text_embedding(chunk))
            if embeddings:
                milvus_rag.insert([[paper_id]*len(chunks), chunks, embeddings])
            synced += 1
        conn.commit()
        milvus_rag.flush()
        return {"success": True, "message": f"{synced} papers synced and AI-indexed!"}
    finally:
        conn.close()


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/api/chat")
async def chat(request: Request, data: dict = Body(...)):
    user = require_user(request)
    query = sanitize(data.get("message", ""))
    if not query:
        raise HTTPException(400, "Message is empty")
    context = ""
    try:
        emb = await generate_text_embedding(query)
        rag_res = milvus_rag.search(
            data=[emb], anns_field="embedding",
            param={"metric_type": "COSINE"}, limit=3, output_fields=["text"]
        )
        context = "\n".join([h.entity.get("text","") for h in rag_res[0] if h.distance > 0.4])
    except Exception as e:
        logger.warning(f"RAG failed: {e}")
    prompt = (
        f"You are an academic research assistant helping {user['name']}.\n\n"
        f"Question: {query}\n\n"
        f"{'Context from library:\n' + context if context else 'No library context available.'}\n\n"
        f"Provide a concise, helpful academic response."
    )
    reply = await generate_ai_content(prompt)
    return {"response": reply}


# ── Gap Finder ────────────────────────────────────────────────────────────────
@app.post("/api/gap_finder")
async def gap_finder(request: Request, data: dict = Body(...)):
    require_user(request)
    topic = sanitize(data.get("topic",""))
    if not topic:
        raise HTTPException(400, "Topic is required")
    abstracts = []
    try:
        ar_res = requests.get(
            f"http://export.arxiv.org/api/query?search_query=all:{topic}&max_results=8"
            f"&sortBy=submittedDate&sortOrder=descending", timeout=10
        )
        root = ET.fromstring(ar_res.content)
        for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
            t = entry.find('{http://www.w3.org/2005/Atom}title').text.strip()
            s = entry.find('{http://www.w3.org/2005/Atom}summary').text.strip()
            abstracts.append(f"Title: {t}\nAbstract: {s[:400]}")
    except Exception as e:
        raise HTTPException(502, f"ArXiv unavailable: {e}")
    if not abstracts:
        return {"analysis": "No recent papers found for this topic."}
    combined = "\n\n---\n\n".join(abstracts[:6])
    prompt = (
        f"You are an expert academic researcher. Analyze these recent abstracts on '{topic}'.\n\n"
        f"Identify:\n1. Main themes & approaches\n2. Unsolved problems / limitations\n"
        f"3. Promising research gaps\n4. Suggested novel research directions\n\n"
        f"Abstracts:\n\n{combined}\n\nUse clear headings in your response."
    )
    return {"analysis": await generate_ai_content(prompt)}


# ── PDF Upload & Full-Text Extraction ─────────────────────────────────────────
@app.post("/api/upload_pdf/{paper_id}")
async def upload_pdf(paper_id: int, request: Request, file: UploadFile = File(None)):
    """
    Upload a PDF for a saved paper, extract its full text via PyMuPDF,
    chunk it, embed it, and store it in Milvus for RAG.
    Falls back to re-indexing the abstract if no file is uploaded.
    """
    user = require_user(request)
    conn = get_db_connection()
    try:
        paper = conn.execute(
            "SELECT * FROM saved_papers WHERE id=? AND user_id=?", (paper_id, user["id"])
        ).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")

        text_to_index = ""

        if file and file.filename.endswith(".pdf"):
            # Full PDF text extraction
            try:
                import fitz  # PyMuPDF
                pdf_bytes = await file.read()
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                pages_text = []
                for page in doc:
                    pages_text.append(page.get_text())
                doc.close()
                text_to_index = "\n".join(pages_text)
                logger.info(f"Extracted {len(text_to_index)} chars from PDF for paper {paper_id}")
            except ImportError:
                logger.warning("PyMuPDF not installed — pip install pymupdf. Falling back to abstract.")
                text_to_index = paper["summary"] or ""
            except Exception as e:
                logger.error(f"PDF extraction error: {e}")
                text_to_index = paper["summary"] or ""
        else:
            # No file — re-index the abstract
            text_to_index = paper["summary"] or ""

        if not text_to_index.strip():
            return {"success": False, "message": "No content to index"}

        # Chunk with 100-char overlap for better context continuity
        chunk_size = 600
        overlap = 100
        chunks = []
        i = 0
        while i < len(text_to_index):
            chunks.append(text_to_index[i:i+chunk_size])
            i += chunk_size - overlap
        chunks = [c for c in chunks if c.strip()]

        # Generate embeddings
        embeddings = []
        for chunk in chunks:
            emb = await generate_text_embedding(chunk)
            embeddings.append(emb)

        milvus_rag.insert([[paper_id]*len(chunks), chunks, embeddings])
        milvus_rag.flush()

        return {"success": True, "message": f"Indexed {len(chunks)} chunks from {'PDF' if file else 'abstract'}"}
    finally:
        conn.close()


# ── Flashcards with Real SM-2 Spaced Repetition ───────────────────────────────
@app.get("/api/flashcards/{paper_id}")
async def get_flashcards(paper_id: int, request: Request):
    user = require_user(request)
    conn = get_db_connection()
    try:
        paper = conn.execute(
            "SELECT * FROM saved_papers WHERE id=? AND user_id=?", (paper_id, user["id"])
        ).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")

        cards = conn.execute(
            "SELECT * FROM flashcards WHERE paper_id=? ORDER BY next_review ASC", (paper_id,)
        ).fetchall()

        if not cards:
            # Auto-generate with AI
            prompt = (
                f"Generate 5 high-quality flashcard Q&A pairs for studying this paper.\n\n"
                f"Title: {paper['title']}\nAbstract: {paper['summary']}\n\n"
                f"Focus on key concepts, methods, and findings. "
                f"Return ONLY a valid JSON array, no markdown, no other text:\n"
                f'[{{"question": "...", "answer": "..."}}, ...]'
            )
            ai_response = await generate_ai_content(prompt)
            match = re.search(r'\[.*?\]', ai_response, re.DOTALL)
            if match:
                try:
                    card_data = json.loads(match.group())
                    now = datetime.datetime.now().isoformat()
                    for card in card_data:
                        # SM-2 initial values: interval=1, easiness=2.5, repetitions=0
                        conn.execute(
                            """INSERT INTO flashcards
                               (paper_id, question, answer, next_review,
                                sm2_interval, sm2_easiness, sm2_repetitions)
                               VALUES (?, ?, ?, ?, 1, 2.5, 0)""",
                            (paper_id, sanitize(card.get("question","")),
                             sanitize(card.get("answer","")), now)
                        )
                    conn.commit()
                    cards = conn.execute(
                        "SELECT * FROM flashcards WHERE paper_id=?", (paper_id,)
                    ).fetchall()
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse AI flashcard JSON: {e}")

        return {"flashcards": [dict(c) for c in cards]}
    finally:
        conn.close()


@app.post("/api/submit_flashcard/{card_id}")
async def submit_flashcard(card_id: int, request: Request, data: dict = Body(...)):
    """
    Grade a flashcard using the full SM-2 algorithm.
    quality: 0-5 (0=complete blackout, 5=perfect recall)
    If not provided, maps correct=True → quality=4, correct=False → quality=1
    """
    require_user(request)
    correct = data.get("correct", False)
    # Map boolean grade to SM-2 quality score
    quality = data.get("quality", 4 if correct else 1)
    quality = max(0, min(5, int(quality)))  # clamp 0–5

    conn = get_db_connection()
    try:
        card = conn.execute("SELECT * FROM flashcards WHERE id=?", (card_id,)).fetchone()
        if not card:
            raise HTTPException(404, "Flashcard not found")

        # ── SM-2 Algorithm ────────────────────────────────────────────────────
        # https://www.supermemo.com/en/blog/application-of-a-computer-to-improve-the-results-obtained-in-working-with-the-supermemo-method
        n   = card["sm2_repetitions"] if card["sm2_repetitions"] else 0
        ef  = card["sm2_easiness"]    if card["sm2_easiness"]    else 2.5
        i   = card["sm2_interval"]    if card["sm2_interval"]    else 1

        if quality >= 3:
            # Correct response
            if n == 0:
                i = 1
            elif n == 1:
                i = 6
            else:
                i = round(i * ef)
            n += 1
        else:
            # Incorrect — reset
            n = 0
            i = 1

        # Update easiness factor (min 1.3)
        ef = max(1.3, ef + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))

        next_review = (datetime.datetime.now() + datetime.timedelta(days=i)).isoformat()

        # Update stats
        total   = (card["total_attempts"] or 0) + 1
        correct_count = (card["correct_count"] or 0) + (1 if quality >= 3 else 0)

        conn.execute(
            """UPDATE flashcards SET
               correct_count=?, total_attempts=?, next_review=?,
               sm2_interval=?, sm2_easiness=?, sm2_repetitions=?
               WHERE id=?""",
            (correct_count, total, next_review, i, round(ef, 4), n, card_id)
        )
        conn.commit()

        return {
            "success": True,
            "next_review": next_review,
            "interval_days": i,
            "easiness": round(ef, 2),
            "accuracy": round(correct_count / total * 100, 1)
        }
    finally:
        conn.close()


# ── Study Stats & Analytics ───────────────────────────────────────────────────
@app.get("/api/study_stats")
def study_stats(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    try:
        total = conn.execute(
            "SELECT COUNT(*) as c FROM saved_papers WHERE user_id=?", (user["id"],)
        ).fetchone()["c"]
        read = conn.execute(
            "SELECT COUNT(*) as c FROM saved_papers WHERE user_id=? AND is_read=1", (user["id"],)
        ).fetchone()["c"]
        return {
            "total_papers": total,
            "read_papers": read,
            "progress": round((read / total * 100) if total else 0, 1)
        }
    finally:
        conn.close()


@app.get("/api/analytics")
def analytics(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    try:
        cards = conn.execute(
            """SELECT f.correct_count, f.total_attempts, f.sm2_easiness
               FROM flashcards f
               JOIN saved_papers p ON f.paper_id=p.id
               WHERE p.user_id=?""",
            (user["id"],)
        ).fetchall()

        total_cards = len(cards)
        if total_cards == 0:
            return {"total_cards": 0, "mastery": 0, "due_cards": 0}

        total_correct  = sum((c["correct_count"] or 0) for c in cards)
        total_attempts = sum((c["total_attempts"] or 0) for c in cards)
        mastery = round((total_correct / total_attempts * 100) if total_attempts else 0, 1)

        now = datetime.datetime.now().isoformat()
        due = conn.execute(
            """SELECT COUNT(*) as c FROM flashcards f
               JOIN saved_papers p ON f.paper_id=p.id
               WHERE p.user_id=? AND (f.next_review <= ? OR f.next_review IS NULL)""",
            (user["id"], now)
        ).fetchone()["c"]

        streak = conn.execute(
            "SELECT study_streak FROM users WHERE id=?", (user["id"],)
        ).fetchone()["study_streak"] or 0

        return {
            "total_cards": total_cards,
            "mastery": mastery,
            "due_cards": due,
            "study_streak": streak
        }
    finally:
        conn.close()


# ── Competitive Exams ─────────────────────────────────────────────────────────
@app.get("/api/competitive_exams")
def exams():
    return {
        "exams": [
            {"title": "GATE CS 2025", "link": "https://gate2025.iitr.ac.in/",
             "summary": "Graduate Aptitude Test in Engineering – Computer Science & IT.", "category": "exam"},
            {"title": "UGC NET CS",   "link": "https://ugcnet.nta.nic.in/",
             "summary": "National Eligibility Test for lectureship and JRF in CS.", "category": "exam"},
            {"title": "GRE General",  "link": "https://www.ets.org/gre",
             "summary": "Graduate Record Examinations for grad school admissions.", "category": "exam"},
        ],
        "resources": [
            {"name": "GeeksforGeeks GATE", "url": "https://www.geeksforgeeks.org/gate-cs-notes-gq/", "desc": "Topic-wise GATE CS notes"},
            {"name": "Made Easy",          "url": "https://www.madeeasy.in/",                        "desc": "India's leading GATE coaching"},
            {"name": "NPTEL",              "url": "https://nptel.ac.in/",                            "desc": "Free IIT/IISc lecture series"},
        ]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)