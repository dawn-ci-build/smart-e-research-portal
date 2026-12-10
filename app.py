import os, re, json, jwt, logging, datetime, uvicorn, asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Body, Response, Request, UploadFile, File, Form, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
import io
from dotenv import load_dotenv

from core.database import init_db, get_db_connection, get_collections, delete_paper_vectors, delete_question_paper_vectors, UPLOADS_DIR, auto_seed_if_empty
from core.ai import generate_ai_content, generate_fast_ai_content, generate_text_embedding, generate_query_embedding, init_ai_models
from core.face_id import face_service
from core.liveness import liveness_detector
from core.watcher import start_watcher
from core import arxiv_client

load_dotenv()

milvus_face   = None
milvus_rag    = None
milvus_qp     = None
_watcher_task = None

# In-process chat session memory: { user_id -> [ {role, content}, ... ] }
chat_sessions = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global milvus_face, milvus_rag, milvus_qp, _watcher_task
    print("\n" + "="*50)
    print("🚀 RESEARCH PORTAL v2.0 - PRIVATE LIBRARY MODE")
    print("="*50 + "\n")

    init_ai_models()
    init_db()
    auto_seed_if_empty()
    milvus_face, milvus_rag, milvus_qp = get_collections()

    _watcher_task = asyncio.create_task(start_watcher(milvus_rag, milvus_qp))
    logger.info("📂  Private library watcher started")

    yield

    if _watcher_task:
        _watcher_task.cancel()
        try:
            await _watcher_task
        except asyncio.CancelledError:
            pass

app = FastAPI(title="Smart E-Research Portal", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

@app.get("/apple-touch-icon.png", include_in_schema=False)
@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
async def apple_touch_icon():
    return Response(status_code=204)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    # During development, we can auto-generate one if missing, but better to enforce .env
    logger.warning("⚠️ SECRET_KEY not found in .env! Generating a temporary one for this session.")
    SECRET_KEY = os.urandom(24).hex()

ALGORITHM            = "HS256"
TOKEN_EXPIRE_MINUTES = 60 * 24
CATEGORIES = ["General","ML / AI","Computer Vision","NLP","Systems","Security","Theory","Bioinformatics"]

# ── Helpers ───────────────────────────────────────────────────────────────────
def sanitize(text: str) -> str:
    if not text: return ""
    text = re.sub(r"<[^>]+>", "", str(text))
    return text.replace("&","&amp;").replace('"',"&quot;").replace("'","&#x27;").strip()

def create_token(data: dict) -> str:
    payload = {**data, "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=TOKEN_EXPIRE_MINUTES)}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(request: Request):
    token = request.cookies.get("access_token")
    if not token: return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE id=?", (payload.get("user_id"),)).fetchone()
        conn.close()
        return user
    except: return None

def require_user(request: Request):
    user = get_current_user(request)
    if not user: raise HTTPException(401, "Not authenticated")
    return user

def require_admin(request: Request):
    user = require_user(request)
    if user["role"] != "admin": raise HTTPException(403, "Admin only")
    return user

# ── Background PDF processing ─────────────────────────────────────────────────
async def process_paper_background(paper_id: int, file_path: str):
    try:
        import fitz
        doc = fitz.open(file_path)
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()
        if not full_text.strip(): return

        conn = get_db_connection()
        conn.execute("UPDATE papers SET full_text=? WHERE id=?", (full_text, paper_id))
        conn.commit(); conn.close()

        # Improved RAG: 800-char chunks with 200-char overlap
        chunk_size = 800
        overlap = 200
        chunks = []
        for i in range(0, len(full_text), chunk_size - overlap):
            chunk = full_text[i:i + chunk_size].strip()
            if len(chunk) > 60: 
                chunks.append(chunk)
        
        # Increase limit to 500 chunks (~400k characters) for deep research
        chunks = chunks[:500] 
        rows = [{"paper_id": paper_id, "text": c[:1400], "embedding": await generate_text_embedding(c)} for c in chunks]
        if rows:
            milvus_rag.insert(rows); milvus_rag.flush()
        logger.info(f"Paper {paper_id}: indexed {len(rows)} chunks")
    except Exception as e:
        logger.error(f"Background processing error for paper {paper_id}: {e}")

async def process_qp_background(qp_id: int, file_path: str):
    try:
        import fitz
        doc = fitz.open(file_path)
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()
        if not full_text.strip(): return

        conn = get_db_connection()
        conn.execute("UPDATE question_papers SET full_text=? WHERE id=?", (full_text, qp_id))
        conn.commit(); conn.close()

        chunks = [full_text[i:i+600].strip() for i in range(0, len(full_text), 500)][:100]
        chunks = [c for c in chunks if c]
        rows = [{"qp_id": qp_id, "text": c[:1400], "embedding": await generate_text_embedding(c)} for c in chunks]
        if rows:
            milvus_qp.insert(rows); milvus_qp.flush()
        logger.info(f"Question Paper {qp_id}: indexed {len(rows)} chunks")
    except Exception as e:
        logger.error(f"Background processing error for QP {qp_id}: {e}")

# ── Pages ─────────────────────────────────────────────────────────────────────
@app.get("/")
def home(request: Request):
    return RedirectResponse("/dashboard") if get_current_user(request) else FileResponse("static/index.html")

@app.get("/dashboard")
def dashboard(request: Request):
    return FileResponse("static/dashboard.html") if get_current_user(request) else RedirectResponse("/")

@app.get("/admin")
def admin_page(request: Request):
    user = get_current_user(request)
    if not user: return RedirectResponse("/")
    if user["role"] != "admin": raise HTTPException(403, "Admin only")
    return FileResponse("static/admin.html")

@app.get("/analytics")
def analytics_page(request: Request):
    return FileResponse("static/analytics.html") if get_current_user(request) else RedirectResponse("/")

@app.get("/quiz")
def quiz_page(request: Request):
    return FileResponse("static/quiz.html") if get_current_user(request) else RedirectResponse("/")

# ── Face ID Auth ──────────────────────────────────────────────────────────────
@app.post("/api/register")
@app.post("/api/register/face")
async def register_face(data: dict = Body(...)):
    name = sanitize(data.get("name", ""))
    if not name: return {"success": False, "message": "Name is required"}
    img = face_service.decode_image(data.get("image", ""))
    emb = face_service.get_embedding(img)
    if emb is None: return {"success": False, "message": "No face detected."}
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO users (name, role) VALUES (?, 'user')", (name,))
        user_id = cur.lastrowid
        milvus_face.insert([{"user_id": user_id, "embedding": emb.tolist()}])
        milvus_face.flush(); conn.commit()
        return {"success": True}
    except Exception as e:
        logger.error(f"Face register error: {e}")
        return {"success": False, "detail": "Registration failed."}
    finally: conn.close()

@app.post("/api/login")
@app.post("/api/login/face")
async def login_face(response: Response, data: dict = Body(...)):
    if data.get("is_blink"): return {"success": True}
    img = face_service.decode_image(data.get("image", ""))
    emb = face_service.get_embedding(img)
    if emb is None: return {"success": False, "message": "No face detected"}
    results = milvus_face.search(data=[emb.tolist()], anns_field="embedding", param={"metric_type": "COSINE"}, limit=1)
    match_found = False
    if results and results[0]:
        score = results[0][0].distance
        logger.info(f"Face match score: {score:.4f}")
        if score > 0.35: match_found = True
    if match_found:
        user_id = results[0][0].id
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        conn.close()
        if not user: return {"success": False, "detail": "User record missing"}
        token = create_token({"user_id": user_id, "role": user["role"]})
        response.set_cookie("access_token", token, httponly=True, samesite="strict")
        return {"success": True, "user": {"role": user["role"]}}
    return {"success": False, "detail": "Face not recognized. Try better lighting or register again."}

@app.get("/api/me")
def get_me(request: Request):
    user = get_current_user(request)
    if not user: raise HTTPException(401)
    return {"user": {"id": user["id"], "name": user["name"], "role": user["role"]}}

@app.get("/api/health")
def health_check():
    return {"status": "ok", "version": "2.1", "features": ["reranking", "overlapping_chunks"]}

@app.get("/api/logout")
@app.post("/api/logout")
def logout():
    response = RedirectResponse(url="/", status_code=303)
    # Clear cookie explicitly
    response.delete_cookie(key="access_token", path="/")
    response.set_cookie(
        key="access_token",
        value="",
        max_age=0,
        expires=0,
        path="/",
        httponly=True,
        samesite="lax"
    )
    # Prevent caching of the redirect
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# ── Liveness ──────────────────────────────────────────────────────────────────
@app.post("/api/liveness/check")
async def liveness_check(data: dict = Body(...)):
    img = face_service.decode_image(data.get("image", ""))
    result = liveness_detector.process_frame(img)
    # The frontend expects 'passed', but core/liveness returns 'blink'
    return {"passed": result.get("blink", False), "ear": result.get("ear", 0.0)}

@app.post("/api/liveness/reset")
async def liveness_reset():
    liveness_detector.reset()
    return {"success": True}

# ── Admin: Upload papers ──────────────────────────────────────────────────────
@app.post("/api/admin/upload_paper")
async def admin_upload_paper(
    request: Request, bg_tasks: BackgroundTasks,
    file: UploadFile = File(...), title: str = Form(""),
    authors: str = Form(""), year: str = Form(""),
    category: str = Form("General"), tags: str = Form(""),
):
    require_admin(request)
    safe_name = re.sub(r"[^\w\-.]", "_", file.filename)
    file_path = os.path.join(UPLOADS_DIR, safe_name)
    with open(file_path, "wb") as f: f.write(await file.read())
    title = sanitize(title) or Path(safe_name).stem.replace("_", " ").title()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO papers (title,authors,year,category,abstract,file_name,file_path) VALUES (?,?,?,?,?,?,?)",
            (title, sanitize(authors), sanitize(year), category, "", safe_name, file_path)
        )
        paper_id = cur.lastrowid
        for tag in [t.strip().lower() for t in tags.split(",") if t.strip()]:
            conn.execute("INSERT OR IGNORE INTO paper_tags (paper_id,tag) VALUES (?,?)", (paper_id, tag))
        conn.commit()
    finally: conn.close()
    bg_tasks.add_task(process_paper_background, paper_id, file_path)
    return {"success": True, "message": f"'{title}' is being processed in the background."}

@app.get("/api/admin/papers")
def admin_list_papers(request: Request):
    require_admin(request)
    conn = get_db_connection()
    papers = conn.execute("SELECT id,title,authors,year,category,download_count FROM papers ORDER BY created_at DESC").fetchall()
    res = [dict(p) for p in papers]; conn.close()
    return {"papers": res}

@app.delete("/api/admin/papers/{paper_id}")
def admin_delete_paper(paper_id: int, request: Request):
    require_admin(request)
    delete_paper_vectors(paper_id)
    conn = get_db_connection()
    conn.execute("DELETE FROM papers WHERE id=?", (paper_id,)); conn.commit(); conn.close()
    return {"success": True}

@app.post("/api/admin/upload_question_paper")
async def admin_upload_question_paper(
    request: Request, bg_tasks: BackgroundTasks,
    file: UploadFile = File(...), subject: str = Form(""),
    code: str = Form(""), year: str = Form(""),
    semester: str = Form(""), exam_type: str = Form(""),
):
    require_admin(request)
    safe_name = re.sub(r"[^\w\-.]", "_", file.filename)
    file_path = os.path.join(UPLOADS_DIR, safe_name)
    with open(file_path, "wb") as f: f.write(await file.read())
    subject = sanitize(subject) or Path(safe_name).stem.replace("_", " ").title()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO question_papers (subject,code,year,semester,exam_type,file_name,file_path,full_text) VALUES (?,?,?,?,?,?,?,?)",
            (subject, code, year, semester, exam_type, safe_name, file_path, "")
        )
        qp_id = cur.lastrowid; conn.commit()
    finally: conn.close()
    bg_tasks.add_task(process_qp_background, qp_id, file_path)
    return {"success": True, "message": f"Question paper for '{subject}' is being processed."}

@app.get("/api/admin/question_papers")
def admin_list_question_papers(request: Request):
    require_admin(request)
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM question_papers ORDER BY created_at DESC").fetchall()
    res = [dict(r) for r in rows]; conn.close()
    return {"question_papers": res}

@app.delete("/api/admin/question_papers/{qp_id}")
def admin_delete_question_paper(qp_id: int, request: Request):
    require_admin(request)
    delete_question_paper_vectors(qp_id)
    conn = get_db_connection()
    conn.execute("DELETE FROM question_papers WHERE id=?", (qp_id,)); conn.commit(); conn.close()
    return {"success": True}

@app.get("/api/admin/stats")
def admin_stats(request: Request):
    require_admin(request)
    conn = get_db_connection()
    ov = {
        "total_papers":         conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0],
        "total_users":          conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
        "total_downloads":      conn.execute("SELECT SUM(download_count) FROM papers").fetchone()[0] or 0,
        "total_saves":          conn.execute("SELECT COUNT(*) FROM user_library").fetchone()[0],
        "total_flashcard_sets": conn.execute("SELECT COUNT(DISTINCT paper_id) FROM flashcards").fetchone()[0],
        "total_study_attempts": conn.execute("SELECT SUM(total_attempts) FROM flashcards").fetchone()[0] or 0,
    }
    cats      = conn.execute("SELECT category, COUNT(*) as count FROM papers GROUP BY category").fetchall()
    top_dl    = conn.execute("SELECT title, download_count FROM papers ORDER BY download_count DESC LIMIT 5").fetchall()
    top_saved = conn.execute("""SELECT p.title, COUNT(ul.id) as save_count FROM papers p
        JOIN user_library ul ON p.id=ul.paper_id GROUP BY p.id ORDER BY save_count DESC LIMIT 5""").fetchall()
    recent    = conn.execute("""SELECT u.name, p.title, ul.saved_at FROM user_library ul
        JOIN users u ON ul.user_id=u.id JOIN papers p ON ul.paper_id=p.id
        ORDER BY ul.saved_at DESC LIMIT 10""").fetchall()
    conn.close()
    return {"overview": ov, "papers_by_category": [dict(c) for c in cats],
            "top_downloaded": [dict(p) for p in top_dl], "top_saved": [dict(p) for p in top_saved],
            "recent_activity": [dict(a) for a in recent], "new_users_7d": []}

@app.get("/api/admin/users")
def admin_list_users(request: Request):
    require_admin(request)
    conn  = get_db_connection()
    users = conn.execute("""SELECT u.*, (SELECT COUNT(*) FROM user_library WHERE user_id=u.id) as saved_papers
        FROM users u ORDER BY created_at DESC""").fetchall()
    res   = [dict(u) for u in users]; conn.close()
    return {"users": res}

@app.put("/api/admin/users/{user_id}/role")
async def admin_update_user_role(user_id: int, request: Request, data: dict = Body(...)):
    require_admin(request)
    role = data.get("role")
    if role not in ["admin","user"]: raise HTTPException(400, "Invalid role")
    conn = get_db_connection()
    conn.execute("UPDATE users SET role=? WHERE id=?", (role, user_id))
    conn.commit(); conn.close()
    return {"success": True}

@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(user_id: int, request: Request):
    require_admin(request)
    try: milvus_face.delete(f"user_id == {user_id}")
    except: pass
    conn = get_db_connection()
    conn.execute("DELETE FROM user_library WHERE user_id=?", (user_id,))
    conn.execute("DELETE FROM users WHERE id=?", (user_id,))
    conn.commit(); conn.close()
    return {"success": True}

@app.put("/api/admin/papers/{paper_id}")
async def admin_update_paper(paper_id: int, request: Request, data: dict = Body(...)):
    require_admin(request)
    conn = get_db_connection()
    conn.execute("UPDATE papers SET title=?,authors=?,year=?,category=? WHERE id=?",
                 (data["title"], data["authors"], data["year"], data["category"], paper_id))
    conn.execute("DELETE FROM paper_tags WHERE paper_id=?", (paper_id,))
    for tag in data.get("tags", []):
        conn.execute("INSERT INTO paper_tags (paper_id,tag) VALUES (?,?)", (paper_id, tag.strip().lower()))
    conn.commit(); conn.close()
    return {"success": True}

# ── Public: Papers ────────────────────────────────────────────────────────────
@app.get("/api/categories")
def get_categories():
    return {"categories": CATEGORIES}

@app.get("/api/papers")
async def list_papers(request: Request, q: str = "", category: str = "", source: str = "local"):
    require_user(request)
    
    if source == "arxiv" and q:
        arxiv_results = arxiv_client.search_arxiv(q, max_results=15)
        for p in arxiv_results: p['source'] = 'arxiv'
        return {"papers": arxiv_results, "source": "arxiv"}
    
    conn  = get_db_connection()
    sql   = "SELECT id,title,authors,year,category,abstract,download_count,created_at FROM papers WHERE 1=1"
    prms  = []
    is_semantic = False

    if source == "local" and q and len(q) > 3:
        try:
            emb = await generate_query_embedding(q)
            results = milvus_rag.search(
                data=[emb], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=10,
                output_fields=["paper_id"]
            )
            if results and results[0]:
                paper_ids = list(set([h.entity.get("paper_id") for h in results[0] if h.distance > 0.4]))
                if paper_ids:
                    is_semantic = True
                    sql += f" AND id IN ({','.join(['?']*len(paper_ids))})"
                    prms.extend(paper_ids)
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")

    if not is_semantic and q:
        sql += " AND (title LIKE ? OR authors LIKE ? OR abstract LIKE ?)"
        prms.extend([f"%{q}%", f"%{q}%", f"%{q}%"])

    if category:
        sql += " AND category=?"; prms.append(category)

    sql += " ORDER BY created_at DESC LIMIT 30"
    rows = conn.execute(sql, prms).fetchall()
    res = [dict(r) for r in rows]
    conn.close()
    
    return {"papers": res, "source": "local"}
    for r in rows:
        d    = dict(r)
        tags = conn.execute("SELECT tag FROM paper_tags WHERE paper_id=?", (d["id"],)).fetchall()
        d["tags"] = [t["tag"] for t in tags]
        res.append(d)
    conn.close()
    return {"papers": res, "semantic": is_semantic}

@app.get("/api/papers/{paper_id}")
async def get_paper_details(paper_id: int, request: Request):
    require_user(request)
    conn = get_db_connection()
    paper = conn.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
    conn.close()
    if not paper:
        raise HTTPException(404, "Paper not found")
    return dict(paper)

@app.get("/api/papers/{paper_id}/download")
async def download_paper(paper_id: int, request: Request):
    require_user(request)
    conn  = get_db_connection()
    paper = conn.execute("SELECT title, file_path, file_name FROM papers WHERE id=?", (paper_id,)).fetchone()
    if not paper: conn.close(); raise HTTPException(404, "Paper not found")
    if not paper["file_path"] or not os.path.exists(paper["file_path"]):
        conn.close()
        raise HTTPException(404, f"PDF not available for '{paper['title']}'. Upload it via the Admin panel.")
    conn.execute("UPDATE papers SET download_count = download_count + 1 WHERE id=?", (paper_id,))
    conn.commit(); conn.close()
    return FileResponse(paper["file_path"], filename=paper["file_name"], media_type="application/pdf")

@app.get("/api/question_papers")
def list_question_papers(request: Request, q: str = ""):
    require_user(request)
    conn  = get_db_connection()
    sql   = "SELECT id,subject,code,year,semester,exam_type,created_at FROM question_papers WHERE 1=1"
    prms  = []
    if q: sql += " AND (subject LIKE ? OR code LIKE ?)"; prms.extend([f"%{q}%", f"%{q}%"])
    rows  = conn.execute(sql, prms).fetchall()
    res   = [dict(r) for r in rows]; conn.close()
    return {"question_papers": res}

@app.get("/api/papers/{paper_id}/text")
async def get_paper_text(paper_id: int, request: Request, type: str = "research"):
    require_user(request)
    conn  = get_db_connection()
    if type == "manual":
        paper = conn.execute("SELECT title, summary as full_text, summary as abstract FROM saved_papers WHERE id=? AND user_id=?", (paper_id, (require_user(request))["id"])).fetchone()
    else:
        paper = conn.execute("SELECT title, full_text, abstract FROM papers WHERE id=?", (paper_id,)).fetchone()
    conn.close()
    if not paper: raise HTTPException(404, "Paper not found")
    return {
        "full_text": paper["full_text"] or paper["abstract"] or "No text available for this paper."
    }

@app.get("/api/question_papers/{qp_id}/text")
async def get_qp_text(qp_id: int, request: Request):
    require_user(request)
    conn = get_db_connection()
    qp   = conn.execute(
        "SELECT subject, full_text FROM question_papers WHERE id=?", (qp_id,)
    ).fetchone()
    conn.close()
    if not qp: raise HTTPException(404, "Not found")
    return {
        "full_text": qp["full_text"] or "No text available for this exam paper."
    }

@app.get("/api/question_papers/{qp_id}/download")
async def download_question_paper(qp_id: int, request: Request):
    require_user(request)
    conn = get_db_connection()
    qp = conn.execute("SELECT subject, file_path, file_name FROM question_papers WHERE id=?", (qp_id,)).fetchone()
    if not qp: conn.close(); raise HTTPException(404, "Not found")
    if not qp["file_path"] or not os.path.exists(qp["file_path"]):
        conn.close()
        raise HTTPException(404, f"PDF not available for '{qp['subject']}'. Upload via Admin panel.")
    conn.close()
    return FileResponse(qp["file_path"], filename=qp["file_name"] or f"qp_{qp_id}.pdf", media_type="application/pdf")

# ── Library ───────────────────────────────────────────────────────────────────
@app.get("/api/library")
def my_library(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    rows = conn.execute("""
        SELECT p.id, p.title, p.authors, p.year, p.category, p.abstract, p.created_at, ul.is_read
        FROM user_library ul JOIN papers p ON ul.paper_id=p.id WHERE ul.user_id=?
    """, (user["id"],)).fetchall()
    res  = []
    for r in rows:
        d    = dict(r)
        tags = conn.execute("SELECT tag FROM paper_tags WHERE paper_id=?", (d["id"],)).fetchall()
        d["tags"] = [t["tag"] for t in tags]; d["type"] = "research"
        res.append(d)
    manual = conn.execute(
        "SELECT id, title, link as url, summary as abstract, category, is_read, created_at FROM saved_papers WHERE user_id=?",
        (user["id"],)
    ).fetchall()
    for m in manual:
        d = dict(m); d["type"] = "manual"; d["authors"] = "Custom"; d["tags"] = []; res.append(d)
    conn.close()
    res.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
    return {"papers": res}

@app.post("/api/save_paper")
async def save_paper(request: Request, bg_tasks: BackgroundTasks, data: dict = Body(...)):
    user = require_user(request)
    conn = get_db_connection()
    
    title   = sanitize(data.get("title", "Untitled"))
    link    = data.get("link", "")
    summary = data.get("summary", "")
    authors = data.get("authors", "ArXiv")
    cat     = data.get("category", "General")
    
    paper_id = None

    if "paper_id" in data:
        paper_id = data["paper_id"]
        conn.execute("INSERT OR IGNORE INTO user_library (user_id,paper_id) VALUES (?,?)", (user["id"], paper_id))
    else:
        # Check if paper with this title already exists
        existing = conn.execute("SELECT id FROM papers WHERE title=?", (title,)).fetchone()
        if existing:
            paper_id = existing["id"]
        else:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO papers (title, authors, abstract, category) VALUES (?,?,?,?)",
                (title, authors, summary, cat)
            )
            paper_id = cur.lastrowid
            
            if "arxiv.org/pdf/" in link:
                safe_name = re.sub(r"[^\w\-.]", "_", title)[:50] + ".pdf"
                file_path = os.path.join(UPLOADS_DIR, safe_name)
                
                async def arxiv_import_task(pid, url, path):
                    if arxiv_client.download_arxiv_pdf(url, path):
                        conn_bg = get_db_connection()
                        conn_bg.execute("UPDATE papers SET file_path=?, file_name=? WHERE id=?", (path, safe_name, pid))
                        conn_bg.commit()
                        conn_bg.close()
                        await process_paper_background(pid, path)

                bg_tasks.add_task(arxiv_import_task, paper_id, link, file_path)

        conn.execute("INSERT OR IGNORE INTO user_library (user_id,paper_id) VALUES (?,?)", (user["id"], paper_id))
    
    conn.commit(); conn.close()
    return {"success": True, "paper_id": paper_id}

@app.post("/api/add_paper")
async def add_paper(request: Request, data: dict = Body(...)):
    user = require_user(request)
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO saved_papers (user_id, title, link, summary, category) VALUES (?,?,?,?,?)",
        (user["id"], data["title"], data.get("link",""), data.get("summary",""), data.get("category","custom"))
    )
    conn.commit(); conn.close()
    return {"success": True}

@app.post("/api/library/save/{paper_id}")
def save_to_library(paper_id: int, request: Request):
    user = require_user(request)
    conn = get_db_connection()
    conn.execute("INSERT OR IGNORE INTO user_library (user_id,paper_id) VALUES (?,?)", (user["id"], paper_id))
    conn.commit(); conn.close()
    return {"success": True}

@app.delete("/api/library/remove/{paper_id}")
def remove_from_library(paper_id: int, request: Request):
    user = require_user(request)
    conn = get_db_connection()
    conn.execute("DELETE FROM user_library WHERE user_id=? AND paper_id=?", (user["id"], paper_id))
    conn.commit(); conn.close()
    return {"success": True}

@app.post("/api/library/mark_read/{paper_id}")
async def mark_read(paper_id: int, request: Request, data: dict = Body(...)):
    user = require_user(request)
    conn = get_db_connection()
    conn.execute("UPDATE user_library SET is_read=? WHERE user_id=? AND paper_id=?",
                 (1 if data.get("is_read") else 0, user["id"], paper_id))
    conn.commit(); conn.close()
    return {"success": True}

@app.get("/api/all_notes")
async def get_all_notes(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    
    # Get notes from research papers
    res_notes = conn.execute("""
        SELECT p.id, p.title, ul.notes, ul.handwritten_notes, p.category, 'research' as type 
        FROM user_library ul 
        JOIN papers p ON ul.paper_id = p.id 
        WHERE ul.user_id = ? AND (ul.notes IS NOT NULL OR ul.handwritten_notes IS NOT NULL)
    """, (user["id"],)).fetchall()
    
    # Get notes from manual/arxiv papers
    man_notes = conn.execute("""
        SELECT id, title, notes, handwritten_notes, category, 'manual' as type 
        FROM saved_papers 
        WHERE user_id = ? AND (notes IS NOT NULL OR handwritten_notes IS NOT NULL)
    """, (user["id"],)).fetchall()
    
    conn.close()
    return {"notes": [dict(n) for n in res_notes] + [dict(n) for n in man_notes]}

@app.get("/api/library/{paper_id}/notes")
async def get_notes(paper_id: int, request: Request, type: str = "research"):
    user = require_user(request)
    conn = get_db_connection()
    if type == "manual":
        row = conn.execute("SELECT notes, handwritten_notes FROM saved_papers WHERE user_id=? AND id=?", (user["id"], paper_id)).fetchone()
    else:
        row = conn.execute("SELECT notes, handwritten_notes FROM user_library WHERE user_id=? AND paper_id=?", (user["id"], paper_id)).fetchone()
    conn.close()
    return {
        "notes": row["notes"] if row else "",
        "handwritten_notes": row["handwritten_notes"] if row else None
    }

@app.post("/api/library/{paper_id}/notes")
async def save_notes(paper_id: int, request: Request, data: dict = Body(...), type: str = "research"):
    user  = require_user(request)
    notes = data.get("notes", "")
    hw_notes = data.get("handwritten_notes")
    conn  = get_db_connection()
    if type == "manual":
        conn.execute("UPDATE saved_papers SET notes=?, handwritten_notes=? WHERE user_id=? AND id=?", (notes, hw_notes, user["id"], paper_id))
    else:
        exists = conn.execute("SELECT id FROM user_library WHERE user_id=? AND paper_id=?", (user["id"], paper_id)).fetchone()
        if exists:
            conn.execute("UPDATE user_library SET notes=?, handwritten_notes=? WHERE user_id=? AND paper_id=?", (notes, hw_notes, user["id"], paper_id))
        else:
            conn.execute("INSERT INTO user_library (user_id, paper_id, notes, handwritten_notes) VALUES (?,?,?,?)", (user["id"], paper_id, notes, hw_notes))
    conn.commit(); conn.close()
    return {"success": True}

# ── AI Chat (with session memory) ─────────────────────────────────────────────
@app.post("/api/chat")
async def chat(request: Request, data: dict = Body(...)):
    user     = require_user(request)
    query    = sanitize(data.get("message", ""))
    paper_id = data.get("paper_id")
    paper_type = data.get("paper_type", "research") # research or manual
    reset    = data.get("reset", False)

    # Reset session if requested or first message
    if reset or user["id"] not in chat_sessions:
        chat_sessions[user["id"]] = []
    session = chat_sessions[user["id"]]

    context_chunks = []
    paper_info     = ""

    if paper_id:
        conn = get_db_connection()
        if paper_type == "manual":
            p = conn.execute("SELECT title, 'Custom' as authors, summary as full_text FROM saved_papers WHERE id=? AND user_id=?", (paper_id, user["id"])).fetchone()
        else:
            p = conn.execute("SELECT title, authors, abstract, full_text FROM papers WHERE id=?", (paper_id,)).fetchone()
        conn.close()
        if p:
            paper_info = f"Focused Paper: '{p['title']}' by {p["authors"] if p["authors"] else "Unknown"}.\n"
            content = p["full_text"] or p["abstract"] or ""
            context_chunks.append(content[:6000])
    
    # Vector search if research paper
    if paper_id and paper_type != "manual":
        try:
            from core.ai import rerank_chunks
            emb  = await generate_query_embedding(query)
            expr = f"paper_id == {paper_id}"
            
            res_papers = milvus_rag.search(
                data=[emb], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=20,
                output_fields=["text"], expr=expr
            )
            raw_chunks = [h.entity.get("text", "") for h in res_papers[0] if h.distance > 0.3]
            context_chunks.extend(rerank_chunks(query, raw_chunks, top_n=5))
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")
    elif not paper_id:
        # Search all papers
        try:
            from core.ai import rerank_chunks
            emb  = await generate_query_embedding(query)
            res_papers = milvus_rag.search(
                data=[emb], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=15,
                output_fields=["text"]
            )
            raw_chunks = [h.entity.get("text", "") for h in res_papers[0] if h.distance > 0.35]
            
            # ── Confidence Score Calculation ──────────────────────────────────
            # Calculate mean similarity of top results to estimate confidence
            if res_papers[0]:
                avg_sim = sum(h.distance for h in res_papers[0][:3]) / len(res_papers[0][:3])
                confidence = round(min(avg_sim * 1.15, 0.99) * 100, 1)
            else:
                confidence = 0.0

            context_chunks.extend(rerank_chunks(query, raw_chunks, top_n=5))
            
            res_qp = milvus_qp.search(
                data=[emb], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=10, output_fields=["text"]
            )
            qp_chunks = [h.entity.get("text", "") for h in res_qp[0] if h.distance > 0.3]
            context_chunks.extend(rerank_chunks(query, qp_chunks, top_n=3))
        except Exception as e:
            logger.warning(f"Global vector search failed: {e}")

    # ── Multi-Document Cross-Referencing ──────────────────────────────────────
    # If paper_id was specified, we can add a few global results to allow cross-referencing.
    if paper_id and len(context_chunks) < 5:
        try:
            emb_global = await generate_query_embedding(query)
            res_global = milvus_rag.search(
                data=[emb_global], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=5,
                output_fields=["text"], expr=f"paper_id != {paper_id}"
            )
            global_chunks = [h.entity.get("text", "") for h in res_global[0] if h.distance > 0.4]
            context_chunks.extend(global_chunks)
        except: pass

    if not context_chunks:
        conn = get_db_connection()
        rows = conn.execute(
            "SELECT title, full_text FROM papers WHERE full_text IS NOT NULL AND full_text != '' ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
        for r in rows: context_chunks.append(f"Paper: {r['title']}\n{r['full_text'][:1000]}")
        conn.close()

    context = "\n---\n".join(context_chunks)

    system_prompt = (
        "You are a professional Research Assistant for an academic portal. "
        "Answer based on the provided context from research papers. "
        "Be concise, accurate, and well-structured. "
        "You remember the conversation history within this session."
    )

    user_message = (
        f"{paper_info}"
        f"Context from library:\n{context}\n\n"
        f"Question: {query}"
    )

    # Build messages with history (last 6 turns)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(session[-6:])
    messages.append({"role": "user", "content": user_message})

    reply = ""
    try:
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=4096,
            temperature=0.7,
        )
        reply = response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"Groq chat error: {e}")
        reply = await generate_ai_content(user_message)

    # Save clean message pair to session
    session.append({"role": "user",      "content": query})
    session.append({"role": "assistant", "content": reply})
    if len(session) > 20:
        chat_sessions[user["id"]] = session[-20:]

    conf_score = confidence if 'confidence' in locals() else 85.0
    return {"success": True, "response": reply, "confidence": conf_score}

@app.post("/api/chat/reset")
async def reset_chat(request: Request):
    user = require_user(request)
    chat_sessions[user["id"]] = []
    return {"success": True}

# ── AI Summarize (multi-level) ────────────────────────────────────────────────
@app.get("/api/summarize/{paper_id}")
async def summarize_paper(paper_id: int, request: Request, level: str = "expert", type: str = "research"):
    user = require_user(request)
    conn  = get_db_connection()
    if type == "manual":
        paper = conn.execute("SELECT title, 'Custom' as authors, summary as full_text, summary as abstract FROM saved_papers WHERE id=? AND user_id=?", (paper_id, user["id"])).fetchone()
    else:
        paper = conn.execute("SELECT title, authors, abstract, full_text FROM papers WHERE id=?", (paper_id,)).fetchone()
    conn.close()
    if not paper: raise HTTPException(404, "Paper not found")

    content = paper["full_text"] or paper["abstract"] or ""
    if not content: return {"summary": "No content available to summarize.", "level": level}

    level = level.lower().strip()
    level_prompts = {
        "expert": (
            "You are an expert academic summarizer writing for a PhD-level audience. "
            "Use technical terminology. Provide: **Overview**, **Key Contributions**, "
            "**Methodology**, **Key Findings**, **Significance**."
        ),
        "undergraduate": (
            "You are summarizing for a final-year undergraduate student. "
            "Explain concepts clearly without heavy jargon. "
            "Provide: **What this paper is about**, **The main idea**, "
            "**How they did it**, **What they found**, **Why it matters**."
        ),
        "eli5": (
            "Explain this research paper to a curious 12-year-old. "
            "Use very simple language and everyday analogies. "
            "Provide: **The Big Question**, **The Cool Idea**, "
            "**How They Tested It**, **What They Discovered**, **Why We Should Care**."
        ),
    }
    instruction = level_prompts.get(level, level_prompts["expert"])
    prompt = f"{instruction}\n\nPaper: {paper['title']} by {paper['authors']}\n\nContent:\n{content[:8000]}"
    return {"summary": await generate_ai_content(prompt), "level": level, "paper_title": paper["title"]}

@app.get("/api/summarize_qp/{qp_id}")
async def summarize_question_paper(qp_id: int, request: Request):
    require_user(request)
    conn = get_db_connection()
    qp   = conn.execute("SELECT subject, code, year, semester, exam_type, full_text FROM question_papers WHERE id=?", (qp_id,)).fetchone()
    conn.close()
    if not qp: raise HTTPException(404, "Question paper not found")
    content = qp["full_text"] or ""
    if not content: return {"summary": "No content available."}
    prompt = (
        f"Analyze this question paper.\nSubject: {qp['subject']} | Year: {qp['year']}\n\n"
        f"Content:\n{content[:8000]}\n\n"
        "Provide: **Topics Covered**, **Question Pattern**, **Key Focus Areas**, **Preparation Tips**."
    )
    return {"summary": await generate_ai_content(prompt)}

# ── Audio TTS ─────────────────────────────────────────────────────────────────
@app.get("/api/audio/{paper_id}")
async def get_audio_summary(paper_id: int, request: Request, level: str = "undergraduate", type: str = "research"):
    require_user(request)
    conn  = get_db_connection()
    if type == "manual":
        paper = conn.execute("SELECT title, summary as full_text, summary as abstract FROM saved_papers WHERE id=? AND user_id=?", (paper_id, (require_user(request))["id"])).fetchone()
    else:
        paper = conn.execute("SELECT title, full_text, abstract FROM papers WHERE id=?", (paper_id,)).fetchone()
    conn.close()
    if not paper: raise HTTPException(404)
    content = (paper["full_text"] or paper["abstract"] or "")[:4000]
    if not content: raise HTTPException(404, "No content available")

    prompt = (
        f"Create a concise 200-word spoken summary of '{paper['title']}' "
        "suitable for listening while commuting. Use natural conversational sentences, no bullet points. "
        f"Content:\n{content}"
    )
    summary = await generate_ai_content(prompt)

    try:
        from gtts import gTTS
        tts = gTTS(text=summary, lang="en", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return StreamingResponse(
            buf, media_type="audio/mpeg",
            headers={"Content-Disposition": f'inline; filename="summary_{paper_id}.mp3"'}
        )
    except ImportError:
        raise HTTPException(500, "gTTS not installed. Run: pip install gTTS")
    except Exception as e:
        raise HTTPException(500, f"Audio generation failed: {e}")

# ── Flashcards ────────────────────────────────────────────────────────────────
@app.get("/api/flashcards/{paper_id}")
async def get_flashcards(paper_id: int, request: Request):
    require_user(request)
    conn  = get_db_connection()
    cards = conn.execute("SELECT * FROM flashcards WHERE paper_id=?", (paper_id,)).fetchall()
    
    if not cards:
        paper = conn.execute("SELECT title, full_text FROM papers WHERE id=?", (paper_id,)).fetchone()
        if paper and paper["full_text"]:
            full_text = paper["full_text"]
            # Sliding window: 3000 chars with 500 char overlap
            windows = [full_text[i:i+3000] for i in range(0, min(len(full_text), 15000), 2500)]
            
            all_generated = []
            for i, window in enumerate(windows[:5]): # Max 5 windows to prevent token bloat
                prompt = (
                    f"Generate 2-3 unique flashcards for: {paper['title']} (Part {i+1}).\n"
                    f"Content: {window}\n\n"
                    "Return ONLY a JSON list with objects having 'q' and 'a' keys. No markdown."
                )
                try:
                    raw = await generate_fast_ai_content(prompt)
                    clean = re.sub(r"```json|```", "", raw).strip()
                    data = json.loads(clean[clean.find("["):clean.rfind("]")+1])
                    all_generated.extend(data)
                except Exception as e:
                    logger.error(f"Flashcard window {i} error: {e}")

            # Save unique cards
            seen_qs = set()
            for c in all_generated:
                if c["q"] not in seen_qs:
                    conn.execute("INSERT INTO flashcards (paper_id, question, answer) VALUES (?,?,?)",
                                 (paper_id, c["q"], c["a"]))
                    seen_qs.add(c["q"])
            conn.commit()
            cards = conn.execute("SELECT * FROM flashcards WHERE paper_id=?", (paper_id,)).fetchall()
            
    res = [dict(c) for c in cards]; conn.close()
    return {"flashcards": res}

@app.post("/api/flashcards/{card_id}/submit")
async def submit_flashcard(card_id: int, request: Request, data: dict = Body(...)):
    user = require_user(request)
    conn = get_db_connection()
    card = conn.execute("SELECT * FROM flashcards WHERE id=?", (card_id,)).fetchone()
    if not card: conn.close(); raise HTTPException(404)
    q = data.get("quality", 3)
    i, e, r = card["sm2_interval"], card["sm2_easiness"], card["sm2_repetitions"]
    if q >= 3:
        if r == 0:   i = 1
        elif r == 1: i = 6
        else:        i = round(i * e)
        r += 1
    else: r = 0; i = 1
    e = max(1.3, e + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
    next_review = (datetime.datetime.now() + datetime.timedelta(days=i)).isoformat()
    conn.execute("""UPDATE flashcards SET sm2_interval=?,sm2_easiness=?,sm2_repetitions=?,next_review=?,
        total_attempts=total_attempts+1, correct_count=correct_count+? WHERE id=?""",
        (i, e, r, next_review, 1 if q >= 3 else 0, card_id))
    conn.execute("UPDATE users SET study_streak=study_streak+1 WHERE id=?", (user["id"],))
    conn.commit(); conn.close()
    return {"success": True, "next_review": next_review}

# ── Quiz (with SM-2 feedback loop) ───────────────────────────────────────────
@app.post("/api/quiz/generate")
async def generate_quiz(request: Request, data: dict = Body(...)):
    user       = require_user(request)
    paper_ids  = data.get("paper_ids", [])
    paper_type = data.get("paper_type", "research") # research or manual
    difficulty = data.get("difficulty", "medium")
    num_q      = min(int(data.get("num_questions", 5)), 15)

    if not paper_ids: raise HTTPException(400, "Provide at least one paper_id")

    conn = get_db_connection()
    contexts = []; titles = []
    for pid in paper_ids[:3]:
        if paper_type == "manual":
            p = conn.execute("SELECT title, summary as full_text FROM saved_papers WHERE id=? AND user_id=?", (pid, user["id"])).fetchone()
        else:
            p = conn.execute("SELECT title, full_text, abstract FROM papers WHERE id=?", (pid,)).fetchone()
        
        if p:
            titles.append(p["title"])
            content = p["full_text"] or p["abstract"] or ""
            contexts.append(f"Paper: {p['title']}\n{content[:3000]}")
    conn.close()

    if not contexts: raise HTTPException(404, "No content found for selected papers")

    difficulty_note = {
        "easy":   "Focus on basic definitions and recall.",
        "medium": "Include application and comprehension questions.",
        "hard":   "Focus on analysis and connecting multiple concepts.",
    }.get(difficulty, "Include a mix of question types.")

    prompt = (
        f"Generate exactly {num_q} MCQ questions. {difficulty_note}\n\n"
        f"Content:\n{''.join(contexts)}\n\n"
        "Return ONLY a valid JSON array:\n"
        '[{"question":"...","options":{"A":"...","B":"...","C":"...","D":"..."},"correct":"A","explanation":"..."}]'
    )

    try:
        raw       = await generate_fast_ai_content(prompt)
        logger.info(f"Raw AI response: {raw}")
        
        # More robust JSON extraction
        clean     = raw.strip()
        # Remove markdown code blocks if present
        if clean.startswith("```"):
            clean = re.sub(r"^```(json)?\n?", "", clean)
            clean = re.sub(r"\n?```$", "", clean)
        
        start_idx = clean.find("[")
        end_idx   = clean.rfind("]")
        
        if start_idx == -1 or end_idx == -1:
            logger.error(f"Failed to find JSON array in AI response. Response start: {raw[:100]}")
            raise ValueError(f"No JSON array found in AI response. Content: {raw[:50]}...")
            
        json_str = clean[start_idx:end_idx+1]
        
        # Remove potential trailing commas or other artifacts that break json.loads
        # This is a simple regex to remove trailing commas before closing braces/brackets
        json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
        
        try:
            questions = json.loads(json_str)
        except json.JSONDecodeError as je:
            logger.error(f"JSON decode failed for: {json_str}")
            raise ValueError(f"Invalid JSON from AI: {str(je)}")

        conn2 = get_db_connection()
        conn2.execute(
            "INSERT INTO quizzes (paper_ids, title, difficulty, questions_json) VALUES (?,?,?,?)",
            (json.dumps(paper_ids), f"Quiz: {', '.join(titles[:2])}{'...' if len(titles)>2 else ''}", difficulty, json.dumps(questions))
        )
        quiz_id = conn2.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn2.commit(); conn2.close()
        return {"quiz_id": quiz_id, "title": f"Quiz on {', '.join(titles)}", "questions": questions}
    except Exception as e:
        logger.error(f"Quiz generation error: {e}")
        raise HTTPException(500, f"Failed to generate quiz: {str(e)}")

@app.post("/api/quiz/{quiz_id}/submit")
async def submit_quiz(quiz_id: int, request: Request, data: dict = Body(...)):
    user    = require_user(request)
    answers = data.get("answers", {})

    conn  = get_db_connection()
    quiz  = conn.execute("SELECT * FROM quizzes WHERE id=?", (quiz_id,)).fetchone()
    if not quiz: conn.close(); raise HTTPException(404, "Quiz not found")

    questions = json.loads(quiz["questions_json"])
    paper_ids = json.loads(quiz["paper_ids"])
    results   = []
    score     = 0

    for i, q in enumerate(questions):
        chosen     = answers.get(str(i), "")
        is_correct = chosen.upper() == q["correct"].upper()
        if is_correct: score += 1
        results.append({
            "question":    q["question"],
            "your_answer": chosen,
            "correct":     q["correct"],
            "is_correct":  is_correct,
            "explanation": q.get("explanation", ""),
        })

    total      = len(questions)
    percentage = round((score / total) * 100) if total else 0

    # ── Auto-Complete Feature ────────────────────────────────────────────────
    # If student scores 80% or higher, automatically mark associated papers as read
    auto_completed = False
    if percentage >= 80:
        for pid in paper_ids:
            conn.execute("UPDATE user_library SET is_read=1 WHERE user_id=? AND paper_id=?", (user["id"], pid))
            conn.execute("UPDATE saved_papers SET is_read=1 WHERE user_id=? AND id=?", (user["id"], pid))
        auto_completed = True
        logger.info(f"User {user['id']} auto-completed {len(paper_ids)} papers via high quiz score ({percentage}%)")

    # ── SM-2 Feedback Loop ────────────────────────────────────────────────────
    # Map quiz score to SM-2 quality and update flashcard intervals
    if percentage < 40:   sm2_quality = 1   # Failed — reset intervals to 1 day
    elif percentage < 60: sm2_quality = 2   # Hard
    elif percentage < 80: sm2_quality = 3   # Okay
    else:                 sm2_quality = 5   # Easy — extend interval

    for pid in paper_ids:
        flashcards = conn.execute(
            "SELECT id, sm2_interval, sm2_easiness, sm2_repetitions FROM flashcards WHERE paper_id=?", (pid,)
        ).fetchall()
        for card in flashcards:
            q_val = sm2_quality
            i_val = card["sm2_interval"]
            e_val = card["sm2_easiness"]
            r_val = card["sm2_repetitions"]
            if q_val >= 3:
                if r_val == 0:   i_val = 1
                elif r_val == 1: i_val = 6
                else:            i_val = round(i_val * e_val)
                r_val += 1
            else:
                r_val = 0; i_val = 1
            e_val       = max(1.3, e_val + (0.1 - (5 - q_val) * (0.08 + (5 - q_val) * 0.02)))
            next_review = (datetime.datetime.now() + datetime.timedelta(days=i_val)).isoformat()
            conn.execute("""UPDATE flashcards SET sm2_interval=?,sm2_easiness=?,sm2_repetitions=?,next_review=?
                WHERE id=?""", (i_val, e_val, r_val, next_review, card["id"]))
        if flashcards:
            logger.info(f"Updated {len(flashcards)} flashcards for paper {pid} (SM2 quality={sm2_quality})")

    conn.execute(
        "INSERT INTO quiz_attempts (quiz_id, user_id, score, total, percentage, attempted_at) VALUES (?,?,?,?,?,?)",
        (quiz_id, user["id"], score, total, percentage, datetime.datetime.now().isoformat())
    )
    conn.commit()

    # AI feedback
    feedback = ""
    wrong    = [r for r in results if not r["is_correct"]]
    if wrong:
        wrong_summary = "\n".join([
            f"- {w['question'][:80]} (chose {w['your_answer']}, correct: {w['correct']})"
            for w in wrong[:4]
        ])
        try:
            feedback = await generate_ai_content(
                f"Student scored {score}/{total} ({percentage}%).\nWrong answers:\n{wrong_summary}\n\n"
                "Give 2-3 sentences of specific, encouraging study advice."
            )
        except Exception:
            feedback = f"You scored {percentage}%. Review the topics where you made mistakes."

    conn.close()
    return {
        "score": score, "total": total, "percentage": percentage,
        "results": results, "feedback": feedback,
        "sm2_updated": True, "sm2_quality": sm2_quality,
        "auto_completed": auto_completed
    }

@app.get("/api/quiz/history/{paper_id}")
async def quiz_history(paper_id: int, request: Request):
    require_user(request)
    conn    = get_db_connection()
    quizzes = conn.execute(
        "SELECT id, title, difficulty, created_at FROM quizzes WHERE paper_ids LIKE ?",
        (f"%{paper_id}%",)
    ).fetchall()
    conn.close()
    return {"quizzes": [dict(q) for q in quizzes]}

# ── Literature Synthesis ──────────────────────────────────────────────────────
@app.post("/api/synthesize")
async def synthesize_literature(request: Request, data: dict = Body(...)):
    require_user(request)
    topic     = sanitize(data.get("topic", ""))
    paper_ids = data.get("paper_ids", [])
    if not topic: raise HTTPException(400, "Topic required")

    conn = get_db_connection()

    # Semantic search if no specific papers given
    if not paper_ids:
        try:
            emb     = await generate_query_embedding(topic)
            results = milvus_rag.search(
                data=[emb], anns_field="embedding",
                param={"metric_type": "COSINE"}, limit=15,
                output_fields=["paper_id"]
            )
            if results and results[0]:
                paper_ids = list(set([
                    h.entity.get("paper_id") for h in results[0] if h.distance > 0.35
                ]))[:5]
        except Exception as e:
            logger.warning(f"Semantic search for synthesis failed: {e}")

    if not paper_ids:
        rows      = conn.execute("SELECT id FROM papers WHERE full_text IS NOT NULL AND full_text != '' ORDER BY created_at DESC LIMIT 5").fetchall()
        paper_ids = [r["id"] for r in rows]

    if not paper_ids:
        conn.close()
        return {"synthesis": "No papers with content found in your library. Upload some PDFs first."}

    paper_contexts = []
    for pid in paper_ids[:5]:
        p = conn.execute("SELECT title, authors, year, full_text, abstract FROM papers WHERE id=?", (pid,)).fetchone()
        if p:
            content = (p["full_text"] or p["abstract"] or "")[:2000]
            paper_contexts.append({
                "id": pid, "title": p["title"],
                "authors": p["authors"] or "Unknown", "year": p["year"] or "N/A",
                "content": content,
            })
    conn.close()

    if not paper_contexts:
        return {"synthesis": "Could not retrieve content from selected papers."}

    papers_block = "\n\n".join([
        f"[Paper {i+1}]: \"{p['title']}\" by {p['authors']} ({p['year']})\n{p['content']}"
        for i, p in enumerate(paper_contexts)
    ])

    prompt = (
        f"You are an expert academic literature reviewer.\n"
        f"Analyze {len(paper_contexts)} papers on: \"{topic}\"\n\n"
        f"{papers_block}\n\n"
        "Write a structured literature review with:\n"
        "**1. Overview** — how this topic is addressed across these papers.\n"
        "**2. Common Findings** — 3-5 key points of consensus.\n"
        "**3. Conflicting Views** — where papers disagree, citing titles.\n"
        "**4. Research Gaps** — unanswered questions.\n"
        "**5. Recommended Reading Order** — rank papers for a newcomer with one sentence each."
    )

    synthesis = await generate_ai_content(prompt)
    return {
        "topic":     topic,
        "papers":    [{"id": p["id"], "title": p["title"], "year": p["year"]} for p in paper_contexts],
        "synthesis": synthesis,
    }

# ── Stats & Analytics ─────────────────────────────────────────────────────────
@app.get("/api/stats")
def stats(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    total      = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    saved_rows = conn.execute("SELECT is_read FROM user_library WHERE user_id=?", (user["id"],)).fetchall()
    saved      = len(saved_rows)
    read       = sum(1 for r in saved_rows if r["is_read"])
    streak     = conn.execute("SELECT study_streak FROM users WHERE id=?", (user["id"],)).fetchone()[0] or 0
    fc_stats   = conn.execute("""SELECT SUM(correct_count), SUM(total_attempts) FROM flashcards fc
        JOIN user_library ul ON fc.paper_id=ul.paper_id WHERE ul.user_id=?""", (user["id"],)).fetchone()
    mastery    = int((fc_stats[0]/fc_stats[1])*100) if fc_stats and fc_stats[1] else 0
    due_cards  = conn.execute("""SELECT COUNT(*) FROM flashcards fc
        JOIN user_library ul ON fc.paper_id=ul.paper_id
        WHERE ul.user_id=? AND (next_review IS NULL OR next_review<=?)""",
        (user["id"], datetime.datetime.now().isoformat())).fetchone()[0]
    conn.close()
    return {"total_papers": total, "saved": saved, "read": read,
            "mastery": mastery, "due_cards": due_cards, "streak": streak}

@app.get("/api/study_stats")
async def study_stats(request: Request):
    user  = require_user(request)
    conn  = get_db_connection()
    total = (conn.execute("SELECT COUNT(*) FROM user_library WHERE user_id=?", (user["id"],)).fetchone()[0] +
             conn.execute("SELECT COUNT(*) FROM saved_papers WHERE user_id=?", (user["id"],)).fetchone()[0])
    read  = (conn.execute("SELECT COUNT(*) FROM user_library WHERE user_id=? AND is_read=1", (user["id"],)).fetchone()[0] +
             conn.execute("SELECT COUNT(*) FROM saved_papers WHERE user_id=? AND is_read=1", (user["id"],)).fetchone()[0])
    conn.close()
    return {"total_papers": total, "read_papers": read, "progress": int((read/total*100) if total else 0)}

@app.get("/api/analytics")
async def get_analytics(request: Request):
    user = require_user(request)
    conn = get_db_connection()

    fc_stats = conn.execute("""
        SELECT SUM(correct_count) as correct, SUM(total_attempts) as total
        FROM flashcards fc JOIN user_library ul ON fc.paper_id=ul.paper_id WHERE ul.user_id=?
    """, (user["id"],)).fetchone()
    mastery = int((fc_stats["correct"]/fc_stats["total"])*100) if fc_stats and fc_stats["total"] else 0

    cats = conn.execute("""
        SELECT p.category, COUNT(*) as count FROM user_library ul
        JOIN papers p ON ul.paper_id=p.id WHERE ul.user_id=? GROUP BY p.category
    """, (user["id"],)).fetchall()

    quiz_history = conn.execute("""
        SELECT qa.percentage, qa.score, qa.total, qa.attempted_at, q.title
        FROM quiz_attempts qa JOIN quizzes q ON qa.quiz_id=q.id
        WHERE qa.user_id=? ORDER BY qa.attempted_at DESC LIMIT 10
    """, (user["id"],)).fetchall()

    due_cards = conn.execute("""
        SELECT p.title, COUNT(fc.id) as due FROM flashcards fc
        JOIN papers p ON fc.paper_id=p.id JOIN user_library ul ON p.id=ul.paper_id
        WHERE ul.user_id=? AND (fc.next_review IS NULL OR fc.next_review<=?)
        GROUP BY p.id ORDER BY due DESC LIMIT 5
    """, (user["id"], datetime.datetime.now().isoformat())).fetchall()

    total_saved = conn.execute("SELECT COUNT(*) FROM user_library WHERE user_id=?", (user["id"],)).fetchone()[0]
    total_read  = conn.execute("SELECT COUNT(*) FROM user_library WHERE user_id=? AND is_read=1", (user["id"],)).fetchone()[0]

    per_paper = conn.execute("""
        SELECT p.title, fc.correct_count, fc.total_attempts,
               CASE WHEN fc.total_attempts > 0
                    THEN ROUND(fc.correct_count * 100.0 / fc.total_attempts) ELSE 0 END as accuracy
        FROM flashcards fc JOIN papers p ON fc.paper_id=p.id
        JOIN user_library ul ON p.id=ul.paper_id WHERE ul.user_id=? ORDER BY accuracy DESC
    """, (user["id"],)).fetchall()

    conn.close()
    return {
        "mastery":              mastery,
        "streak":               user["study_streak"],
        "categories":           [dict(c) for c in cats],
        "quiz_history":         [dict(q) for q in quiz_history],
        "due_cards":            [dict(d) for d in due_cards],
        "reading":              {"saved": total_saved, "read": total_read},
        "per_paper_accuracy":   [dict(p) for p in per_paper],
    }

@app.get("/api/daily_digest")
async def daily_digest(request: Request):
    user = require_user(request)
    conn = get_db_connection()
    
    # Get user's preferred categories
    cats = conn.execute("""
        SELECT category, COUNT(*) as count FROM user_library ul
        JOIN papers p ON ul.paper_id=p.id WHERE ul.user_id=? 
        GROUP BY p.category ORDER BY count DESC LIMIT 3
    """, (user["id"],)).fetchall()
    
    preferred_cats = [c["category"] for c in cats] or ["Machine Learning"]
    
    # Get latest papers from ArXiv
    new_papers = arxiv_client.get_latest_papers(preferred_cats, limit_per_cat=2)
    
    if not new_papers:
        conn.close()
        return {"success": True, "digest": "No new papers found today for your interests.", "papers": []}
    
    # Generate AI summary for the digest
    papers_str = "\n".join([f"- {p['title']} ({p['authors']}): {p['summary'][:200]}..." for p in new_papers])
    prompt = (
        f"You are a Research Assistant. Here are some new papers on ArXiv that match the user's interests "
        f"({', '.join(preferred_cats)}):\n\n{papers_str}\n\n"
        "Provide a short, motivating summary (2-3 sentences) explaining why these papers are worth checking out today. "
        "Keep it professional and encouraging."
    )
    
    summary = await generate_ai_content(prompt)
    conn.close()
    
    return {
        "success": True,
        "digest": summary,
        "papers": new_papers[:5] 
    }

@app.get("/api/gap_finder")
async def gap_finder(request: Request):
    user   = require_user(request)
    conn   = get_db_connection()
    papers = conn.execute("""SELECT p.title FROM user_library ul
        JOIN papers p ON ul.paper_id=p.id WHERE ul.user_id=? LIMIT 5""", (user["id"],)).fetchall()
    conn.close()
    if not papers: return {"gap": "Save some papers to your library first to find research gaps!"}
    titles = [p["title"] for p in papers]
    return {"gap": await generate_ai_content(
        f"Analyze these papers: {', '.join(titles)}. Identify 3 research gaps or future directions. Be concise."
    )}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)