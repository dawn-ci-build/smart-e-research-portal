# 🚀 Smart E-Research Portal (v2.1)

A feature-rich, AI-powered academic research platform designed for students and researchers. It integrates advanced biometric authentication, vector-based semantic search, and multi-level AI summarization to streamline the study process.

---

## ✨ Key Features

### 🔐 Advanced Authentication
- **Face ID Login:** Secure biometric access using InsightFace (512-dim embeddings).
- **Liveness Detection:** Integrated eye-blink detection via MediaPipe to prevent spoofing.
- **JWT Security:** Robust session management with HTTP-only cookies.

### 🧠 AI-Powered Research (RAG)
- **Semantic Search:** Find papers based on meaning rather than just keywords using Milvus Lite and `all-MiniLM-L6-v2`.
- **Intelligent Chat:** Ask questions directly to your library. The system uses **Retrieval-Augmented Generation (RAG)** with Cross-Encoder re-ranking for high-precision answers.
- **Literature Synthesis:** Automatically generate structured reviews and identify research gaps across multiple papers.

### 📚 Study Tools
- **Multi-Level Summarization:** Get summaries tailored for different audiences: **Expert (PhD level)**, **Undergraduate**, or **ELI5 (Explain Like I'm 5)**.
- **Audio Summaries:** Generate TTS (Text-to-Speech) MP3s for "reading" on the go.
- **Smart Flashcards:** AI-generated flashcards with a built-in **SM-2 Spaced Repetition** algorithm.
- **Adaptive Quizzes:** Dynamic MCQ generation based on your library with a feedback loop that updates your mastery level.

### 📂 Library Management
- **Private Library Watcher:** Automatically indexes new PDFs added to the `uploads/` or `private_library/` folders.
- **Handwritten Notes:** Support for saving both text-based and digitized handwritten notes for each paper.
- **Competitive Exam Integration:** Quick access to resources for GATE, UGC NET, GRE, and ArXiv.

---

## 🛠️ Tech Stack

- **Backend:** FastAPI (Python 3.10+)
- **Vector DB:** Milvus Lite (Local storage)
- **Database:** SQLite (User metadata & Study stats)
- **AI Models:**
  - **LLMs:** Groq (Llama 3.3 70B) with Gemini 1.5 Flash fallback.
  - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim).
  - **Re-ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - **Face ID:** `insightface` & `mediapipe`.
- **Frontend:** Vanilla JS / HTML5 / CSS3 (SPA architecture).

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10 or higher.
- A Groq API Key (Recommended) or Gemini API Key.

### 2. Installation
```bash
# Clone the repository
git clone <repository-url>
cd major-project

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup
Create a `.env` file in the root directory:
```env
SECRET_KEY=your_super_secret_jwt_key
GROQ_API_KEY=gsk_your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
HF_TOKEN=your_huggingface_token_optional
```

### 4. Database Initialisation
The system automatically handles database creation and seeding on the first run.
```bash
python app.py
```
Visit `http://localhost:8000` to start exploring.

---

## 📂 Project Structure

- `core/`: Backend logic (AI, Database, Face ID, Watcher).
- `static/`: Frontend assets (HTML, CSS, JS).
- `uploads/`: Repository for research PDFs.
- `private_library/`: Additional storage for study guides.
- `tests/`: Unit and integration test suites.
- `users.db`: SQLite database for metadata.
- `milvus_face.db`: Milvus Lite vector storage.

---

## 🛡️ License & Disclaimer
This project is for educational and research purposes. Ensure you have the rights to the PDFs you upload. AI responses should be cross-verified for academic accuracy.
