"""
core/ai.py — AI backend
- Embeddings : sentence-transformers all-MiniLM-L6-v2  → 384-dim (local, no quota)
- Re-ranking : cross-encoder ms-marco-MiniLM-L-6-v2 (local, high precision)
- Generation : Groq API (fallback to Gemini 1.5 Flash)
"""
import os
import logging
import asyncio
import json
import re
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# ── Dimension constant — must match database.py EMBEDDING_DIM ────────────────
EMBEDDING_DIM = 384   # all-MiniLM-L6-v2 native output

# ── Global model instances ────────────────────────────────────────────────────
_st_model      = None
_groq_client   = None
_genai_model   = None
_cross_encoder = None

# Models in priority order — versatile first, fast fallback, then mixtral
_groq_models  = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]

# Fast models for high-volume tasks (Flashcards, Quiz, Chunks)
_groq_fast_models = [
    "llama-3.1-8b-instant",
    "llama-3.2-3b-preview",
]

def init_ai_models():
    """Call once at startup (inside lifespan) to warm up models."""
    global _st_model, _groq_client, _genai_model, _cross_encoder

    # 0. HuggingFace Login
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        try:
            from huggingface_hub import login
            login(token=hf_token)
            logger.info("✅ HuggingFace Hub authenticated")
        except Exception as e:
            logger.warning(f"HF Login failed: {e}")

    # 1. Local sentence-transformer
    try:
        from sentence_transformers import SentenceTransformer
        if _st_model is None:
            logger.info("📥  Loading SentenceTransformer (all-MiniLM-L6-v2) …")
            _st_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info(f"✅  Embedding model ready — dim: {_st_model.get_sentence_embedding_dimension()}")
    except Exception as e:
        logger.error(f"Failed to load sentence-transformers: {e}")

    # 2. Cross-Encoder re-ranker
    try:
        from sentence_transformers import CrossEncoder
        if _cross_encoder is None:
            logger.info("📥  Loading Cross-Encoder (ms-marco-MiniLM-L-6-v2) …")
            _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("✅  Cross-encoder re-ranker ready")
    except Exception as e:
        logger.warning(f"Cross-encoder not loaded: {e}")

    # 3. Groq client
    if GROQ_API_KEY:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=GROQ_API_KEY)
            logger.info(f"✅  Groq ready ({', '.join(_groq_models)})")
        except Exception as e:
            logger.error(f"Groq setup failed: {e}")
    else:
        logger.warning("⚠️  GROQ_API_KEY missing — primary AI disabled")

    # 4. Gemini fallback
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            _genai_model = genai.GenerativeModel("gemini-1.5-flash")
            logger.info("✅  Gemini fallback ready")
        except Exception as e:
            logger.error(f"Gemini setup failed: {e}")


# ── Text generation ───────────────────────────────────────────────────────────
async def generate_ai_content(prompt: str, model_list: list = None) -> str:
    """Tries models in order; falls back to Gemini if available."""
    target_models = model_list if model_list else _groq_models
    
    # 1. Try Groq
    if _groq_client:
        for model_name in target_models:
            try:
                response = await asyncio.to_thread(
                    _groq_client.chat.completions.create,
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a professional Research Assistant. Be concise and accurate."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=4096,
                    temperature=0.7,
                )
                text = response.choices[0].message.content
                if text: return text
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["rate_limit", "429", "quota", "overloaded"]):
                    logger.warning(f"Groq {model_name} busy, trying next...")
                    continue
                logger.error(f"Groq error ({model_name}): {e}")
                break 

    # 2. Try Gemini Fallback
    if _genai_model:
        try:
            logger.info("🔄 Falling back to Gemini...")
            response = await asyncio.to_thread(_genai_model.generate_content, prompt)
            return response.text
        except Exception as e:
            logger.error(f"Gemini fallback failed: {e}")

    return "⚠️ AI services are currently unavailable. Please check your API keys."

async def generate_fast_ai_content(prompt: str) -> str:
    """Uses the fastest available models for bulk tasks like flashcards."""
    return await generate_ai_content(prompt, model_list=_groq_fast_models)


# ── Embeddings ───────────────────────────────────────────────────────────────
async def generate_text_embedding(text: str) -> list[float]:
    global _st_model
    if _st_model is None: init_ai_models()
    if _st_model is None: return [0.0] * EMBEDDING_DIM
    try:
        vec = await asyncio.to_thread(_st_model.encode, text, normalize_embeddings=True)
        return vec.tolist()
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        return [0.0] * EMBEDDING_DIM

async def generate_query_embedding(text: str) -> list[float]:
    return await generate_text_embedding(text)


def rerank_chunks(query: str, chunks: list[str], top_n: int = 5) -> list[str]:
    """Score chunks against query using a Cross-Encoder, return top_n."""
    if not _cross_encoder or not chunks:
        return chunks[:top_n]
    try:
        pairs = [[query, c] for c in chunks]
        scores = _cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_n]]
    except Exception as e:
        logger.error(f"Rerank error: {e}")
        return chunks[:top_n]
