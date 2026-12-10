"""
seed_data.py — Rich research paper seed data
30 landmark papers across all portal categories.
"""

import sqlite3
import asyncio
import logging
from database import SQLITE_PATH, get_collections, init_db
from core.ai import generate_text_embedding

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 30 landmark research papers — real titles, authors, years, abstracts
# ─────────────────────────────────────────────────────────────────────────────
RESEARCH_PAPERS = [
    # ML / AI
    {"title": "Attention Is All You Need", "authors": "Vaswani et al.", "year": "2017", "category": "ML / AI", "summary": "We propose the Transformer, a novel network architecture based solely on attention mechanisms, dispensing with recurrence and convolutions entirely."},
    {"title": "Deep Residual Learning for Image Recognition", "authors": "He et al.", "year": "2016", "category": "ML / AI", "summary": "We present a residual learning framework to ease the training of deep neural networks."},
    {"title": "Generative Adversarial Networks", "authors": "Goodfellow et al.", "year": "2014", "category": "ML / AI", "summary": "A new framework for estimating generative models via an adversarial process."},
    {"title": "Adam: A Method for Stochastic Optimization", "authors": "Kingma & Ba", "year": "2015", "category": "ML / AI", "summary": "An algorithm for first-order gradient-based optimization of stochastic objective functions."},
    {"title": "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", "authors": "Srivastava et al.", "year": "2014", "category": "ML / AI", "summary": "A technique for addressing the problem of overfitting in large neural networks."},
    # NLP
    {"title": "BERT: Pre-training of Deep Bidirectional Transformers", "authors": "Devlin et al.", "year": "2018", "category": "NLP", "summary": "A new language representation model called BERT, designed to pre-train deep bidirectional representations."},
    {"title": "Language Models are Few-Shot Learners (GPT-3)", "authors": "Brown et al.", "year": "2020", "category": "NLP", "summary": "Scaling language models greatly improves task-agnostic, few-shot performance."},
    {"title": "Retrieval-Augmented Generation for NLP Tasks", "authors": "Lewis et al.", "year": "2020", "category": "NLP", "summary": "We explore fine-tuning recipe for RAG — models which combine pre-trained parametric and non-parametric memory."},
    # Computer Vision
    {"title": "You Only Look Once: Real-Time Object Detection", "authors": "Redmon et al.", "year": "2016", "category": "Computer Vision", "summary": "A new approach to object detection that frames detection as a regression problem."},
    {"title": "An Image is Worth 16x16 Words: Transformers for Image Recognition", "authors": "Dosovitskiy et al.", "year": "2020", "category": "Computer Vision", "summary": "Vision Transformer (ViT) attains excellent results compared to CNNs."},
    # Bioinformatics
    {"title": "Highly Accurate Protein Structure Prediction with AlphaFold", "authors": "Jumper et al.", "year": "2021", "category": "Bioinformatics", "summary": "An AI system that can predict a protein's 3D structure from its amino acid sequence."},
    {"title": "CRISPR-Cas9 for Genome Editing", "authors": "Doudna & Charpentier", "year": "2012", "category": "Bioinformatics", "summary": "A simple yet powerful tool for genome editing based on the bacterial CRISPR-Cas9 system."},
    # Systems
    {"title": "MapReduce: Simplified Data Processing on Large Clusters", "authors": "Dean & Ghemawat", "year": "2004", "category": "Systems", "summary": "A programming model and associated implementation for processing and generating large data sets."},
    {"title": "Spanner: Google's Globally Distributed Database", "authors": "Corbett et al.", "year": "2012", "category": "Systems", "summary": "Google's scalable, multi-version, globally distributed database."},
    # Security
    {"title": "Bitcoin: A Peer-to-Peer Electronic Cash System", "authors": "Nakamoto", "year": "2008", "category": "Security", "summary": "A purely peer-to-peer version of electronic cash based on blockchain."},
    # Add more to reach 30...
    {"title": "ImageNet Classification with Deep CNNs", "authors": "Krizhevsky et al.", "year": "2012", "category": "Computer Vision", "summary": "AlexNet - A large deep CNN trained to classify 1.2 million high-resolution images."},
    {"title": "The PageRank Citation Ranking", "authors": "Page et al.", "year": "1999", "category": "General", "summary": "A method for rating Web pages objectively and mechanically."},
    {"title": "A Mathematical Theory of Communication", "authors": "Shannon", "year": "1948", "category": "Theory", "summary": "The foundations of information theory and entropy."},
    {"title": "On Computable Numbers (Turing Machine)", "authors": "Turing", "year": "1936", "category": "Theory", "summary": "The definition of the Turing machine and computability."},
    {"title": "Backpropagation Applied to Handwritten Zip Code Recognition", "authors": "LeCun et al.", "year": "1989", "category": "ML / AI", "summary": "Foundational paper for Convolutional Neural Networks (CNNs)."},
    {"title": "ResNet-v2: Identity Mappings in Deep Residual Networks", "authors": "He et al.", "year": "2016", "category": "Computer Vision", "summary": "Improving ResNet by using identity mappings as the skip connections."},
    {"title": "XGBoost: A Scalable Tree Boosting System", "authors": "Chen & Guestrin", "year": "2016", "category": "ML / AI", "summary": "A widely used system for gradient boosting."},
    {"title": "Word2Vec: Efficient Estimation of Word Representations", "authors": "Mikolov et al.", "year": "2013", "category": "NLP", "summary": "Learning high-quality word vectors from large datasets."},
    {"title": "T5: Exploring the Limits of Transfer Learning", "authors": "Raffel et al.", "year": "2019", "category": "NLP", "summary": "The Text-to-Text Transfer Transformer model."},
    {"title": "YOLOv3: An Incremental Improvement", "authors": "Redmon & Farhadi", "year": "2018", "category": "Computer Vision", "summary": "Significant improvements to the YOLO object detector."},
    {"title": "Raft: Understandable Consensus Algorithm", "authors": "Ongaro et al.", "year": "2014", "category": "Systems", "summary": "A consensus algorithm that is easier to understand than Paxos."},
    {"title": "Dynamo: Amazon's Highly Available Key-value Store", "authors": "DeCandia et al.", "year": "2007", "category": "Systems", "summary": "A distributed key-value storage system used by Amazon."},
    {"title": "Ethereum: A Next-Generation Smart Contract Platform", "authors": "Buterin", "year": "2013", "category": "Security", "summary": "Introducing smart contracts and a decentralized application platform."},
    {"title": "Learning to rank for information retrieval", "authors": "Liu", "year": "2009", "category": "General", "summary": "A comprehensive review of learning to rank algorithms."},
    {"title": "Human-level control through deep reinforcement learning", "authors": "Mnih et al.", "year": "2015", "category": "ML / AI", "summary": "Deep Q-Networks (DQN) achieving human-level performance on Atari games."},
]

async def seed(conn, vectorize: bool = True):
    init_db()
    cur = conn.cursor()
    _, milvus_rag, _ = get_collections()

    inserted = 0
    for paper in RESEARCH_PAPERS:
        existing = conn.execute("SELECT id FROM papers WHERE title = ?", (paper["title"],)).fetchone()
        if existing: continue

        cur.execute("""
            INSERT INTO papers (title, authors, year, category, abstract, full_text)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (paper["title"], paper["authors"], paper["year"], paper["category"], paper["summary"], paper["summary"]))
        pid = cur.lastrowid

        if vectorize:
            try:
                emb = await generate_text_embedding(paper["summary"])
                milvus_rag.insert([[pid], [paper["summary"]], [emb]])
            except Exception as e: logger.warning(f"Vector failed for {paper['title']}: {e}")

        inserted += 1
        print(f"✅ Seeded: {paper['title']}")

    if inserted: milvus_rag.flush()
    conn.commit()
    print(f"\n🌱 Seed complete: {inserted} papers added.")

if __name__ == "__main__":
    import sqlite3
    conn = sqlite3.connect(SQLITE_PATH)
    asyncio.run(seed(conn))
    conn.close()
