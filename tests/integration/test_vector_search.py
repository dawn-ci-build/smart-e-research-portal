"""
Integration tests for vector search, run against a real Milvus.

In CI, PORTAL_MILVUS_URI points at a Milvus server (docker-compose.milvus.yml).
Locally, it falls back to a Milvus Lite file, so these also run on a laptop.

The last test downloads the real embedding model, all-MiniLM-L6-v2.
CI caches it, keyed on this file, because this file names the model.
"""
import os
import uuid

os.environ.setdefault("PORTAL_MILVUS_URI", "./milvus_integration_test.db")
if not os.environ["PORTAL_MILVUS_URI"].startswith("http"):
    # Milvus Lite (local file) and PyTorch each bundle OpenMP; on macOS
    # loading both in one process aborts. Never happens against a server (CI).
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest
from pymilvus import Collection, DataType, FieldSchema, utility

from core import database  # noqa: E402  (must import after setting the URI)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DIM = database.EMBEDDING_DIM


def _chunk_fields(dim):
    return [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="paper_id", dtype=DataType.INT64),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=1500),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _search(col, vector, limit=3, expr=None):
    hits = col.search(
        data=[vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"nprobe": 16}},
        limit=limit,
        expr=expr,
        output_fields=["paper_id", "text"],
    )[0]
    return [h.entity.get("paper_id") for h in hits]


@pytest.fixture(scope="module", autouse=True)
def milvus():
    database._connect_milvus()
    yield


@pytest.fixture
def collection():
    """A fresh, empty chunk collection with the app's schema and index."""
    name = f"test_chunks_{uuid.uuid4().hex[:8]}"
    col = database._ensure_collection(name, _chunk_fields(DIM), "test", DIM)
    col.load()
    yield col
    utility.drop_collection(name)


def test_wrong_dimension_collection_is_recreated():
    name = f"test_stale_{uuid.uuid4().hex[:8]}"
    database._ensure_collection(name, _chunk_fields(128), "stale", 128)
    assert database._get_dim(name) == 128

    database._ensure_collection(name, _chunk_fields(DIM), "fresh", DIM)
    assert database._get_dim(name) == DIM
    utility.drop_collection(name)


def test_nearest_vector_comes_back_first(collection):
    rng = np.random.default_rng(42)
    vectors = [_unit(rng.normal(size=DIM)) for _ in range(20)]
    collection.insert([
        {"paper_id": i, "text": f"chunk {i}", "embedding": v}
        for i, v in enumerate(vectors)
    ])
    collection.flush()

    query = _unit(np.asarray(vectors[7]) + rng.normal(scale=0.01, size=DIM))
    assert _search(collection, query)[0] == 7


def test_search_filters_by_paper(collection):
    rng = np.random.default_rng(7)
    rows = [
        {"paper_id": i % 2, "text": f"chunk {i}", "embedding": _unit(rng.normal(size=DIM))}
        for i in range(10)
    ]
    collection.insert(rows)
    collection.flush()

    ids = _search(collection, rows[0]["embedding"], limit=5, expr="paper_id == 1")
    assert ids and all(pid == 1 for pid in ids)


def test_delete_paper_vectors_removes_only_that_paper():
    database._ensure_collection("pdf_chunks", _chunk_fields(DIM), "PDF text chunks", DIM)
    col = Collection("pdf_chunks")
    col.load()
    rng = np.random.default_rng(1)
    col.insert([
        {"paper_id": pid, "text": "x", "embedding": _unit(rng.normal(size=DIM))}
        for pid in (901, 901, 902)
    ])
    col.flush()

    database.delete_paper_vectors(901)

    left = col.query(expr="paper_id in [901, 902]", output_fields=["paper_id"])
    assert sorted(r["paper_id"] for r in left) == [902]
    col.delete("paper_id == 902")
    col.flush()


def test_real_model_ranks_the_right_paper_first(collection):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    assert model.get_sentence_embedding_dimension() == DIM

    titles = [
        "Attention is all you need: transformers for machine translation",
        "Crop yield prediction from satellite images and soil data",
        "Spaced repetition and long-term memory in student learning",
    ]
    embeddings = model.encode(titles, normalize_embeddings=True)
    collection.insert([
        {"paper_id": i, "text": t, "embedding": e.tolist()}
        for i, (t, e) in enumerate(zip(titles, embeddings))
    ])
    collection.flush()

    query = model.encode("neural networks for translating languages", normalize_embeddings=True)
    assert _search(collection, query.tolist())[0] == 0
