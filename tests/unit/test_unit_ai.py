
import pytest
from unittest.mock import patch, MagicMock
from core.ai import rerank_chunks

def test_rerank_chunks_no_encoder():
    """Test reranking when the encoder is not initialized."""
    query = "What is AI?"
    chunks = ["Chunk 1", "Chunk 2", "Chunk 3"]
    # Should return original chunks up to top_n
    result = rerank_chunks(query, chunks, top_n=2)
    assert len(result) == 2
    # The function returns chunks[:top_n] if encoder is missing
    assert result == ["Chunk 1", "Chunk 2"]

@patch('core.ai._cross_encoder')
def test_rerank_chunks_with_mock(mock_encoder):
    """Test reranking with a mocked cross-encoder."""
    # Mock the predict method to return scores in specific order
    mock_encoder.predict.return_value = [0.1, 0.9, 0.5]
    
    query = "test query"
    chunks = ["low score", "high score", "mid score"]
    
    result = rerank_chunks(query, chunks, top_n=2)
    
    assert len(result) == 2
    assert result[0] == "high score"
    assert result[1] == "mid score"
    mock_encoder.predict.assert_called_once()

def test_rerank_empty_input():
    """Test reranking with empty chunks."""
    assert rerank_chunks("query", [], top_n=5) == []
