
import pytest
from unittest.mock import patch, MagicMock
import os

# Set dummy env vars before importing app
os.environ["SECRET_KEY"] = "test_secret"
os.environ["GROQ_API_KEY"] = "test_key"

from fastapi.testclient import TestClient

@pytest.fixture(autouse=True)
def mock_core_systems():
    """Mock database and AI initializations globally for tests."""
    mock_coll = MagicMock()
    with patch("core.database.init_db"), \
         patch("core.database._connect_milvus"), \
         patch("core.database.get_collections", return_value=(mock_coll, mock_coll, mock_coll)), \
         patch("core.ai.init_ai_models"), \
         patch("core.watcher.start_watcher"):
        yield

@pytest.fixture
def client():
    """Create a FastAPI test client."""
    from app import app
    with TestClient(app) as c:
        yield c
