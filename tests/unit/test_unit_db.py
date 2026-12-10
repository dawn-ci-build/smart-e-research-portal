
import sqlite3
import pytest
from core.database import get_db_connection

def test_db_connection():
    """Verify that get_db_connection returns a valid connection with Row row_factory."""
    conn = get_db_connection()
    assert isinstance(conn, sqlite3.Connection)
    assert conn.row_factory == sqlite3.Row
    
    # Test a simple query
    row = conn.execute("SELECT 1 as val").fetchone()
    assert row["val"] == 1
    conn.close()
