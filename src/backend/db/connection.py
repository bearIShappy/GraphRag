"""
Kuzu Database Connection Manager
=================================
Manages connection to Kuzu graph database for storing and retrieving document chunks.
Kuzu is an embedded graph database optimized for RAG applications with vector support.
"""

import kuzu
from pathlib import Path
import os

# Database path configuration - Kuzu uses a file path, not a directory
DB_PATH = Path(__file__).parent.parent.parent.parent / "data" / "kuzu.db"


class KuzuConnection:
    """Singleton connection manager for Kuzu database."""
    
    _instance = None
    _db = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(KuzuConnection, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._db is None:
            # Create database directory if it doesn't exist
            os.makedirs(DB_PATH.parent, exist_ok=True)
            
            # Initialize Kuzu database (uses a file path)
            self._db = kuzu.Database(str(DB_PATH))
            print(f"[KuzuDB] Database initialized at: {DB_PATH}")
    
    def get_connection(self):
        """Get database connection object."""
        return kuzu.Connection(self._db)
    
    def get_db(self):
        """Get database instance."""
        return self._db
    
    def close(self):
        """Close the database connection."""
        if self._db is not None:
            self._db = None
            print("[KuzuDB] Database connection closed")


# Global instance
_kuzu_conn = KuzuConnection()


def get_kuzu_db():
    """Get the Kuzu database instance."""
    return _kuzu_conn.get_db()


def get_kuzu_connection():
    """Get a connection to the Kuzu database."""
    return _kuzu_conn.get_connection()
