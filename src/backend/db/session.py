"""
Kuzu Database Session Manager
==============================
Provides session management and initialization for Kuzu database.
Includes schema creation and utilities for database operations.
"""

from src.backend.db.connection import get_kuzu_connection, get_kuzu_db
from src.backend.db.models import DocumentChunkTable
import json


class KuzuSession:
    """Wraps a Kuzu connection for database operations."""
    
    def __init__(self, connection=None):
        """
        Initialize a session with a Kuzu connection.
        
        Args:
            connection: Kuzu connection object. If None, creates a new one.
        """
        self.connection = connection or get_kuzu_connection()
    
    def execute(self, query: str, params: dict = None) -> 'KuzuQueryResult':
        """
        Execute a query and return results.
        
        Args:
            query: Kuzu Cypher/SQL query string
            params: Dictionary of parameters (for future use)
        
        Returns:
            KuzuQueryResult with query results
        """
        result = self.connection.execute(query)
        return KuzuQueryResult(result)
    
    def execute_raw(self, query: str):
        """Execute raw query and return Kuzu result directly."""
        return self.connection.execute(query)
    
    def close(self):
        """Close the session."""
        if self.connection:
            self.connection = None


class KuzuQueryResult:
    """Wraps Kuzu query results for consistent interface."""
    
    def __init__(self, kuzu_result):
        self.kuzu_result = kuzu_result
        self._rows = None
    
    def fetch_all(self) -> list:
        """Fetch all results as list of dictionaries."""
        if self._rows is None:
            self._rows = []
            while self.kuzu_result.has_next():
                row = self.kuzu_result.get_next()
                self._rows.append(self._row_to_dict(row))
        return self._rows
    
    def fetch_one(self) -> dict:
        """Fetch single result as dictionary."""
        if self.kuzu_result.has_next():
            row = self.kuzu_result.get_next()
            return self._row_to_dict(row)
        return None
    
    def _row_to_dict(self, row) -> dict:
        """Convert Kuzu row to dictionary."""
        result = {}
        # Kuzu returns tuples/lists, we need to access by column names
        if hasattr(row, '__iter__') and not isinstance(row, (str, dict)):
            # Try to convert to list and create dict with auto-generated keys
            try:
                row_list = list(row)
                for i, val in enumerate(row_list):
                    result[f"col_{i}"] = val
            except:
                result["value"] = row
        else:
            result["value"] = row
        return result
    
    def fetchall(self) -> list:
        """Alias for fetch_all for compatibility."""
        return self.fetch_all()
    
    def fetchone(self) -> dict:
        """Alias for fetch_one for compatibility."""
        return self.fetch_one()


def initialize_kuzu_schema():
    """Initialize Kuzu database schema - create tables if needed."""
    session = KuzuSession()
    try:
        # Try to create the table - Kuzu will ignore if it already exists
        # Use CREATE TABLE syntax supported by Kuzu
        create_query = """
        CREATE TABLE DocumentChunk (
            id INT64 PRIMARY KEY,
            document_id STRING,
            content STRING,
            metadata_ STRING
        )
        """
        
        try:
            session.execute_raw(create_query)
            print("[KuzuDB] DocumentChunk table created successfully")
        except RuntimeError as e:
            # Table may already exist, which is fine
            if "already exists" in str(e).lower() or "cannot create" in str(e).lower():
                print("[KuzuDB] DocumentChunk table already exists")
            else:
                print(f"[KuzuDB] Schema note: {e}")
        
        print("[KuzuDB] Schema initialization complete")
    except Exception as e:
        print(f"[KuzuDB] Schema initialization note: {e}")
    finally:
        session.close()


def get_db_session() -> KuzuSession:
    """
    Get a new database session.
    Can be used as a context manager or called directly.
    """
    return KuzuSession()


# Initialize schema on module import (but silently fail if issues)
try:
    initialize_kuzu_schema()
except Exception as e:
    # Silently ignore initialization errors - table may be created later
    pass
