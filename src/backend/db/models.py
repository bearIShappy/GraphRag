"""
Kuzu Data Models
================
Defines the schema for document chunks stored in Kuzu.
Kuzu is a property graph database that stores nodes with properties.
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field, asdict
import json


@dataclass
class DocumentChunk:
    """
    Represents a chunk of text extracted from a document.
    
    Attributes:
        id: Unique identifier for the chunk
        document_id: Reference to the source document
        content: The actual text content
        embedding: Dense vector embedding for semantic search
        metadata_: Additional metadata (filename, page number, etc.)
    """
    id: Optional[int] = None
    document_id: str = ""
    content: str = ""
    embedding: List[float] = field(default_factory=list)
    metadata_: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for database insertion."""
        return {
            "document_id": self.document_id,
            "content": self.content,
            "embedding": self.embedding,
            "metadata_": json.dumps(self.metadata_) if self.metadata_ else "{}",
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentChunk":
        """Create instance from database row dictionary."""
        chunk = cls(
            id=data.get("id"),
            document_id=data.get("document_id", ""),
            content=data.get("content", ""),
            embedding=data.get("embedding", []),
        )
        # Parse metadata if it's a JSON string
        metadata_raw = data.get("metadata_", {})
        if isinstance(metadata_raw, str):
            chunk.metadata_ = json.loads(metadata_raw) if metadata_raw else {}
        else:
            chunk.metadata_ = metadata_raw
        return chunk


class DocumentChunkTable:
    """Helper class for DocumentChunk table operations in Kuzu."""
    
    TABLE_NAME = "DocumentChunk"
    
    @staticmethod
    def create_table_cypher() -> list[str]:
        """
        Cypher queries to create the document chunk node label.
        Returns a list of queries to execute in order.
        """
        # Kuzu uses nodes instead of tables
        # We'll create a simple node structure to store chunks
        queries = [
            f"""
            CREATE NODE TABLE IF NOT EXISTS {DocumentChunkTable.TABLE_NAME} (
                id INT64 PRIMARY KEY DEFAULT nextval('chunk_seq'),
                document_id STRING,
                content STRING,
                embedding DOUBLE[768],
                metadata_ STRING,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """.strip(),
        ]
        return queries
    
    @staticmethod
    def create_sequence_query() -> str:
        """Query to create sequence for auto-incrementing IDs."""
        # Kuzu doesn't have explicit sequence creation, but nextval works
        return ""
    
    @staticmethod
    def drop_table_query() -> str:
        """Query to drop the node table."""
        return f"DROP TABLE IF EXISTS {DocumentChunkTable.TABLE_NAME}"

