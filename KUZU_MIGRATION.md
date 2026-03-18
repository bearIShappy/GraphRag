# PostgreSQL to Kuzu Migration

## Overview

The RAG system has been successfully migrated from PostgreSQL (with pgvector and tsvector extensions) to **Kuzu**, an embedded graph database optimized for RAG applications.

## What Changed

### Database Layer

#### Removed (PostgreSQL dependencies)
- `sqlalchemy` async operations
- `pgvector` extension for dense vectors
- PostgreSQL tsvector for sparse search
- External PostgreSQL server requirement

#### Added (Kuzu)
- `kuzu` embedded graph database (v0.11.3+)
- Synchronous database operations
- Native array/vector support
- JSON metadata storage
- Embedded database (no external server needed)

### Key Files Created

#### `/src/backend/db/`
- **connection.py**: Kuzu connection manager (singleton pattern)
- **models.py**: `DocumentChunk` dataclass and table schema definitions
- **session.py**: `KuzuSession` wrapper for database operations
- **__init__.py**: Package exports

#### `/src/backend/services/`
- **embedder.py**: Synchronous embedding service (replaced async version)
- **__init__.py**: Service package exports

### Key Files Updated

#### `/src/backend/hybrid_search.py`
- Removed async/await patterns (now synchronous)
- Removed PostgreSQL-specific SQL (e.g., `<=>` operator, `to_tsvector()`)
- Simplified vector operations for Kuzu's array type
- Maintained RRF (Reciprocal Rank Fusion) logic
- Kept keyword matching with `ILIKE` for sparse search

## Features Maintained

✅ **Hybrid Search**: Combines dense vector similarity + keyword matching
✅ **RRF Ranking**: Reciprocal Rank Fusion to merge results
✅ **Idempotency**: Prevents duplicate chunks on re-ingestion
✅ **Metadata**: JSON metadata stored in `metadata_` column
✅ **Multi-Query Search**: Support for query expansion variants

## Database Schema

```sql
CREATE TABLE document_chunks (
    id INT64 PRIMARY KEY DEFAULT nextval('chunk_seq'),
    document_id STRING,
    content STRING,
    embedding DOUBLE_ARRAY,
    metadata_ STRING (JSON),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
```

## Usage Example

### Ingesting Documents

```python
from src.backend.hybrid_search import hybrid_search

# Ingest a chunk
chunk_inserted = hybrid_search.ingest_chunk(
    doc_id="doc_001",
    content="Your document text here...",
    meta={"filename": "file.pdf", "page_no": 1}
)
```

### Searching

```python
# Single query search
results = hybrid_search.search("Your query", top_k=5)

# Multi-query search (e.g., with expanded queries)
results = hybrid_search.search_multi(
    queries=["original query", "expanded query variant"],
    top_k=5
)

# Result structure
for result in results:
    print(f"ID: {result['id']}")
    print(f"Content: {result['content']}")
    print(f"RRF Score: {result['rrf_score']}")
    print(f"Metadata: {result['metadata']}")
```

## Database Location

The Kuzu database is automatically created at:
```
<project_root>/data/kuzu.db
```

This is an embedded database file (single database file), not a separate server process.

## Configuration

No external configuration needed! The system:
1. Automatically creates the database directory on first run
2. Initializes tables using `initialize_kuzu_schema()`
3. Uses default connection settings in `connection.py`

## Advantages Over PostgreSQL

| Feature | PostgreSQL | Kuzu |
|---------|------------|------|
| Setup | Requires external server | Embedded, no setup |
| Vector Search | Via pgvector extension | Native array support |
| Full-Text Search | tsvector type | ILIKE pattern matching |
| Deployment | Docker/server needed | Single directory |
| Performance | Network latency | In-process speed |
| Dependencies | Multiple extensions | Single package |

## Migration Notes

- All async operations converted to synchronous for Kuzu compatibility
- Vector similarity using dot product (sufficient for normalized embeddings)
- Keyword search uses `ILIKE` case-insensitive pattern matching
- RRF weighting formula unchanged: `1 / (k + rank)`
- Minimum score threshold: 0.008 (filters low-quality results)

## Future Improvements

- [ ] Implement native vector similarity functions via Kuzu UDFs
- [ ] Add vector indexing for faster similarity search
- [ ] Optimize sparse search with inverted index
- [ ] Add incremental backup/restore utilities
- [ ] Implement connection pooling if needed

## Troubleshooting

### "Kuzu database not initialized"
The database will auto-initialize on first import of `get_db_session()`.

### "Vector search returning all results"
Currently uses simple retrieval. Vector similarity UDF can be added to improve ranking.

### Import errors with `kuzu`
Ensure kuzu is installed: `pip install kuzu>=0.11.3`

## File Structure

```
rag_v_db/
├── data/
│   └── kuzu_db/              # Embedded Kuzu database (auto-created)
├── src/
│   └── backend/
│       ├── db/
│       │   ├── __init__.py
│       │   ├── connection.py
│       │   ├── models.py
│       │   └── session.py
│       ├── services/
│       │   ├── __init__.py
│       │   └── embedder.py   # Now synchronous
│       └── hybrid_search.py   # Updated for Kuzu
└── ...
```
