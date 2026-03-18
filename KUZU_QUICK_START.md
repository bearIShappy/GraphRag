# Kuzu RAG System - Quick Reference

## Installation

Kuzu is already installed. If you need to reinstall:

```bash
pip install kuzu>=0.11.3
```

## Basic Usage

### 1. Initialize the Database

The database auto-initializes when you first import:

```python
from src.backend.db.session import get_db_session, initialize_kuzu_schema

# Manual initialization (optional - happens automatically on import)
initialize_kuzu_schema()
```

### 2. Ingest Documents

```python
from src.backend.hybrid_search import hybrid_search

# Single chunk
inserted = hybrid_search.ingest_chunk(
    doc_id="paper_001",
    content="Thermodynamics is the study of heat and energy...",
    meta={
        "filename": "physics_paper.pdf",
        "page_no": 42,
        "chunk_type": "content",
        "headings": ["Physics", "Thermodynamics"]
    }
)
print(f"Inserted: {inserted}")  # True if new, False if duplicate
```

### 3. Search

```python
# Single query search
results = hybrid_search.search("What is entropy?", top_k=5)

for result in results:
    print(f"Score: {result['rrf_score']:.4f}")
    print(f"Content: {result['content'][:100]}...")
    print(f"Metadata: {result['metadata']}")
    print("---")

# Multi-query search (useful with query expansion)
results = hybrid_search.search_multi(
    queries=[
        "What is entropy?",
        "Define entropy in physics",
        "Entropy definition thermodynamics"
    ],
    top_k=5
)
```

## API Reference

### HybridSearchService

#### Methods

##### `ingest_chunk(doc_id: str, content: str, meta: dict) -> bool`
- **Purpose**: Embed and store a document chunk
- **Returns**: `True` if inserted, `False` if already exists
- **Idempotent**: Safe to call multiple times

##### `search(query_text: str, top_k: int = 5) -> list[dict]`
- **Purpose**: Search with hybrid (dense + sparse) ranking
- **Returns**: List of chunk dictionaries sorted by relevance
- **Structure of each result**:
  ```python
  {
      "id": 1,
      "document_id": "doc_001",
      "content": "...",
      "metadata": {...},  # Parsed from JSON
      "rrf_score": 0.0234,  # RRF combined score
      "dense_rank": 1,
      "sparse_rank": None,
      "rerank_score": None  # For future reranker
  }
  ```

##### `search_multi(queries: list[str], top_k: int = 5) -> list[dict]`
- **Purpose**: Search with multiple query variants
- **Useful for**: Query expansion, multiple phrasings
- **Weight**: First query gets 1.0x weight, others get 0.8x

### KuzuSession

#### Methods

##### `execute(query: str, params: dict = None) -> KuzuQueryResult`
- **Purpose**: Run SQL query
- **Returns**: Query result wrapper

##### `fetch_all() -> list[dict]`
- **Purpose**: Get all results as dictionaries

##### `fetch_one() -> dict`
- **Purpose**: Get single result

## SQL Queries

### Get all chunks for a document

```python
session = get_db_session()
result = session.execute("""
    SELECT id, content, metadata_ FROM document_chunks 
    WHERE document_id = 'doc_001'
""")
chunks = result.fetch_all()
```

### Count chunks

```python
result = session.execute("""
    SELECT COUNT(*) as count FROM document_chunks
""")
row = result.fetch_one()
print(f"Total chunks: {row['count']}")
```

### Search by keyword

```python
result = session.execute("""
    SELECT id, content FROM document_chunks 
    WHERE content ILIKE '%entropy%'
    LIMIT 10
""")
results = result.fetch_all()
```

## Database Schema

```sql
CREATE TABLE document_chunks (
    id INT64 PRIMARY KEY DEFAULT nextval('chunk_seq'),
    document_id STRING,      -- Source document ID
    content STRING,          -- Chunk text
    embedding DOUBLE_ARRAY,  -- Dense vector (768 dims)
    metadata_ STRING,        -- JSON metadata
    created_at TIMESTAMP     -- Creation timestamp
)
```

## Configuration

All settings are in `src/backend/db/connection.py`:

```python
DB_DIR = Path(__file__).parent.parent.parent.parent / "data" / "kuzu_db"
```

### Changing database location

Edit `connection.py`:
```python
DB_DIR = Path("/custom/path/to/kuzu_db")  # Your path
```

## Performance Tips

1. **Batch Ingestion**: Ingest chunks in groups for better throughput
2. **Query Optimization**: Use `top_k` to limit results
3. **Metadata Filtering**: Can be added via WHERE clauses
4. **Indexing**: Currently on `document_id` for document lookups

## Troubleshooting

### "ModuleNotFoundError: No module named 'kuzu'"
```bash
pip install kuzu
```

### "Database directory not found"
Database auto-creates in `data/kuzu_db/`. If issues:
```python
from src.backend.db.connection import get_kuzu_db
db = get_kuzu_db()  # Auto-creates directory
```

### No results returned
1. Check that chunks were ingested: `SELECT COUNT(*) FROM document_chunks`
2. Try keyword search first (vector ranking is placeholder for now)
3. Verify metadata conditions if filtering by chunk_type

### Embedding dimension mismatch
The embedding model returns 768-dimensional vectors. Ensure consistency across:
- `embedder.embed_text()`
- `embedder.embed_passage()`
- Database schema (`DOUBLE_ARRAY`)

## Examples

### Example 1: Ingest a PDF document

```python
from src.backend.hybrid_search import hybrid_search
from src.backend.doc_parser import DocParserService

parser = DocParserService()
chunks = parser.parse_pdf("document.pdf")

for chunk in chunks:
    hybrid_search.ingest_chunk(
        doc_id="document.pdf",
        content=chunk.text,
        meta=chunk.metadata
    )
print(f"Ingested {len(chunks)} chunks")
```

### Example 2: RAG pipeline

```python
from src.backend.hybrid_search import hybrid_search
from src.backend.services.embedder import embedder

# Search
query = "What is entropy?"
results = hybrid_search.search(query, top_k=3)

# Build context
context = "\n\n".join([r["content"] for r in results])

# Send to LLM
response = llm.generate(
    query=query,
    context=context
)
```

### Example 3: Deduplication check

```python
from src.backend.db.session import get_db_session

session = get_db_session()
result = session.execute("""
    SELECT document_id, COUNT(*) as count
    FROM document_chunks
    GROUP BY document_id
""")

for row in result.fetch_all():
    print(f"{row['document_id']}: {row['count']} chunks")
```

## Links & References

- Kuzu Documentation: https://docs.kuzudb.com
- Source Code: `/src/backend/hybrid_search.py`
- Database Models: `/src/backend/db/models.py`
- Connection: `/src/backend/db/connection.py`
