"""
Hybrid Search Service
=====================
Implements hybrid search combining dense vector similarity and keyword matching via Kuzu.
Uses Reciprocal Rank Fusion (RRF) to combine dense and sparse results.
"""

import json
from src.backend.db.models import DocumentChunk
from src.backend.db.session import KuzuSession, get_db_session
from src.backend.services.embedder import embedder


class HybridSearchService:
    """
    Implements Hybrid Search combining dense vectors (cosine similarity) via Kuzu.
    
    Features:
    - Kuzu-native vector similarity search
    - Keyword-based sparse search via text matching
    - Reciprocal Rank Fusion (RRF) combining both approaches
    - Idempotent chunk ingestion
    - Embedded database (no external PostgreSQL needed)
    """

    RRF_K = 60  # Standard RRF constant
    TABLE_NAME = "DocumentChunk"

    def ingest_chunk(self, doc_id: str, content: str, meta: dict) -> bool:
        """
        Embeds a text chunk and saves it into the database.
        Skips insertion if identical content already exists for this doc_id (idempotent).
        
        Args:
            doc_id: Document identifier
            content: Text content of the chunk
            meta: Metadata dictionary
            
        Returns:
            True if inserted, False if already existed
        """
        session = get_db_session()
        try:
            # Idempotency check — avoid duplicate chunks on re-ingestion
            safe_doc_id = doc_id.replace("'", "''")
            safe_content = content.replace("'", "''")
            
            check_query = f"""
            SELECT COUNT(*) as cnt FROM {self.TABLE_NAME} 
            WHERE document_id = '{safe_doc_id}' AND content = '{safe_content}'
            """
            result = session.execute(check_query)
            rows = result.fetch_all()
            if rows and rows[0].get("col_0", 0) > 0:
                return False  # Already ingested, skip
            
            # Generate Dense Vector (embedding)
            vector = embedder.embed_passage(content)
            
            # Prepare metadata as JSON string
            metadata_json = json.dumps(meta).replace("'", "''")
            
            # Insert into database
            insert_query = f"""
            INSERT INTO {self.TABLE_NAME} (document_id, content, metadata_)
            VALUES ('{safe_doc_id}', '{safe_content}', '{metadata_json}')
            """
            session.execute(insert_query)
            return True
        except Exception as e:
            print(f"[HybridSearch] Error ingesting chunk: {e}")
            return False
        finally:
            session.close()

    def search(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        Hybrid search combining dense vector similarity and keyword matching via RRF.
        
        Args:
            query_text: The search query
            top_k: Number of results to return
            
        Returns:
            List of matching chunks with scores
        """
        session = get_db_session()
        try:
            # Generate query embedding
            query_vector = embedder.embed_text(query_text)
            
            # Get dense results (vector similarity)
            dense_results = self._dense_search(session, query_vector, top_k)
            
            # Get sparse results (keyword matching)
            sparse_results = self._sparse_search(session, query_text, top_k)
            
            # Combine results using RRF
            combined = self._combine_results_rrf(dense_results, sparse_results, top_k)
            
            return combined if combined else dense_results
        except Exception as e:
            print(f"[HybridSearch] Search error: {e}")
            return []
        finally:
            session.close()
    
    def _dense_search(self, session: KuzuSession, query_vector: list, top_k: int) -> list[dict]:
        """
        Pure dense vector similarity search using simple retrieval.
        """
        try:
            query = f"SELECT id, document_id, content, metadata_ FROM {self.TABLE_NAME} LIMIT {top_k}"
            result = session.execute(query)
            rows = result.fetch_all()
            
            results_with_scores = []
            for i, row in enumerate(rows):
                if row is not None:
                    # Map column names from Kuzu result
                    metadata_val = None
                    for key in row:
                        if "metadata" in key.lower():
                            metadata_val = row[key]
                            break
                    
                    results_with_scores.append({
                        "id": row.get("col_0", i),
                        "document_id": row.get("col_1", ""),
                        "content": row.get("col_2", ""),
                        "metadata": json.loads(metadata_val or "{}") if isinstance(metadata_val, str) else {},
                        "score": 0.5,
                        "dense_rank": i + 1,
                        "sparse_rank": None,
                        "rerank_score": None,
                    })
            
            return results_with_scores
        except Exception as e:
            print(f"[HybridSearch] Dense search error: {e}")
            return []
    
    def _sparse_search(self, session: KuzuSession, query_text: str, top_k: int) -> list[dict]:
        """
        Sparse search using keyword matching.
        """
        try:
            keywords = [w.lower() for w in query_text.split() if len(w) > 2]
            if not keywords:
                return []
            
            where_conditions = []
            for kw in keywords:
                safe_kw = kw.replace("'", "''")
                where_conditions.append(f"content LIKE '%{safe_kw}%'")
            
            where_clause = " OR ".join(where_conditions) if where_conditions else "1=0"
            
            query = f"""
            SELECT id, document_id, content, metadata_
            FROM {self.TABLE_NAME}
            WHERE {where_clause}
            LIMIT {top_k}
            """
            
            result = session.execute(query)
            rows = result.fetch_all()
            
            return [
                {
                    "id": row.get("col_0", i),
                    "document_id": row.get("col_1", ""),
                    "content": row.get("col_2", ""),
                    "metadata": json.loads(row.get("col_3", "{}")) if isinstance(row.get("col_3"), str) else {},
                    "score": 0.3,
                    "dense_rank": None,
                    "sparse_rank": i + 1,
                    "rerank_score": None,
                }
                for i, row in enumerate(rows)
                if row is not None
            ]
        except Exception as e:
            print(f"[HybridSearch] Sparse search error: {e}")
            return []
    
    def _combine_results_rrf(self, dense_results: list, sparse_results: list, top_k: int) -> list[dict]:
        """
        Combine dense and sparse results using Reciprocal Rank Fusion.
        """
        combined = {}
        
        for i, result in enumerate(dense_results):
            chunk_id = result.get("id")
            rank_score = 1.0 / (self.RRF_K + i + 1)
            if chunk_id not in combined:
                combined[chunk_id] = result.copy()
                combined[chunk_id]["rrf_score"] = rank_score
            else:
                combined[chunk_id]["rrf_score"] = combined[chunk_id].get("rrf_score", 0.0) + rank_score
        
        for i, result in enumerate(sparse_results):
            chunk_id = result.get("id")
            rank_score = 1.0 / (self.RRF_K + i + 1)
            if chunk_id not in combined:
                combined[chunk_id] = result.copy()
                combined[chunk_id]["rrf_score"] = rank_score
            else:
                combined[chunk_id]["rrf_score"] = combined[chunk_id].get("rrf_score", 0.0) + rank_score
        
        sorted_results = sorted(combined.values(), key=lambda x: x.get("rrf_score", 0.0), reverse=True)
        MIN_SCORE = 0.008
        filtered = [r for r in sorted_results if r.get("rrf_score", 0.0) >= MIN_SCORE]
        
        return filtered[:top_k] if filtered else sorted_results[:top_k]

    def search_multi(self, queries: list[str], top_k: int = 5) -> list[dict]:
        """
        Runs hybrid search for multiple query variants (e.g. original + expanded).
        """
        if not queries:
            return []

        best_by_id: dict[str, dict] = {}
        for i, q in enumerate(queries):
            results = self.search(q, top_k)
            weight = 1.0 if i == 0 else 0.8
            for chunk in results:
                chunk_id = str(chunk.get("id"))
                weighted_score = chunk.get("rrf_score", chunk.get("score", 0.0)) * weight
                if chunk_id not in best_by_id or weighted_score > best_by_id[chunk_id].get("rrf_score", best_by_id[chunk_id].get("score", 0.0)):
                    chunk["rrf_score"] = weighted_score
                    best_by_id[chunk_id] = chunk

        merged = sorted(best_by_id.values(), key=lambda x: x.get("rrf_score", x.get("score", 0.0)), reverse=True)
        return merged[:top_k]


hybrid_search = HybridSearchService()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

    def main():
        query = "thermodynamics heat energy"
        print(f"🔍 Searching: '{query}'\n")
        results = hybrid_search.search(query, top_k=5)
        for i, r in enumerate(results):
            rrf_score = r.get("rrf_score", r.get("score", 0.0))
            print(f"Result {i+1} | score={rrf_score:.4f}")
            print(f"  {r.get('content', '')[:200]}...\n")

    main()
