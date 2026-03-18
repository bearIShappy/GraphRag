"""
Services Package
================
Provides various services including embeddings, LLM, and reranking.
"""

from src.backend.services.embedder import embedder

__all__ = ["embedder"]
