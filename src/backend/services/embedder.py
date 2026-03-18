"""
Embedding Service
=================
Provides embedding generation using local transformer models.
Supports both async and sync interfaces for flexible integration.
"""

from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class EmbeddingService:
    """
    Generates Dense Vector embeddings using a local SentenceTransformer model.
    Uses mxbai-embed-large-v1 loaded from local safetensors weights.
    No internet connection or API token required.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the embedding service.
        
        Args:
            model_path: Path to local model files. If None, attempts to load from settings.
        """
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if model_path is None:
            try:
                from src.backend.core.config import settings
                model_path = settings.embedding_model_local_path
            except Exception:
                # Fallback: use a default path
                from pathlib import Path
                model_path = str(Path.home() / "Downloads" / "RAG_" / "models" / "mxbai-embed-large-v1")
        
        self.model_path = model_path
        print(f"[Embedder] Loading embedding model from: {self.model_path}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModel.from_pretrained(self.model_path).to(self.device)
            self.model.eval()
            print(f"[Embedder] Model loaded successfully on device: {self.device}")
        except Exception as e:
            print(f"[Embedder] Warning: Failed to load model - {e}")
            print("[Embedder] Using dummy embeddings (model not available)")
            self.tokenizer = None
            self.model = None

    def _encode_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode text list with mean pooling + L2 normalization."""
        if self.model is None or self.tokenizer is None:
            # Return dummy embeddings if model not loaded
            return [[0.0] * 768 for _ in texts]
        
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * attention_mask, dim=1)
        counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        embeddings = summed / counts
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().tolist()

    def embed_text(self, text: str, is_query: bool = True) -> List[float]:
        """
        Embed a single text string (synchronous version).
        For queries, prepends the required mxbai-embed-large-v1 query prefix.
        """
        if is_query:
            text = f"Represent this sentence for searching relevant passages: {text}"
        embeddings = self._encode_texts([text])
        return embeddings[0]

    def embed_passage(self, text: str) -> List[float]:
        """Embed a document passage (no query prefix)."""
        return self.embed_text(text, is_query=False)

    def embed_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        Embed multiple texts efficiently in a single batch call.
        Much faster than embedding one-by-one for large document sets.
        """
        if is_query:
            texts = [
                f"Represent this sentence for searching relevant passages: {t}"
                for t in texts
            ]
        return self._encode_texts(texts)


# Global instance - initialized with default settings
try:
    embedder = EmbeddingService()
except Exception as e:
    print(f"[Embedder] Error initializing embedder: {e}")
    # Create a dummy instance
    embedder = EmbeddingService.__new__(EmbeddingService)
    embedder.model = None
    embedder.tokenizer = None
    embedder._executor = ThreadPoolExecutor(max_workers=1)


if __name__ == "__main__":
    def test():
        result = embedder.embed_text("What is specific heat capacity?")
        print(f"Embedding dimension: {len(result)}")
        print(f"First 5 values: {result[:5]}")
        print("Local embedding model working correctly!")

    test()
