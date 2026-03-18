# import yaml
# import asyncio
# import httpx
# from pathlib import Path
# from typing import List, Dict


# PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

# # ─── Ollama settings ─────────────────────────────────────────────────────────
# OLLAMA_BASE_URL = "http://localhost:11434"
# OLLAMA_MODEL = "gemma3:1b"
# # ─────────────────────────────────────────────────────────────────────────────


# class LocalLLMService:
#     """
#     Service to run a local LLM via Ollama.
#     Uses the gemma3:1b model by default.
#     No API key or internet connection required — just a running Ollama server.
#     """

#     def __init__(self):
#         self.model = OLLAMA_MODEL
#         self.base_url = OLLAMA_BASE_URL
#         self.system_prompt = self._load_prompt()
#         print(f"[LLM] Using Ollama model: {self.model} at {self.base_url}")

#     def _load_prompt(self) -> str:
#         prompt_path = PROMPTS_DIR / "rag_prompt.yml"
#         if prompt_path.exists():
#             with open(prompt_path, "r", encoding="utf-8") as f:
#                 data = yaml.safe_load(f)
#                 return data.get("system_prompt", "")
#         return (
#             "You are a helpful assistant. "
#             "Use the following context to answer the question:\n\n{{context}}"
#         )

#     def _build_messages(self, system: str, query: str, conversation_history: list = None) -> List[Dict]:
#         """Build an Ollama chat messages list from system prompt, history, and user query."""
#         messages = [{"role": "system", "content": system}]

#         if conversation_history:
#             recent = conversation_history[-4:]
#             for turn in recent:
#                 role = turn.get("role", "user")
#                 content = turn.get("content", "")
#                 if role == "assistant" and len(content) > 300:
#                     content = content[:300] + "..."
#                 messages.append({"role": role, "content": content})

#         messages.append({"role": "user", "content": query})
#         return messages

#     async def _run_inference(self, messages: List[Dict]) -> str:
#         payload = {
#             "model": self.model,
#             "messages": messages,
#             "stream": False,
#             "options": {
#                 "temperature": 0.2,
#                 "num_predict": 512,
#                 "repeat_penalty": 1.3,
#             },
#         }
#         async with httpx.AsyncClient(timeout=120.0) as client:
#             resp = await client.post(f"{self.base_url}/api/chat", json=payload)
#             resp.raise_for_status()
#             data = resp.json()

#         text = data.get("message", {}).get("content", "").strip()
#         return text if text else "Error: LLM generated an empty response."
    
#     async def generate_direct_response(self, query: str) -> str:
#         """Fast path: no RAG, no context — just answer conversational messages directly."""
#         messages = [
#             {"role": "system", "content": "You are a helpful assistant. Reply briefly and naturally."},
#             {"role": "user", "content": query},
#         ]
#         try:
#             return await self._run_inference(messages)
#         except Exception as e:
#             return f"Error during LLM generation: {str(e)}"

#     async def generate_rag_response(self, query: str, context_chunks: List[Dict], conversation_history: list = None) -> str:
#         # 1. Format context snippets with clear boundaries
#         if context_chunks:
#             formatted_chunks = []
#             for chunk in context_chunks:
#                 meta = chunk.get('metadata', {}) if isinstance(chunk.get('metadata'), dict) else {}
#                 filename = meta.get('filename', 'unknown')
#                 page = meta.get('page_no', '?')
#                 headings = meta.get('headings', [])
#                 section = headings[-1] if headings else ''
#                 content = chunk.get('content', '')

#                 header_parts = [f"Source: {filename}", f"Page {page}"]
#                 if section:
#                     header_parts.append(f"Section: {section}")
#                 header = " | ".join(header_parts)

#                 formatted_chunks.append(f"[{header}]\n{content}")
#             context_str = "\n\n".join(formatted_chunks)
#         else:
#             context_str = "No document context retrieved. Answer from general knowledge."

#         # 2. Inject context into system prompt
#         formatted_system = self.system_prompt.replace("{{context}}", context_str)

#         print("[DEBUG] Final prompt context preview:\n", formatted_system[:1000])

#         # 3. Build messages for Ollama chat API (with conversation history)
#         messages = self._build_messages(formatted_system, query, conversation_history)

#         # 4. Call Ollama
#         try:
#             result = await self._run_inference(messages)
#             return result
#         except Exception as e:
#             return f"Error during LLM generation: {str(e)}"

# # Singleton instance
# llm_service = LocalLLMService()


# if __name__ == "__main__":
#     response = asyncio.run(
#         llm_service.generate_rag_response("What is specific heat capacity?", [])
#     )
#     print(response)
import yaml
import asyncio
from pathlib import Path
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

# ─── Local LLM model path ─────────────────────────────────────────────────────
LOCAL_LLM_PATH = r"C:\Users\master\Downloads\RAG_\models\gemma3-1b"
# ─────────────────────────────────────────────────────────────────────────────


class LocalLLMService:
    """
    Service to run a local LLM using HuggingFace Transformers.
    Uses gemma3-1b loaded from local safetensors weights.
    No Ollama, no internet connection, no API token required.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.system_prompt = self._load_prompt()

        print(f"[LLM] Loading model from: {LOCAL_LLM_PATH}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            LOCAL_LLM_PATH,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            LOCAL_LLM_PATH,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        print(f"[LLM] Model loaded on: {self.device}")

    def _load_prompt(self) -> str:
        prompt_path = PROMPTS_DIR / "rag_prompt.yml"
        if prompt_path.exists():
            with open(prompt_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                return data.get("system_prompt", "")
        return (
            "You are a helpful assistant. "
            "Use the following context to answer the question:\n\n{{context}}"
        )

    def _build_prompt(self, system: str, query: str, conversation_history: list = None) -> str:
        """
        Build a plain text prompt for causal LM inference.
        Includes system context, optional conversation history, and the user query.
        """
        parts = [f"### System:\n{system}\n"]

        if conversation_history:
            for turn in conversation_history[-4:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role == "assistant" and len(content) > 300:
                    content = content[:300] + "..."
                if role == "user":
                    parts.append(f"### User:\n{content}\n")
                else:
                    parts.append(f"### Assistant:\n{content}\n")

        parts.append(f"### User:\n{query}\n### Assistant:\n")
        return "".join(parts)

    def _run_inference(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Synchronous inference — runs in a thread executor to avoid blocking."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.3,
                no_repeat_ngram_size=5,
            )

        generated = output_ids[0][input_len:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Hard trim at any stop phrase
        for stop in ["### User:", "### System:", "### Assistant:"]:
            if stop in text:
                text = text.split(stop)[0].strip()

        return text if text else "Error: LLM generated an empty response."

    async def generate_direct_response(self, query: str) -> str:
        """Fast path: no RAG context — just answer conversational messages directly."""
        prompt = (
            "### System:\nYou are a helpful assistant. Reply briefly and naturally.\n"
            f"### User:\n{query}\n### Assistant:\n"
        )
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self._executor, lambda: self._run_inference(prompt, max_new_tokens=256)
            )
        except Exception as e:
            return f"Error during LLM generation: {str(e)}"

    # ── Relevance gate constants ──────────────────────────────────────────────
    MIN_RERANK_SCORE = -6.0   # Chunks with rerank score below this are treated as irrelevant
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _has_relevant_chunks(context_chunks: List[Dict], threshold: float = MIN_RERANK_SCORE) -> bool:
        """
        Returns True only if at least one chunk has a rerank score above the threshold.
        Checks both 'rerank_score' and 'rerank' key names to be compatible with the
        reranker service output format.
        Falls back to True when no rerank scores are present (so dense-only results still pass).
        """
        scores = [
            chunk.get("rerank_score") if chunk.get("rerank_score") is not None else chunk.get("rerank")
            for chunk in context_chunks
        ]
        scores = [s for s in scores if s is not None]
        if not scores:
            return bool(context_chunks)   # no rerank info → trust retrieval
        return max(scores) >= threshold

    async def generate_rag_response(
        self,
        query: str,
        context_chunks: List[Dict],
        conversation_history: list = None
    ) -> str:
        """RAG path: inject retrieved context chunks and generate a grounded answer."""

        # ── Gate: low relevance — no chunk scores the threshold ──────────────
        if context_chunks and not self._has_relevant_chunks(context_chunks):
            print(f"[LLM] All chunks below relevance threshold for '{query}' — answering from general knowledge.")
            context_chunks = []   # let the prompt fall through to general-knowledge path

        # 1. Format context snippets
        if context_chunks:
            formatted_chunks = []
            for chunk in context_chunks:
                meta = chunk.get("metadata", {}) if isinstance(chunk.get("metadata"), dict) else {}
                filename = meta.get("filename", "unknown")
                page = meta.get("page_no", "?")
                headings = meta.get("headings", [])
                section = headings[-1] if headings else ""
                content = chunk.get("content", "")

                header_parts = [f"Source: {filename}", f"Page {page}"]
                if section:
                    header_parts.append(f"Section: {section}")
                header = " | ".join(header_parts)
                formatted_chunks.append(f"[{header}]\n{content}")

            context_str = "\n\n".join(formatted_chunks)
        else:
            context_str = "No document context retrieved. Answer from general knowledge."

        # 2. Inject context into system prompt
        formatted_system = self.system_prompt.replace("{{context}}", context_str)
        print("[DEBUG] Final prompt context preview:\n", formatted_system[:1000])

        # 3. Build prompt
        prompt = self._build_prompt(formatted_system, query, conversation_history)

        # 4. Run inference in executor (non-blocking)
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self._executor, lambda: self._run_inference(prompt, max_new_tokens=512)
            )
            return result
        except Exception as e:
            return f"Error during LLM generation: {str(e)}"


# Singleton instance
llm_service = LocalLLMService()


if __name__ == "__main__":
    async def test():
        response = await llm_service.generate_rag_response(
            "What is specific heat capacity?", []
        )
        print(response)

    asyncio.run(test())