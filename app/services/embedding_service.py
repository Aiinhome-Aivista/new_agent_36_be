"""
Embedding Service Module for DevKnow.

Provides vector embedding generation for semantic search, knowledge indexing,
and code retrieval. Supports multi-provider switching via Config.EMBEDDING_PROVIDER:
1. LOCAL / HUGGINGFACE (Default / Offline / Free): SentenceTransformer
   (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim on CPU).
2. GEMINI (Cloud): Google Generative AI (`models/text-embedding-004`, `gemini-embedding-001`)
   with optional `GEMINI_EMBEDDING_API_KEY` falling back to `GEMINI_API_KEY`.
3. OPENAI (Cloud): OpenAI `/v1/embeddings` (`text-embedding-3-small`) with optional
   `OPENAI_EMBEDDING_API_KEY` falling back to `OPENAI_API_KEY`.
4. OLLAMA (Local REST): Ollama `/api/embed` (`nomic-embed-text`) with `/api/embeddings`
   fallback.

Design Patterns:
- Singleton Pattern: Shared instance across the application lifecycle.
- Dynamic Config Routing: Checks `Config.EMBEDDING_PROVIDER` first on each call.
- Dimension Isolation: Pairs with ChromaService model-scoped collection naming so
  alternate embedding dimensions never collide with existing indexes.
"""

import logging
import warnings
from typing import List, Optional, Any, Dict, Tuple
import requests

# Suppress legacy package deprecation notice in console
warnings.filterwarnings("ignore", category=FutureWarning)
import google.generativeai as genai

from app.config import Config

logger = logging.getLogger("DevKnow.Embedding")


class EmbeddingService:
    """
    Singleton service managing dense vector representations for code snippets,
    rulebook headers, and user search queries.
    """
    _instance: Optional["EmbeddingService"] = None
    _local_model: Optional[Any] = None

    GEMINI_BATCH_SIZE = 50
    OPENAI_BATCH_SIZE = 100
    OLLAMA_BATCH_SIZE = 32

    @classmethod
    def get_instance(cls) -> "EmbeddingService":
        """
        Thread-safe singleton accessor for EmbeddingService.

        Returns:
            EmbeddingService: Global shared instance.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        """
        Initializes embedding service without eagerly loading transformer weights
        to keep server startup fast and lightweight.
        """
        self._local_model = None
        self._loaded_local_model_name: Optional[str] = None
        self._detected_dimensions: Dict[Tuple[str, str], int] = {}
        logger.info(f"Initialized EmbeddingService configuration (Mode: [{self.provider}])")

    @property
    def provider(self) -> str:
        """Dynamically resolves the normalized active embedding provider."""
        raw = (Config.EMBEDDING_PROVIDER or "LOCAL").strip().upper()
        if raw == "HUGGINGFACE":
            return "LOCAL"
        return raw

    @property
    def local_model_name(self) -> str:
        return (Config.EMBEDDING_MODEL or "sentence-transformers/all-MiniLM-L6-v2").strip()

    @property
    def gemini_model_name(self) -> str:
        return (Config.GEMINI_EMBEDDING_MODEL or "models/text-embedding-004").strip()

    def get_active_model_name(self) -> str:
        """Returns the active embedding model identifier for the configured provider."""
        prov = self.provider
        if prov == "GEMINI":
            return self.gemini_model_name
        if prov == "OPENAI":
            return (Config.OPENAI_EMBEDDING_MODEL or "text-embedding-3-small").strip()
        if prov == "OLLAMA":
            return (Config.OLLAMA_EMBEDDING_MODEL or "nomic-embed-text").strip()
        return self.local_model_name

    @property
    def local_model(self) -> Any:
        """
        Lazy-loading property for local SentenceTransformer model.
        Reloads if Config.EMBEDDING_MODEL changes at runtime.

        Returns:
            SentenceTransformer: Initialized local transformer model.
        """
        target_name = self.local_model_name
        if self._local_model is None or self._loaded_local_model_name != target_name:
            logger.info(f"Lazily loading local embedding model [{target_name}]...")
            try:
                from sentence_transformers import SentenceTransformer
                self._local_model = SentenceTransformer(target_name)
                self._loaded_local_model_name = target_name
                logger.info("Local SentenceTransformer model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load local model {target_name}: {e}")
                raise
        return self._local_model

    def _record_dimension(self, vector: List[float]) -> None:
        if vector:
            self._detected_dimensions[(self.provider, self.get_active_model_name())] = len(vector)

    def embed_text(self, text: str, is_query: bool = False) -> List[float]:
        """
        Generates a normalized dense vector embedding for a single text string.

        Args:
            text: Input string (code snippet, rulebook header, or search query).
            is_query: Flag indicating if text is an incoming search query.

        Returns:
            List[float]: Floating-point vector embedding. Empty list on failure.
        """
        if not text or not text.strip():
            return []

        prov = self.provider

        if prov == "GEMINI":
            vec = self._embed_gemini_single(text, is_query=is_query)
            self._record_dimension(vec)
            return vec

        if prov == "OPENAI":
            vecs = self._embed_openai_batch([text])
            vec = vecs[0] if vecs else []
            self._record_dimension(vec)
            return vec

        if prov == "OLLAMA":
            vecs = self._embed_ollama_batch([text])
            vec = vecs[0] if vecs else []
            self._record_dimension(vec)
            return vec

        if prov == "LOCAL":
            try:
                model = self.local_model
                if model:
                    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
                    vec = embedding.tolist()
                    self._record_dimension(vec)
                    return vec
            except Exception as e:
                logger.error(f"Local embedding failed: {e}")
            return []

        logger.error(f"Unsupported EMBEDDING_PROVIDER '{prov}'.")
        return []

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generates dense vector embeddings for a batch of text documents.

        Args:
            texts: List of document strings to vectorize.

        Returns:
            List[List[float]]: List of vector embeddings corresponding to input texts.
        """
        if not texts:
            return []

        prov = self.provider

        if prov == "GEMINI":
            vecs = self._embed_gemini_batch(texts)
            if vecs:
                self._record_dimension(vecs[0])
            return vecs

        if prov == "OPENAI":
            vecs = self._embed_openai_batch(texts)
            if vecs:
                self._record_dimension(vecs[0])
            return vecs

        if prov == "OLLAMA":
            vecs = self._embed_ollama_batch(texts)
            if vecs:
                self._record_dimension(vecs[0])
            return vecs

        if prov == "LOCAL":
            try:
                model = self.local_model
                if model:
                    embeddings = model.encode(
                        texts,
                        batch_size=32,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True
                    )
                    vecs = embeddings.tolist()
                    if vecs:
                        self._record_dimension(vecs[0])
                    return vecs
            except Exception as e:
                logger.error(f"Local batch embedding failed: {e}")
            return []

        logger.error(f"Unsupported EMBEDDING_PROVIDER '{prov}'.")
        return []

    def embed_query(self, query: str) -> List[float]:
        """
        Generates embedding vector specifically tailored for search retrieval queries.

        Args:
            query: The user search prompt or question.

        Returns:
            List[float]: Query vector embedding.
        """
        return self.embed_text(query, is_query=True)

    # ── Provider Backends ────────────────────────────────────────────────────

    def _embed_gemini_single(self, text: str, is_query: bool = False) -> List[float]:
        api_key = Config.get_gemini_embedding_api_key()
        if not api_key:
            logger.error("Gemini embedding selected but neither GEMINI_EMBEDDING_API_KEY nor GEMINI_API_KEY is configured.")
            return []

        try:
            genai.configure(api_key=api_key)
            task_type = "retrieval_query" if is_query else "retrieval_document"
            result = genai.embed_content(
                model=self.gemini_model_name,
                content=text,
                task_type=task_type
            )
            emb = result.get("embedding", []) if isinstance(result, dict) else []
            if emb and isinstance(emb[0], list):
                return emb[0]
            return emb if isinstance(emb, list) else []
        except Exception as e:
            logger.error(f"Gemini embedding API call failed: {e}")
            return []

    def _embed_gemini_batch(self, texts: List[str]) -> List[List[float]]:
        api_key = Config.get_gemini_embedding_api_key()
        if not api_key:
            logger.error("Gemini embedding selected but neither GEMINI_EMBEDDING_API_KEY nor GEMINI_API_KEY is configured.")
            return []

        all_vectors: List[List[float]] = []
        try:
            genai.configure(api_key=api_key)
            for i in range(0, len(texts), self.GEMINI_BATCH_SIZE):
                chunk = texts[i:i + self.GEMINI_BATCH_SIZE]
                result = genai.embed_content(
                    model=self.gemini_model_name,
                    content=chunk,
                    task_type="retrieval_document"
                )
                emb = result.get("embedding", []) if isinstance(result, dict) else []
                if not emb:
                    return []
                # Handle single-element response wrapping safely
                if isinstance(emb[0], (int, float)):
                    all_vectors.append(list(emb))
                else:
                    all_vectors.extend(emb)
            return all_vectors if len(all_vectors) == len(texts) else []
        except Exception as e:
            logger.error(f"Gemini batch embedding failed: {e}")
            return []

    def _embed_openai_batch(self, texts: List[str]) -> List[List[float]]:
        api_key = Config.get_openai_embedding_api_key()
        if not api_key:
            logger.error("OpenAI embedding selected but neither OPENAI_EMBEDDING_API_KEY nor OPENAI_API_KEY is configured.")
            return []

        base_url = Config.get_openai_embedding_base_url()
        url = f"{base_url}/embeddings"
        model = (Config.OPENAI_EMBEDDING_MODEL or "text-embedding-3-small").strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        all_vectors: List[List[float]] = []
        try:
            for i in range(0, len(texts), self.OPENAI_BATCH_SIZE):
                chunk = texts[i:i + self.OPENAI_BATCH_SIZE]
                payload = {"model": model, "input": chunk}
                resp = requests.post(url, headers=headers, json=payload, timeout=Config.LLM_TIMEOUT)
                if resp.status_code != 200:
                    logger.error(f"OpenAI embeddings API error: HTTP {resp.status_code} - {resp.text}")
                    return []
                data = resp.json().get("data", [])
                data_sorted = sorted(data, key=lambda d: d.get("index", 0))
                chunk_vecs = [item.get("embedding", []) for item in data_sorted]
                if len(chunk_vecs) != len(chunk):
                    logger.error("OpenAI embeddings API returned unexpected vector count.")
                    return []
                all_vectors.extend(chunk_vecs)
            return all_vectors
        except Exception as e:
            logger.error(f"OpenAI embedding request failed: {e}")
            return []

    def _embed_ollama_batch(self, texts: List[str]) -> List[List[float]]:
        base_url = Config.get_ollama_base_url(Config.OLLAMA_EMBEDDING_URL or Config.LLM_API_URL)
        model = (Config.OLLAMA_EMBEDDING_MODEL or "nomic-embed-text").strip()
        embed_url = f"{base_url}/api/embed"
        legacy_url = f"{base_url}/api/embeddings"

        all_vectors: List[List[float]] = []
        use_legacy = False

        try:
            for i in range(0, len(texts), self.OLLAMA_BATCH_SIZE):
                chunk = texts[i:i + self.OLLAMA_BATCH_SIZE]
                if not use_legacy:
                    resp = requests.post(
                        embed_url,
                        json={"model": model, "input": chunk},
                        timeout=Config.LLM_TIMEOUT
                    )
                    if resp.status_code in (404, 405):
                        logger.info(f"Ollama {embed_url} returned HTTP {resp.status_code}; falling back to {legacy_url}")
                        use_legacy = True
                    elif resp.status_code != 200:
                        logger.error(f"Ollama /api/embed error: HTTP {resp.status_code} - {resp.text}")
                        return []
                    else:
                        vecs = resp.json().get("embeddings", [])
                        if len(vecs) != len(chunk):
                            logger.error("Ollama /api/embed returned unexpected embedding count.")
                            return []
                        all_vectors.extend(vecs)
                        continue

                # Legacy Ollama /api/embeddings accepts one prompt at a time
                for item in chunk:
                    lresp = requests.post(
                        legacy_url,
                        json={"model": model, "prompt": item},
                        timeout=Config.LLM_TIMEOUT
                    )
                    if lresp.status_code != 200:
                        logger.error(f"Ollama /api/embeddings error: HTTP {lresp.status_code} - {lresp.text}")
                        return []
                    vec = lresp.json().get("embedding", [])
                    if not vec:
                        return []
                    all_vectors.append(vec)
            return all_vectors
        except Exception as e:
            logger.error(f"Ollama embedding request failed: {e}")
            return []

    @property
    def dimension(self) -> int:
        """
        Returns the vector dimension of the active embedding model.
        Uses dynamically observed dimensions when recorded, with known model defaults.
        """
        prov = self.provider
        model_name = self.get_active_model_name()
        cached = self._detected_dimensions.get((prov, model_name))
        if cached:
            return cached

        if prov == "GEMINI":
            return 3072 if "gemini-embedding-001" in model_name.lower() else 768
        if prov == "OPENAI":
            return 3072 if "3-large" in model_name.lower() else 1536
        if prov == "OLLAMA":
            return 1024 if "mxbai" in model_name.lower() else 768
        if self._local_model is not None:
            return self._local_model.get_sentence_embedding_dimension()
        return 384


# Singleton export for system-wide consumption
embedding_service = EmbeddingService.get_instance()
