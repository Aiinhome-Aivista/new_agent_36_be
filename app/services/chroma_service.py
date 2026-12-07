"""
Vector Store Service Module for DevKnow (ChromaDB + Azure AI Search).

Provides vector database storage for semantic function matching, code rule retrieval,
and hybrid metadata filtering supporting:
1. CHROMA / DEFAULT (Local Persistent ChromaDB via `data/chroma_db`)
2. AZURE (Azure AI Search vector index via REST API 2024-07-01)

Key Capabilities:
1. Per-Model Collection / Index Isolation: Default local SentenceTransformer
   (`all-MiniLM-L6-v2`) preserves the existing default collection/index name;
   alternate embedding models automatically receive scoped indexes so dimensions never collide.
2. Cosine Similarity Normalization: Maps vector search distances/scores consistently to [0.0, 1.0].
3. Chroma SQLite FTS5 Auto-Repair: Recovers corrupted local FTS tables without losing vectors.
4. Chunked Batch Upsert: Upserts in chunks of 500 across both ChromaDB and Azure AI Search.
5. Defensive Null-Safety & Adapter Methods: Exposes unified methods (`upsert_function`,
   `upsert_batch`, `search_similar`, `delete_function`, `clear_collection`, `get_count`)
   plus standard vector adapter aliases (`get`, `query`, `search`, `add_chunks`,
   `delete_document_chunks`).
"""

import os
import re
import hashlib
import sqlite3
import logging
from typing import List, Dict, Any, Optional, Union
import requests

# Lazy module references to chromadb to avoid blocking startup (loads on first vector operation)
chromadb = None  # type: ignore
Settings = None  # type: ignore

from app.config import Config
from app.services.embedding_service import embedding_service

logger = logging.getLogger("DevKnow.Chroma")


class ChromaService:
    """
    Singleton Vector Store Manager supporting local ChromaDB and Azure AI Search,
    preserving backward compatibility for all existing callers.
    """
    _instance: Optional["ChromaService"] = None
    _client = None
    _collection = None

    @classmethod
    def get_instance(cls) -> "ChromaService":
        """
        Thread-safe singleton accessor for ChromaService.

        Returns:
            ChromaService: Global shared instance.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        """
        Initializes vector store configuration lazily without blocking server startup.
        """
        self.chroma_path = str(Config.CHROMA_PATH)
        Config.ensure_directories()
        self._client = None
        self._collection = None
        self._active_collection_name: Optional[str] = None
        self._azure_verified_indexes: set = set()

    @classmethod
    def get_vector_provider(cls) -> str:
        """Returns normalized active vector provider ('CHROMA' or 'AZURE')."""
        raw = (Config.VECTOR_DB_PROVIDER or "CHROMA").strip().upper()
        if raw in ("AZURE", "AZURE_SEARCH", "AZURE_AI_SEARCH"):
            return "AZURE"
        if raw in ("CHROMA", "CHROMADB", "DEFAULT", "LOCAL"):
            return "CHROMA"
        logger.warning(f"Unsupported VECTOR_DB_PROVIDER '{raw}'; defaulting to CHROMA.")
        return "CHROMA"

    @classmethod
    def is_azure_mode(cls) -> bool:
        return cls.get_vector_provider() == "AZURE"

    @classmethod
    def get_collection_name(cls) -> str:
        """
        Resolves the active vector collection / Azure Search index name while protecting existing data:
        - Default local SentenceTransformer (`sentence-transformers/all-MiniLM-L6-v2`) keeps the base
          collection/index name unchanged (`devknow_functions` or `devknow-functions-index`).
        - Alternate embedding providers/models automatically receive an isolated model-scoped name.
        """
        prov = (Config.EMBEDDING_PROVIDER or "LOCAL").strip().upper()
        if prov == "HUGGINGFACE":
            prov = "LOCAL"
        active_model = embedding_service.get_active_model_name()
        is_default_emb = (prov == "LOCAL" and active_model == "sentence-transformers/all-MiniLM-L6-v2")

        if cls.is_azure_mode():
            base = (Config.AZURE_SEARCH_INDEX_NAME or "devknow-functions-index").strip().lower()
            base = re.sub(r"[^a-z0-9-]+", "-", base).strip("-") or "devknow-functions-index"
            if is_default_emb:
                return base
            raw_suffix = f"{prov.lower()}-{active_model.lower()}"
            safe_suffix = re.sub(r"[^a-z0-9-]+", "-", raw_suffix).strip("-") or "custom"
            candidate = f"{base}-{safe_suffix}"
            if len(candidate) > 128:
                digest = hashlib.md5(raw_suffix.encode("utf-8")).hexdigest()[:8]
                candidate = f"{candidate[:128 - len(digest) - 1].rstrip('-')}-{digest}"
            return candidate

        base = (Config.CHROMA_COLLECTION_NAME or "devknow_functions").strip()
        if is_default_emb:
            return base

        raw_suffix = f"{prov.lower()}_{active_model.lower()}"
        safe_suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_suffix).strip("_-") or "custom"
        candidate = f"{base}__{safe_suffix}"
        if len(candidate) > 63:
            digest = hashlib.md5(raw_suffix.encode("utf-8")).hexdigest()[:8]
            max_prefix = 63 - len(digest) - 1
            candidate = f"{candidate[:max_prefix].rstrip('_-')}_{digest}"
        return candidate

    def _ensure_collection(self) -> None:
        """Ensures local ChromaDB client & active model-scoped collection are ready."""
        if self.is_azure_mode():
            return
        target_path = str(Config.CHROMA_PATH)
        target_collection = self.get_collection_name()
        if (
            self._collection is None
            or self._client is None
            or self.chroma_path != target_path
            or self._active_collection_name != target_collection
        ):
            self._init_client()

    def _repair_sqlite_fts(self) -> None:
        """
        Auto-repairs corrupted SQLite FTS5 shadow tables in ChromaDB metadata segment.
        """
        db_file = os.path.join(self.chroma_path, "chroma.sqlite3")
        if not os.path.exists(db_file):
            return

        logger.warning(f"Attempting automated repair of Chroma SQLite FTS tables at {db_file}...")
        try:
            conn = sqlite3.connect(db_file)
            cur = conn.cursor()
            cur.execute("PRAGMA writable_schema = ON;")
            cur.execute("DELETE FROM sqlite_schema WHERE name LIKE 'embedding_fulltext_search%';")
            cur.execute("PRAGMA writable_schema = OFF;")
            conn.commit()
            conn.close()

            conn = sqlite3.connect(db_file)
            cur = conn.cursor()
            cur.execute("VACUUM;")
            conn.commit()
            cur.execute("CREATE VIRTUAL TABLE embedding_fulltext_search USING fts5(string_value, tokenize='trigram');")
            conn.commit()
            conn.close()
            logger.info("Automated repair of Chroma SQLite FTS tables completed successfully.")
        except Exception as e:
            logger.error(f"Error during SQLite FTS repair: {e}")

    def _init_client(self) -> None:
        """
        Initializes the ChromaDB persistent client and retrieves or creates
        the model-scoped collection configured with cosine distance metric.
        """
        global chromadb, Settings
        self.chroma_path = str(Config.CHROMA_PATH)

        if chromadb is None or Settings is None:
            try:
                import chromadb  # type: ignore[import-untyped, import-not-found]
                from chromadb.config import Settings  # type: ignore[import-untyped, import-not-found]
            except (ImportError, ModuleNotFoundError):
                chromadb = None  # type: ignore
                Settings = None  # type: ignore

        if chromadb is None or Settings is None:
            logger.warning("ChromaDB library is not loaded. Operating in fallback vector mode.")
            return

        collection_name = self.get_collection_name()

        for attempt in range(2):
            try:
                if self._client is None or getattr(self._client, "_devknow_path", None) != self.chroma_path:
                    self._client = chromadb.PersistentClient(
                        path=self.chroma_path,
                        settings=Settings(anonymized_telemetry=False)
                    )
                    setattr(self._client, "_devknow_path", self.chroma_path)
                self._collection = self._client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                self._active_collection_name = collection_name
                count = self._collection.count()
                logger.info(
                    f"ChromaDB initialized at {self.chroma_path} "
                    f"(Collection: '{collection_name}', Count: {count})"
                )
                return
            except Exception as e:
                err_str = str(e).lower()
                if attempt == 0 and ("metadata segment" in err_str or "vtable constructor failed" in err_str):
                    logger.warning(f"ChromaDB metadata segment issue detected ({e}). Attempting auto-repair...")
                    try:
                        self._repair_sqlite_fts()
                        continue
                    except Exception as repair_err:
                        logger.error(f"Failed automated repair of Chroma SQLite: {repair_err}")
                logger.error(f"Failed to initialize ChromaDB: {e}")
                raise

    # ── Azure AI Search REST Helpers ─────────────────────────────────────────

    @staticmethod
    def _azure_headers() -> Dict[str, str]:
        return {
            "api-key": (Config.AZURE_SEARCH_API_KEY or "").strip(),
            "Content-Type": "application/json",
        }

    @staticmethod
    def _azure_endpoint() -> str:
        return (Config.AZURE_SEARCH_ENDPOINT or "").strip().rstrip("/")

    @staticmethod
    def _azure_api_version() -> str:
        return (getattr(Config, "AZURE_SEARCH_API_VERSION", "") or "2024-07-01").strip()

    def _azure_configured(self) -> bool:
        return bool(self._azure_endpoint() and (Config.AZURE_SEARCH_API_KEY or "").strip())

    def _ensure_azure_index(self, dimensions: Optional[int] = None) -> bool:
        """
        Ensures the target Azure AI Search vector index exists; creates it automatically
        via REST API (`2024-07-01`) if HTTP 404 is returned.
        """
        if not self._azure_configured():
            logger.error("AZURE_SEARCH_ENDPOINT or AZURE_SEARCH_API_KEY missing in .env for VECTOR_DB_PROVIDER=AZURE.")
            return False

        index_name = self.get_collection_name()
        if index_name in self._azure_verified_indexes:
            return True

        endpoint = self._azure_endpoint()
        api_ver = self._azure_api_version()
        url = f"{endpoint}/indexes/{index_name}?api-version={api_ver}"
        headers = self._azure_headers()

        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 200:
                self._azure_verified_indexes.add(index_name)
                return True
            if resp.status_code != 404:
                logger.error(f"Azure AI Search index check failed: HTTP {resp.status_code} - {resp.text}")
                return False

            dims = dimensions or embedding_service.dimension
            schema = {
                "name": index_name,
                "fields": [
                    {"name": "id", "type": "Edm.String", "key": True, "searchable": False, "filterable": True},
                    {"name": "mysql_id", "type": "Edm.Int64", "filterable": True, "sortable": True},
                    {"name": "function_name", "type": "Edm.String", "searchable": True, "filterable": True},
                    {"name": "rule_version_name", "type": "Edm.String", "searchable": True, "filterable": True},
                    {"name": "programming_language", "type": "Edm.String", "searchable": False, "filterable": True},
                    {"name": "framework", "type": "Edm.String", "searchable": False, "filterable": True},
                    {"name": "version", "type": "Edm.String", "searchable": False, "filterable": True},
                    {"name": "class_name", "type": "Edm.String", "searchable": True, "filterable": True},
                    {"name": "namespace", "type": "Edm.String", "searchable": True, "filterable": True},
                    {"name": "knowledge_source", "type": "Edm.String", "searchable": False, "filterable": True},
                    {"name": "source_file_id", "type": "Edm.Int64", "filterable": True},
                    {"name": "document", "type": "Edm.String", "searchable": True},
                    {
                        "name": "embedding",
                        "type": "Collection(Edm.Single)",
                        "searchable": True,
                        "dimensions": int(dims),
                        "vectorSearchProfile": "devknow-hnsw-profile",
                    },
                ],
                "vectorSearch": {
                    "algorithms": [
                        {
                            "name": "devknow-hnsw-algo",
                            "kind": "hnsw",
                            "hnswParameters": {
                                "metric": "cosine",
                                "m": 4,
                                "efConstruction": 400,
                                "efSearch": 500,
                            },
                        }
                    ],
                    "profiles": [
                        {"name": "devknow-hnsw-profile", "algorithm": "devknow-hnsw-algo"}
                    ],
                },
            }

            create_resp = requests.put(url, headers=headers, json=schema, timeout=30)
            if create_resp.status_code in (200, 201):
                logger.info(f"Created Azure AI Search vector index '{index_name}' ({dims} dimensions).")
                self._azure_verified_indexes.add(index_name)
                return True

            logger.error(f"Failed creating Azure AI Search index '{index_name}': HTTP {create_resp.status_code} - {create_resp.text}")
            return False
        except Exception as e:
            logger.error(f"Azure AI Search index initialization error: {e}")
            return False

    @staticmethod
    def _build_azure_doc(doc_id: str, document: str, embedding: List[float], metadata: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "@search.action": "mergeOrUpload",
            "id": doc_id,
            "mysql_id": metadata["mysql_id"],
            "function_name": metadata["function_name"],
            "rule_version_name": metadata["rule_version_name"],
            "programming_language": metadata["programming_language"],
            "framework": metadata["framework"],
            "version": metadata["version"],
            "class_name": metadata["class_name"],
            "namespace": metadata["namespace"],
            "knowledge_source": metadata["knowledge_source"],
            "source_file_id": metadata["source_file_id"],
            "document": document,
            "embedding": embedding,
        }

    def _azure_upsert_docs(self, docs: List[Dict[str, Any]]) -> bool:
        if not docs:
            return True
        dims = len(docs[0].get("embedding", [])) or None
        if not self._ensure_azure_index(dimensions=dims):
            return False

        index_name = self.get_collection_name()
        url = f"{self._azure_endpoint()}/indexes/{index_name}/docs/index?api-version={self._azure_api_version()}"
        try:
            resp = requests.post(url, headers=self._azure_headers(), json={"value": docs}, timeout=60)
            if resp.status_code in (200, 207):
                return True
            logger.error(f"Azure AI Search upsert failed: HTTP {resp.status_code} - {resp.text}")
            return False
        except Exception as e:
            logger.error(f"Azure AI Search upsert exception: {e}")
            return False

    @staticmethod
    def _escape_odata(value: str) -> str:
        return value.replace("'", "''")

    def _azure_search_similar(
        self,
        query: str,
        top_k: int,
        language: Optional[str] = None,
        framework: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not self._azure_configured():
            logger.error("AZURE_SEARCH_ENDPOINT or AZURE_SEARCH_API_KEY missing in .env.")
            return []

        query_embedding = embedding_service.embed_query(query)
        if not query_embedding:
            logger.warning(f"Could not generate query embedding for query: '{query[:50]}'")
            return []

        filters: List[str] = []
        if language and language.strip() and language.strip().lower() != "all":
            filters.append(f"programming_language eq '{self._escape_odata(language.strip().lower())}'")
        if framework and framework.strip() and framework.strip().lower() != "all":
            filters.append(f"framework eq '{self._escape_odata(framework.strip().lower())}'")

        index_name = self.get_collection_name()
        url = f"{self._azure_endpoint()}/indexes/{index_name}/docs/search?api-version={self._azure_api_version()}"
        payload: Dict[str, Any] = {
            "vectorQueries": [
                {
                    "kind": "vector",
                    "vector": query_embedding,
                    "fields": "embedding",
                    "k": max(1, top_k),
                }
            ],
            "select": "id,mysql_id,function_name,programming_language,framework,version,knowledge_source,rule_version_name,document",
            "top": max(1, top_k),
        }
        if filters:
            payload["filter"] = " and ".join(filters)

        try:
            resp = requests.post(url, headers=self._azure_headers(), json=payload, timeout=30)
            if resp.status_code == 404:
                return []
            if resp.status_code != 200:
                logger.error(f"Azure AI Search query error: HTTP {resp.status_code} - {resp.text}")
                return []

            matches: List[Dict[str, Any]] = []
            for row in resp.json().get("value", []):
                raw_score = float(row.get("@search.score", 0.0) or 0.0)
                similarity = max(0.0, min(1.0, raw_score))
                distance = max(0.0, min(1.0, 1.0 - similarity))
                matches.append({
                    "id": row.get("id"),
                    "mysql_id": row.get("mysql_id"),
                    "function_name": row.get("function_name"),
                    "programming_language": row.get("programming_language"),
                    "framework": row.get("framework"),
                    "version": row.get("version"),
                    "knowledge_source": row.get("knowledge_source"),
                    "rule_version_name": row.get("rule_version_name"),
                    "similarity": round(similarity, 4),
                    "distance": round(distance, 4),
                    "document_preview": row.get("document", "")
                })
            matches.sort(key=lambda x: x["similarity"], reverse=True)
            return matches
        except Exception as e:
            logger.error(f"Azure AI Search query exception: {e}")
            return []

    # ── Shared Document & Metadata Builders ──────────────────────────────────

    def build_search_document(
        self,
        function_name: str,
        rule_version_name: str = "",
        rule_version_description: str = "",
        function_header: str = "",
        programming_language: str = "general",
        framework: str = "",
        description: str = "",
        class_name: str = "",
        namespace: str = "",
        additional_metadata: str = ""
    ) -> str:
        """
        Constructs a structured, token-dense representation for embedding vectorization.
        """
        parts = []
        if rule_version_name:
            parts.append(f"Rule/Module: {str(rule_version_name).strip()}")
        if rule_version_description:
            parts.append(f"Context: {str(rule_version_description).strip()}")
        parts.append(f"Function: {str(function_name).strip()}")
        parts.append(f"Language: {str(programming_language).strip()}")
        if framework:
            parts.append(f"Framework: {str(framework).strip()}")
        if class_name:
            parts.append(f"Class: {str(class_name).strip()}")
        if namespace:
            parts.append(f"Namespace: {str(namespace).strip()}")
        if function_header:
            parts.append(f"Signature: {str(function_header).strip()}")
        if description:
            parts.append(f"Description: {str(description).strip()}")
        if additional_metadata:
            parts.append(f"Metadata: {str(additional_metadata).strip()}")

        return " | ".join(parts)

    @staticmethod
    def _sanitize_metadata(
        mysql_id: int,
        function_name: str,
        rule_version_name: str,
        programming_language: str,
        framework: str,
        version: str,
        class_name: str,
        namespace: str,
        knowledge_source: str,
        source_file_id: Optional[int]
    ) -> Dict[str, Any]:
        return {
            "mysql_id": int(mysql_id),
            "function_name": str(function_name or "unnamed"),
            "rule_version_name": str(rule_version_name or ""),
            "programming_language": str(programming_language or "general").lower(),
            "framework": str(framework or "").lower(),
            "version": str(version or "1.0.0"),
            "class_name": str(class_name or ""),
            "namespace": str(namespace or ""),
            "knowledge_source": str(knowledge_source or "excel"),
            "source_file_id": int(source_file_id) if source_file_id is not None else 0
        }

    # ── Public Vector Store Operations ───────────────────────────────────────

    def upsert_function(
        self,
        mysql_id: int,
        function_name: str,
        rule_version_name: str = "",
        rule_version_description: str = "",
        function_header: str = "",
        programming_language: str = "general",
        framework: str = "",
        version: str = "1.0.0",
        class_name: str = "",
        namespace: str = "",
        description: str = "",
        additional_metadata: str = "",
        knowledge_source: str = "excel",
        source_file_id: Optional[int] = None
    ) -> bool:
        """
        Vectorizes and indexes or updates a single function record in the active vector DB.
        """
        doc = self.build_search_document(
            function_name=function_name,
            rule_version_name=rule_version_name,
            rule_version_description=rule_version_description,
            function_header=function_header,
            programming_language=programming_language,
            framework=framework,
            description=description,
            class_name=class_name,
            namespace=namespace,
            additional_metadata=additional_metadata
        )

        embedding = embedding_service.embed_text(doc)
        if not embedding:
            logger.warning(f"Could not generate embedding for function '{function_name}' ({mysql_id}). Skipping vector upsert.")
            return False

        metadata = self._sanitize_metadata(
            mysql_id=mysql_id,
            function_name=function_name,
            rule_version_name=rule_version_name,
            programming_language=programming_language,
            framework=framework,
            version=version,
            class_name=class_name,
            namespace=namespace,
            knowledge_source=knowledge_source,
            source_file_id=source_file_id,
        )

        if self.is_azure_mode():
            return self._azure_upsert_docs([
                self._build_azure_doc(f"fn_{mysql_id}", doc, embedding, metadata)
            ])

        self._ensure_collection()
        try:
            self._collection.upsert(
                ids=[f"fn_{mysql_id}"],
                embeddings=[embedding],
                documents=[doc],
                metadatas=[metadata]
            )
            return True
        except Exception as e:
            logger.error(f"Error upserting function {mysql_id} into ChromaDB: {e}")
            return False

    def upsert_batch(self, items: List[Dict[str, Any]]) -> int:
        """
        Batch vectorization and chunked upsert for high-throughput ingestion.
        """
        if not items:
            return 0

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for item in items:
            m_id = item.get("mysql_id")
            if m_id is None:
                continue

            f_name = item.get("function_name", "unnamed")
            p_lang = item.get("programming_language") or "general"
            f_work = item.get("framework") or ""

            doc = self.build_search_document(
                function_name=f_name,
                rule_version_name=item.get("rule_version_name", ""),
                rule_version_description=item.get("rule_version_description", ""),
                function_header=item.get("function_header", ""),
                programming_language=p_lang,
                framework=f_work,
                description=item.get("description", ""),
                class_name=item.get("class_name", ""),
                namespace=item.get("namespace", ""),
                additional_metadata=item.get("additional_metadata", "")
            )
            documents.append(doc)
            ids.append(f"fn_{m_id}")
            metadatas.append(self._sanitize_metadata(
                mysql_id=int(m_id),
                function_name=f_name,
                rule_version_name=item.get("rule_version_name") or "",
                programming_language=p_lang,
                framework=f_work,
                version=item.get("version") or "1.0.0",
                class_name=item.get("class_name") or "",
                namespace=item.get("namespace") or "",
                knowledge_source=item.get("knowledge_source") or "excel",
                source_file_id=item.get("source_file_id") or 0,
            ))

        if not ids:
            return 0

        embeddings = embedding_service.embed_documents(documents)
        if not embeddings or len(embeddings) != len(ids):
            logger.error("Embedding count mismatch or empty embeddings generated during batch upsert.")
            return 0

        CHUNK_SIZE = 500
        total_upserted = 0

        if self.is_azure_mode():
            for i in range(0, len(ids), CHUNK_SIZE):
                chunk_docs = [
                    self._build_azure_doc(ids[j], documents[j], embeddings[j], metadatas[j])
                    for j in range(i, min(i + CHUNK_SIZE, len(ids)))
                ]
                if self._azure_upsert_docs(chunk_docs):
                    total_upserted += len(chunk_docs)
            logger.info(f"Successfully upserted {total_upserted} vectors into Azure AI Search.")
            return total_upserted

        self._ensure_collection()
        for i in range(0, len(ids), CHUNK_SIZE):
            chunk_ids = ids[i:i + CHUNK_SIZE]
            chunk_embeddings = embeddings[i:i + CHUNK_SIZE]
            chunk_documents = documents[i:i + CHUNK_SIZE]
            chunk_metadatas = metadatas[i:i + CHUNK_SIZE]

            try:
                self._collection.upsert(
                    ids=chunk_ids,
                    embeddings=chunk_embeddings,
                    documents=chunk_documents,
                    metadatas=chunk_metadatas
                )
                total_upserted += len(chunk_ids)
            except Exception as e:
                logger.error(f"Error upserting chunk [{i}:{i + CHUNK_SIZE}] into ChromaDB: {e}")

        logger.info(f"Successfully upserted {total_upserted} vectors into ChromaDB in chunks.")
        return total_upserted

    def search_similar(
        self,
        query: str,
        top_k: int = 5,
        language: Optional[str] = None,
        framework: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Executes semantic nearest-neighbor search against the active vector store.
        """
        if not query or not query.strip():
            return []

        if self.is_azure_mode():
            return self._azure_search_similar(query, top_k=top_k, language=language, framework=framework)

        self._ensure_collection()

        count = self.get_count()
        if count == 0:
            return []

        query_embedding = embedding_service.embed_query(query)
        if not query_embedding:
            logger.warning(f"Could not generate query embedding for query: '{query[:50]}'")
            return []

        where_filter: Dict[str, Any] = {}
        if language and language.strip() and language.strip().lower() != "all":
            where_filter["programming_language"] = language.strip().lower()
        if framework and framework.strip() and framework.strip().lower() != "all":
            where_filter["framework"] = framework.strip().lower()

        where_clause: Optional[Dict[str, Any]] = None
        if len(where_filter) == 1:
            where_clause = where_filter
        elif len(where_filter) > 1:
            where_clause = {"$and": [{k: v} for k, v in where_filter.items()]}

        n_results = min(max(1, top_k), count)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause,
                include=["metadatas", "distances", "documents"]
            )
        except Exception as e:
            logger.error(f"ChromaDB query execution error: {e}")
            return []

        matches: List[Dict[str, Any]] = []
        if results and "ids" in results and results["ids"]:
            ids = results["ids"][0]
            distances = results["distances"][0] if "distances" in results else [0.0] * len(ids)
            metas = results["metadatas"][0] if "metadatas" in results else [{}] * len(ids)
            docs = results["documents"][0] if "documents" in results else [""] * len(ids)

            for i, doc_id in enumerate(ids):
                distance = distances[i] if i < len(distances) else 1.0
                similarity = max(0.0, min(1.0, 1.0 - distance))

                meta = metas[i] if i < len(metas) else {}
                matches.append({
                    "id": doc_id,
                    "mysql_id": meta.get("mysql_id"),
                    "function_name": meta.get("function_name"),
                    "programming_language": meta.get("programming_language"),
                    "framework": meta.get("framework"),
                    "version": meta.get("version"),
                    "knowledge_source": meta.get("knowledge_source"),
                    "rule_version_name": meta.get("rule_version_name"),
                    "similarity": round(similarity, 4),
                    "distance": round(distance, 4),
                    "document_preview": docs[i] if i < len(docs) else ""
                })

        matches.sort(key=lambda x: x["similarity"], reverse=True)
        return matches

    def delete_function(self, mysql_id: int) -> bool:
        """
        Removes a function vector record from the active vector store by relational primary key.
        """
        if self.is_azure_mode():
            return self.delete_document_chunks([mysql_id])

        self._ensure_collection()
        try:
            self._collection.delete(ids=[f"fn_{mysql_id}"])
            logger.info(f"Deleted vector fn_{mysql_id} from ChromaDB.")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete vector fn_{mysql_id}: {e}")
            return False

    def clear_collection(self) -> bool:
        """
        Resets and re-creates the active model-scoped ChromaDB collection or Azure Search index.
        """
        index_or_col = self.get_collection_name()

        if self.is_azure_mode():
            if not self._azure_configured():
                return False
            url = f"{self._azure_endpoint()}/indexes/{index_or_col}?api-version={self._azure_api_version()}"
            try:
                resp = requests.delete(url, headers=self._azure_headers(), timeout=30)
                if resp.status_code in (200, 204, 404):
                    self._azure_verified_indexes.discard(index_or_col)
                    logger.info(f"Azure AI Search index '{index_or_col}' cleared.")
                    return True
                logger.error(f"Error resetting Azure AI Search index '{index_or_col}': HTTP {resp.status_code} - {resp.text}")
                return False
            except Exception as e:
                logger.error(f"Error resetting Azure AI Search index: {e}")
                return False

        self._ensure_collection()
        try:
            try:
                self._client.delete_collection(index_or_col)
            except Exception as del_err:
                logger.debug(f"Collection deletion notice (safe to ignore if not exists): {del_err}")

            self._collection = self._client.get_or_create_collection(
                name=index_or_col,
                metadata={"hnsw:space": "cosine"}
            )
            self._active_collection_name = index_or_col
            logger.info(f"ChromaDB '{index_or_col}' collection cleared.")
            return True
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            return False

    def get_count(self) -> int:
        """
        Returns the total number of vectors indexed in the active collection / index.
        """
        if self.is_azure_mode():
            if not self._azure_configured():
                return 0
            index_name = self.get_collection_name()
            url = f"{self._azure_endpoint()}/indexes/{index_name}/docs/$count?api-version={self._azure_api_version()}"
            try:
                resp = requests.get(url, headers=self._azure_headers(), timeout=15)
                if resp.status_code == 200:
                    return int(resp.text.strip())
                return 0
            except Exception as e:
                logger.debug(f"Error getting Azure AI Search doc count: {e}")
                return 0

        self._ensure_collection()
        try:
            return self._collection.count() if self._collection else 0
        except Exception as e:
            logger.debug(f"Error getting collection count: {e}")
            return 0

    # ── Standardized Vector Adapter Methods ──────────────────────────────────

    def get(self, ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Retrieves vector records by string ID (`fn_<mysql_id>`) from the active vector store."""
        if not ids:
            return {"ids": [], "metadatas": [], "documents": []}

        if self.is_azure_mode():
            if not self._azure_configured():
                return {"ids": [], "metadatas": [], "documents": []}
            index_name = self.get_collection_name()
            url = f"{self._azure_endpoint()}/indexes/{index_name}/docs/search?api-version={self._azure_api_version()}"
            filter_expr = " or ".join(f"id eq '{self._escape_odata(str(doc_id))}'" for doc_id in ids)
            payload = {
                "filter": filter_expr,
                "select": "id,mysql_id,function_name,programming_language,framework,version,knowledge_source,rule_version_name,document",
                "top": len(ids),
            }
            try:
                resp = requests.post(url, headers=self._azure_headers(), json=payload, timeout=30)
                if resp.status_code != 200:
                    return {"ids": [], "metadatas": [], "documents": []}
                rows = resp.json().get("value", [])
                return {
                    "ids": [r.get("id") for r in rows],
                    "metadatas": [
                        {
                            "mysql_id": r.get("mysql_id"),
                            "function_name": r.get("function_name"),
                            "programming_language": r.get("programming_language"),
                            "framework": r.get("framework"),
                            "version": r.get("version"),
                            "knowledge_source": r.get("knowledge_source"),
                            "rule_version_name": r.get("rule_version_name"),
                        }
                        for r in rows
                    ],
                    "documents": [r.get("document", "") for r in rows],
                }
            except Exception as e:
                logger.debug(f"Azure AI Search get() notice: {e}")
                return {"ids": [], "metadatas": [], "documents": []}

        self._ensure_collection()
        return self._collection.get(ids=ids) if self._collection else {"ids": [], "metadatas": [], "documents": []}

    def query(
        self,
        query: str,
        top_k: int = 5,
        language: Optional[str] = None,
        framework: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Adapter alias delegating to search_similar."""
        return self.search_similar(query=query, top_k=top_k, language=language, framework=framework)

    def search(
        self,
        query: str,
        top_k: int = 5,
        language: Optional[str] = None,
        framework: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Adapter alias delegating to search_similar."""
        return self.search_similar(query=query, top_k=top_k, language=language, framework=framework)

    def add_chunks(self, items: List[Dict[str, Any]]) -> int:
        """Adapter alias delegating to upsert_batch."""
        return self.upsert_batch(items)

    def delete_document_chunks(self, doc_ids: Union[List[Union[int, str]], int, str]) -> bool:
        """Removes one or more records by numeric mysql_id or string ID (`fn_<id>`)."""
        raw_list = doc_ids if isinstance(doc_ids, list) else [doc_ids]
        if not raw_list:
            return True

        str_ids = [str(d) if str(d).startswith("fn_") else f"fn_{d}" for d in raw_list]

        if self.is_azure_mode():
            if not self._azure_configured():
                return False
            index_name = self.get_collection_name()
            url = f"{self._azure_endpoint()}/indexes/{index_name}/docs/index?api-version={self._azure_api_version()}"
            payload = {"value": [{"@search.action": "delete", "id": doc_id} for doc_id in str_ids]}
            try:
                resp = requests.post(url, headers=self._azure_headers(), json=payload, timeout=30)
                if resp.status_code in (200, 207):
                    logger.info(f"Deleted {len(str_ids)} vector(s) from Azure AI Search.")
                    return True
                logger.warning(f"Failed deleting vectors from Azure AI Search: HTTP {resp.status_code} - {resp.text}")
                return False
            except Exception as e:
                logger.warning(f"Azure AI Search delete notice: {e}")
                return False

        self._ensure_collection()
        try:
            self._collection.delete(ids=str_ids)
            return True
        except Exception as e:
            logger.warning(f"Failed deleting vectors from ChromaDB: {e}")
            return False


# Singleton export for system-wide consumption
chroma_service = ChromaService.get_instance()
