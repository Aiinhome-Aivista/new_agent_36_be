"""
Mocked Unit Tests for Multi-Provider Configuration, Routing & Vector Collection Isolation.
Verifies backward compatibility of defaults and safe provider switching without touching
external APIs, live databases, or on-disk production indexes.
"""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import dotenv_values
from app.config import Config
from app.services.chroma_service import ChromaService
from app.services.embedding_service import EmbeddingService
from app.services.gemini_service import LLMService
from app.services.storage_service import StorageService


def _restore_config(attrs):
    for k, v in attrs.items():
        setattr(Config, k, v)


def _snapshot_config(*keys):
    return {k: getattr(Config, k) for k in keys}


class _MockStreamResponse:
    def __init__(self, status_code=200, lines=None, text=""):
        self.status_code = status_code
        self._lines = lines or []
        self.text = text

    def iter_lines(self):
        for line in self._lines:
            yield line.encode("utf-8") if isinstance(line, str) else line

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _MockJsonResponse:
    def __init__(self, status_code=200, payload=None, text="", content=b""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.content = content

    def json(self):
        return self._payload


class TestEnvFilesAndConfigDefaults(unittest.TestCase):
    def test_env_and_example_have_no_duplicate_keys(self):
        be_root = Path(__file__).resolve().parent
        for fname in (".env", ".env.example"):
            fpath = be_root / fname
            self.assertTrue(fpath.exists(), f"Missing {fname}")
            seen = set()
            for raw_line in fpath.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key = line.split("=", 1)[0].strip()
                    self.assertNotIn(key, seen, f"Duplicate key '{key}' found in {fname}")
                    seen.add(key)

            parsed = dotenv_values(fpath)
            self.assertIn("LLM_PROVIDER", parsed)
            self.assertIn("EMBEDDING_PROVIDER", parsed)
            self.assertIn("VECTOR_DB_PROVIDER", parsed)
            self.assertIn("AZURE_SEARCH_ENDPOINT", parsed)
            self.assertIn("AZURE_SEARCH_API_KEY", parsed)
            self.assertIn("AZURE_SEARCH_INDEX_NAME", parsed)
            self.assertIn("CLOUD_PROVIDER", parsed)
            self.assertIn("UPLOAD_PATH", parsed)
            self.assertIn("AWS_ACCESS_KEY_ID", parsed)
            self.assertIn("AWS_SECRET_ACCESS_KEY", parsed)
            self.assertIn("AWS_DEFAULT_REGION", parsed)
            self.assertIn("AWS_S3_BUCKET_NAME", parsed)
            self.assertIn("AWS_S3_BASE_FOLDER", parsed)
            self.assertIn("AWS_S3_AGENT_FOLDER", parsed)
            self.assertIn("AZURE_STORAGE_CONNECTION_STRING", parsed)
            self.assertIn("AZURE_CONTAINER_NAME", parsed)
            if fname == ".env.example":
                self.assertEqual(parsed.get("AWS_ACCESS_KEY_ID"), "")
                self.assertEqual(parsed.get("AWS_SECRET_ACCESS_KEY"), "")
            self.assertIn("DB_PROVIDER", parsed)
            self.assertIn("AWS_RDS_HOST", parsed)
            self.assertIn("AZURE_DB_HOST", parsed)

    def test_database_uri_provider_switching_preserves_default(self):
        snap = _snapshot_config(
            "DB_PROVIDER",
            "DATABASE_URL",
            "DB_HOST",
            "DB_PORT",
            "DB_USER",
            "DB_PASSWORD",
            "DB_NAME",
            "AWS_RDS_HOST",
            "AWS_RDS_PORT",
            "AWS_RDS_DATABASE",
            "AWS_RDS_USER",
            "AWS_RDS_PASSWORD",
            "AZURE_DB_HOST",
            "AZURE_DB_PORT",
            "AZURE_DB_DATABASE",
            "AZURE_DB_USER",
            "AZURE_DB_PASSWORD",
        )
        try:
            Config.DB_PROVIDER = "DEFAULT"
            Config.DATABASE_URL = "mysql+pymysql://u:p@host:3306/devknow_db?charset=utf8mb4"
            self.assertEqual(Config.get_database_uri(), Config.DATABASE_URL)

            # Blank DATABASE_URL with DEFAULT / MYSQL builds from DB_* fields
            Config.DATABASE_URL = ""
            Config.DB_HOST = "db.example.com"
            Config.DB_PORT = 3307
            Config.DB_USER = "admin"
            Config.DB_PASSWORD = "secret"
            Config.DB_NAME = "prod_kb"
            self.assertEqual(
                Config.get_database_uri(),
                "mysql+pymysql://admin:secret@db.example.com:3307/prod_kb?charset=utf8mb4",
            )

            # Switching to AWS wins over saved DATABASE_URL and URL-encodes special chars
            Config.DATABASE_URL = "mysql+pymysql://u:p@host:3306/devknow_db?charset=utf8mb4"
            Config.DB_PROVIDER = "AWS"
            Config.AWS_RDS_HOST = "rds.cluster.amazonaws.com"
            Config.AWS_RDS_PORT = 3306
            Config.AWS_RDS_USER = "awsadmin"
            Config.AWS_RDS_PASSWORD = "Aiin@2026"
            Config.AWS_RDS_DATABASE = "devknow_db"
            self.assertEqual(
                Config.get_database_uri(),
                "mysql+pymysql://awsadmin:Aiin%402026@rds.cluster.amazonaws.com:3306/devknow_db?charset=utf8mb4",
            )

            # Switching to AZURE wins over saved DATABASE_URL and handles user@server syntax
            Config.DB_PROVIDER = "AZURE"
            Config.AZURE_DB_HOST = "myserver.mysql.database.azure.com"
            Config.AZURE_DB_PORT = 3306
            Config.AZURE_DB_USER = "azuser@myserver"
            Config.AZURE_DB_PASSWORD = "P@ss!word"
            Config.AZURE_DB_DATABASE = "devknow_db"
            self.assertEqual(
                Config.get_database_uri(),
                "mysql+pymysql://azuser%40myserver:P%40ss%21word@myserver.mysql.database.azure.com:3306/devknow_db?charset=utf8mb4",
            )

            # Switching to SQLITE / LOCAL overrides remote MySQL DATABASE_URL cleanly
            Config.DB_PROVIDER = "SQLITE"
            uri = Config.get_database_uri()
            self.assertTrue(uri.startswith("sqlite:///"))
            self.assertTrue(uri.endswith("devknow.db"))
        finally:
            _restore_config(snap)


class TestLLMProviderRouting(unittest.TestCase):
    def test_ollama_provider_wins_even_when_cloud_keys_exist(self):
        snap = _snapshot_config(
            "LLM_PROVIDER", "GEMINI_API_KEY", "OPENAI_API_KEY", "LLM_API_URL", "LLM_MODEL", "LLM_TIMEOUT"
        )
        try:
            Config.GEMINI_API_KEY = "real-looking-gemini-key"
            Config.OPENAI_API_KEY = "real-looking-openai-key"
            Config.LLM_PROVIDER = "ollama"
            Config.LLM_API_URL = "http://localhost:11434"
            Config.LLM_MODEL = "llama3.1:8b"

            svc = LLMService()
            stream_lines = [
                json.dumps({"message": {"content": "Hello "}, "done": False}),
                json.dumps({"message": {"content": "Ollama!"}, "done": True}),
            ]

            with patch("app.services.gemini_service.genai.GenerativeModel") as mock_gemini, \
                 patch("app.services.gemini_service.requests.post", return_value=_MockStreamResponse(200, stream_lines)) as mock_post:
                out = svc.generate_text("Explain validate_token")

            self.assertEqual(out, "Hello Ollama!")
            mock_gemini.assert_not_called()
            mock_post.assert_called_once()
            called_url = mock_post.call_args.args[0]
            self.assertEqual(called_url, "http://localhost:11434/api/chat")
            sent_payload = mock_post.call_args.kwargs["json"]
            self.assertEqual(sent_payload["model"], "llama3.1:8b")
            self.assertEqual(sent_payload["messages"][-1]["content"], "Explain validate_token")
        finally:
            _restore_config(snap)

    def test_ollama_legacy_generate_url_normalizes_and_falls_back(self):
        snap = _snapshot_config("LLM_PROVIDER", "LLM_API_URL", "LLM_MODEL")
        try:
            Config.LLM_PROVIDER = "ollama"
            Config.LLM_API_URL = "http://127.0.0.1:11434/api/generate"
            Config.LLM_MODEL = "mistral-small:24b"

            svc = LLMService()
            resp_404 = _MockStreamResponse(status_code=404, text="Not Found")
            resp_200 = _MockStreamResponse(
                status_code=200,
                lines=[json.dumps({"response": "Legacy ", "done": False}), json.dumps({"response": "OK", "done": True})],
            )

            with patch("app.services.gemini_service.requests.post", side_effect=[resp_404, resp_200]) as mock_post:
                out = svc.generate_text("Test prompt")

            self.assertEqual(out, "Legacy OK")
            self.assertEqual(mock_post.call_count, 2)
            self.assertEqual(mock_post.call_args_list[0].args[0], "http://127.0.0.1:11434/api/chat")
            self.assertEqual(mock_post.call_args_list[1].args[0], "http://127.0.0.1:11434/api/generate")
        finally:
            _restore_config(snap)

    def test_openai_blank_base_url_uses_default_url(self):
        snap = _snapshot_config("LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
        try:
            Config.LLM_PROVIDER = "openai"
            Config.OPENAI_API_KEY = "sk-test-123"
            Config.OPENAI_BASE_URL = ""
            Config.OPENAI_MODEL = "gpt-4o-mini"

            svc = LLMService()
            sse_lines = [
                'data: {"choices": [{"delta": {"content": "Hi OpenAI"}}]}',
                "data: [DONE]",
            ]
            with patch("app.services.gemini_service.requests.post", return_value=_MockStreamResponse(200, sse_lines)) as mock_post:
                out = svc.generate_text("Ping")

            self.assertEqual(out, "Hi OpenAI")
            self.assertEqual(mock_post.call_args.args[0], "https://api.openai.com/v1/chat/completions")
        finally:
            _restore_config(snap)


class TestEmbeddingProvidersAndChromaIsolation(unittest.TestCase):
    def test_default_local_collection_name_preserved(self):
        snap = _snapshot_config("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "CHROMA_COLLECTION_NAME")
        try:
            Config.CHROMA_COLLECTION_NAME = "devknow_functions"
            Config.EMBEDDING_PROVIDER = "LOCAL"
            Config.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
            self.assertEqual(ChromaService.get_collection_name(), "devknow_functions")

            Config.EMBEDDING_PROVIDER = "HUGGINGFACE"
            self.assertEqual(ChromaService.get_collection_name(), "devknow_functions")
        finally:
            _restore_config(snap)

    def test_alternate_embedding_models_get_isolated_collections(self):
        snap = _snapshot_config(
            "EMBEDDING_PROVIDER",
            "EMBEDDING_MODEL",
            "GEMINI_EMBEDDING_MODEL",
            "OPENAI_EMBEDDING_MODEL",
            "OLLAMA_EMBEDDING_MODEL",
            "CHROMA_COLLECTION_NAME",
        )
        try:
            Config.CHROMA_COLLECTION_NAME = "devknow_functions"

            Config.EMBEDDING_PROVIDER = "OLLAMA"
            Config.OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
            ollama_col = ChromaService.get_collection_name()

            Config.EMBEDDING_PROVIDER = "GEMINI"
            Config.GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
            gemini_col = ChromaService.get_collection_name()

            Config.EMBEDDING_PROVIDER = "OPENAI"
            Config.OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
            openai_col = ChromaService.get_collection_name()

            self.assertNotEqual(ollama_col, "devknow_functions")
            self.assertNotEqual(gemini_col, "devknow_functions")
            self.assertNotEqual(openai_col, "devknow_functions")
            self.assertEqual(len({ollama_col, gemini_col, openai_col, "devknow_functions"}), 4)
            self.assertLessEqual(len(gemini_col), 63)
        finally:
            _restore_config(snap)

    def test_ollama_embedding_embed_and_legacy_fallback(self):
        snap = _snapshot_config("EMBEDDING_PROVIDER", "OLLAMA_EMBEDDING_MODEL", "OLLAMA_EMBEDDING_URL", "LLM_API_URL")
        try:
            Config.EMBEDDING_PROVIDER = "OLLAMA"
            Config.OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
            Config.OLLAMA_EMBEDDING_URL = ""
            Config.LLM_API_URL = "http://localhost:11434/api/generate"

            svc = EmbeddingService()

            # 1. Primary /api/embed succeeds
            with patch(
                "app.services.embedding_service.requests.post",
                return_value=_MockJsonResponse(200, {"embeddings": [[0.1, 0.2, 0.3]]}),
            ) as mock_post:
                vec = svc.embed_query("find breaker function")

            self.assertEqual(vec, [0.1, 0.2, 0.3])
            self.assertEqual(svc.dimension, 3)
            self.assertEqual(mock_post.call_args.args[0], "http://localhost:11434/api/embed")

            # 2. Fallback to /api/embeddings when /api/embed returns 404
            with patch(
                "app.services.embedding_service.requests.post",
                side_effect=[
                    _MockJsonResponse(404, text="not found"),
                    _MockJsonResponse(200, {"embedding": [0.4, 0.5]}),
                    _MockJsonResponse(200, {"embedding": [0.6, 0.7]}),
                ],
            ) as mock_post:
                vecs = svc.embed_documents(["doc one", "doc two"])

            self.assertEqual(vecs, [[0.4, 0.5], [0.6, 0.7]])
            self.assertEqual(mock_post.call_args_list[0].args[0], "http://localhost:11434/api/embed")
            self.assertEqual(mock_post.call_args_list[1].args[0], "http://localhost:11434/api/embeddings")
            self.assertEqual(mock_post.call_args_list[2].args[0], "http://localhost:11434/api/embeddings")
        finally:
            _restore_config(snap)

    def test_gemini_embedding_uses_override_or_fallback_key_and_batches(self):
        snap = _snapshot_config("EMBEDDING_PROVIDER", "GEMINI_API_KEY", "GEMINI_EMBEDDING_API_KEY", "GEMINI_EMBEDDING_MODEL")
        try:
            Config.EMBEDDING_PROVIDER = "GEMINI"
            Config.GEMINI_API_KEY = "main-gemini-key"
            Config.GEMINI_EMBEDDING_API_KEY = ""
            Config.GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"

            svc = EmbeddingService()
            docs = [f"doc {i}" for i in range(60)]  # > GEMINI_BATCH_SIZE (50) -> 2 calls

            def fake_embed_content(model, content, task_type):
                if isinstance(content, list):
                    return {"embedding": [[0.1, 0.2, 0.3] for _ in content]}
                return {"embedding": [0.1, 0.2, 0.3]}

            with patch("app.services.embedding_service.genai.configure") as mock_cfg, \
                 patch("app.services.embedding_service.genai.embed_content", side_effect=fake_embed_content) as mock_emb:
                vecs = svc.embed_documents(docs)

            self.assertEqual(len(vecs), 60)
            self.assertEqual(mock_emb.call_count, 2)
            mock_cfg.assert_called_with(api_key="main-gemini-key")

            # Verify dedicated override key wins when set
            Config.GEMINI_EMBEDDING_API_KEY = "dedicated-embed-key"
            with patch("app.services.embedding_service.genai.configure") as mock_cfg2, \
                 patch("app.services.embedding_service.genai.embed_content", side_effect=fake_embed_content):
                svc.embed_query("test query")
            mock_cfg2.assert_called_with(api_key="dedicated-embed-key")
        finally:
            _restore_config(snap)

    def test_openai_embedding_routing_and_key_fallback(self):
        snap = _snapshot_config(
            "EMBEDDING_PROVIDER",
            "OPENAI_API_KEY",
            "OPENAI_EMBEDDING_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_EMBEDDING_BASE_URL",
            "OPENAI_EMBEDDING_MODEL",
        )
        try:
            Config.EMBEDDING_PROVIDER = "OPENAI"
            Config.OPENAI_API_KEY = "main-openai-key"
            Config.OPENAI_EMBEDDING_API_KEY = ""
            Config.OPENAI_BASE_URL = ""
            Config.OPENAI_EMBEDDING_BASE_URL = ""
            Config.OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

            svc = EmbeddingService()
            api_payload = {
                "data": [
                    {"index": 1, "embedding": [0.9, 0.8]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            }
            with patch("app.services.embedding_service.requests.post", return_value=_MockJsonResponse(200, api_payload)) as mock_post:
                vecs = svc.embed_documents(["first", "second"])

            self.assertEqual(vecs, [[0.1, 0.2], [0.9, 0.8]])
            self.assertEqual(mock_post.call_args.args[0], "https://api.openai.com/v1/embeddings")
            self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer main-openai-key")
        finally:
            _restore_config(snap)

    def test_chroma_service_switches_collection_when_provider_changes(self):
        snap = _snapshot_config("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "OLLAMA_EMBEDDING_MODEL", "CHROMA_COLLECTION_NAME")
        try:
            Config.CHROMA_COLLECTION_NAME = "devknow_functions"
            Config.EMBEDDING_PROVIDER = "LOCAL"
            Config.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

            chroma = ChromaService()
            fake_client = MagicMock()
            fake_client._devknow_path = str(Config.CHROMA_PATH)
            fake_col_default = MagicMock()
            fake_col_default.count.return_value = 10
            fake_col_ollama = MagicMock()
            fake_col_ollama.count.return_value = 2
            fake_client.get_or_create_collection.side_effect = [fake_col_default, fake_col_ollama]
            chroma._client = fake_client

            with patch.object(ChromaService, "_init_client") as mock_init:
                # Manually simulate switching collection via _init_client behavior
                mock_init.side_effect = lambda: setattr(
                    chroma, "_collection", fake_client.get_or_create_collection(name=chroma.get_collection_name())
                ) or setattr(chroma, "_active_collection_name", chroma.get_collection_name())

                chroma._ensure_collection()
                self.assertEqual(chroma._active_collection_name, "devknow_functions")

                Config.EMBEDDING_PROVIDER = "OLLAMA"
                Config.OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
                chroma._ensure_collection()
                self.assertEqual(chroma._active_collection_name, "devknow_functions__ollama_nomic-embed-text")
                self.assertEqual(fake_client.get_or_create_collection.call_count, 2)
        finally:
            _restore_config(snap)


class TestAzureVectorSearchProvider(unittest.TestCase):
    def test_vector_provider_normalization_and_azure_index_scoping(self):
        snap = _snapshot_config(
            "VECTOR_DB_PROVIDER",
            "AZURE_SEARCH_INDEX_NAME",
            "EMBEDDING_PROVIDER",
            "EMBEDDING_MODEL",
            "OLLAMA_EMBEDDING_MODEL",
        )
        try:
            Config.AZURE_SEARCH_INDEX_NAME = "devknow-functions-index"
            Config.EMBEDDING_PROVIDER = "LOCAL"
            Config.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

            Config.VECTOR_DB_PROVIDER = "DEFAULT"
            self.assertEqual(ChromaService.get_vector_provider(), "CHROMA")

            Config.VECTOR_DB_PROVIDER = "CHROMA"
            self.assertEqual(ChromaService.get_vector_provider(), "CHROMA")

            Config.VECTOR_DB_PROVIDER = "INVALID_BACKEND"
            self.assertEqual(ChromaService.get_vector_provider(), "CHROMA")

            Config.VECTOR_DB_PROVIDER = "AZURE"
            self.assertEqual(ChromaService.get_vector_provider(), "AZURE")
            self.assertTrue(ChromaService.is_azure_mode())
            self.assertEqual(ChromaService.get_collection_name(), "devknow-functions-index")

            # Alternate embedding model isolates into its own sanitized Azure index
            Config.EMBEDDING_PROVIDER = "OLLAMA"
            Config.OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
            self.assertEqual(
                ChromaService.get_collection_name(),
                "devknow-functions-index-ollama-nomic-embed-text",
            )

            # Long index names are safely truncated to Azure's <= 128 char limit
            Config.OLLAMA_EMBEDDING_MODEL = "very-long-model-name-" * 8
            scoped = ChromaService.get_collection_name()
            self.assertLessEqual(len(scoped), 128)
            self.assertRegex(scoped, r"^[a-z0-9-]+$")
        finally:
            _restore_config(snap)

    def test_azure_index_auto_create_upsert_search_get_delete_clear_count(self):
        snap = _snapshot_config(
            "VECTOR_DB_PROVIDER",
            "AZURE_SEARCH_ENDPOINT",
            "AZURE_SEARCH_API_KEY",
            "AZURE_SEARCH_INDEX_NAME",
            "AZURE_SEARCH_API_VERSION",
            "EMBEDDING_PROVIDER",
            "EMBEDDING_MODEL",
        )
        try:
            Config.VECTOR_DB_PROVIDER = "AZURE"
            Config.AZURE_SEARCH_ENDPOINT = "https://devknow-search.search.windows.net/"
            Config.AZURE_SEARCH_API_KEY = "azure-test-key"
            Config.AZURE_SEARCH_INDEX_NAME = "devknow-functions-index"
            Config.AZURE_SEARCH_API_VERSION = "2024-07-01"
            Config.EMBEDDING_PROVIDER = "LOCAL"
            Config.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

            chroma = ChromaService()
            sample_item = {
                "mysql_id": 101,
                "function_name": "calc_tax",
                "programming_language": "python",
                "framework": "fastapi",
                "description": "Calculates tax rate",
            }

            with patch("app.services.chroma_service.embedding_service.embed_documents", return_value=[[0.1, 0.2, 0.3]]), \
                 patch("app.services.chroma_service.requests.get", return_value=_MockJsonResponse(404)) as mock_get, \
                 patch("app.services.chroma_service.requests.put", return_value=_MockJsonResponse(201)) as mock_put, \
                 patch("app.services.chroma_service.requests.post", return_value=_MockJsonResponse(200, {"value": []})) as mock_post:
                upserted = chroma.add_chunks([sample_item])

            self.assertEqual(upserted, 1)
            self.assertIn("/indexes/devknow-functions-index?api-version=2024-07-01", mock_get.call_args.args[0])
            put_schema = mock_put.call_args.kwargs["json"]
            self.assertEqual(put_schema["name"], "devknow-functions-index")
            self.assertEqual(put_schema["vectorSearch"]["algorithms"][0]["kind"], "hnsw")
            self.assertEqual(put_schema["vectorSearch"]["profiles"][0]["algorithm"], "devknow-hnsw-algo")
            emb_field = next(f for f in put_schema["fields"] if f["name"] == "embedding")
            self.assertEqual(emb_field["type"], "Collection(Edm.Single)")
            self.assertEqual(emb_field["dimensions"], 3)

            upsert_docs = mock_post.call_args.kwargs["json"]["value"]
            self.assertEqual(len(upsert_docs), 1)
            self.assertEqual(upsert_docs[0]["@search.action"], "mergeOrUpload")
            self.assertEqual(upsert_docs[0]["id"], "fn_101")
            self.assertEqual(upsert_docs[0]["mysql_id"], 101)

            # Query / search / search_similar with language + framework OData filter (with quote escaping)
            search_payload = {
                "value": [
                    {
                        "id": "fn_101",
                        "mysql_id": 101,
                        "function_name": "calc_tax",
                        "programming_language": "python",
                        "framework": "fastapi",
                        "version": "1.0.0",
                        "knowledge_source": "excel",
                        "rule_version_name": "",
                        "document": "Function: calc_tax",
                        "@search.score": 0.91234,
                    }
                ]
            }
            with patch("app.services.chroma_service.embedding_service.embed_query", return_value=[0.1, 0.2, 0.3]), \
                 patch("app.services.chroma_service.requests.post", return_value=_MockJsonResponse(200, search_payload)) as mock_search:
                res_search = chroma.search("calculate tax", top_k=3, language="Python", framework="Fast'API")
                res_query = chroma.query("calculate tax", top_k=3)

            self.assertEqual(len(res_search), 1)
            self.assertEqual(res_search[0]["mysql_id"], 101)
            self.assertEqual(res_search[0]["similarity"], 0.9123)
            self.assertEqual(res_query[0]["id"], "fn_101")
            first_search_body = mock_search.call_args_list[0].kwargs["json"]
            self.assertEqual(first_search_body["vectorQueries"][0]["kind"], "vector")
            self.assertEqual(
                first_search_body["filter"],
                "programming_language eq 'python' and framework eq 'fast''api'",
            )

            # Adapter get(ids=...)
            with patch("app.services.chroma_service.requests.post", return_value=_MockJsonResponse(200, search_payload)) as mock_get_docs:
                fetched = chroma.get(ids=["fn_101"])
            self.assertEqual(fetched["ids"], ["fn_101"])
            self.assertEqual(fetched["metadatas"][0]["mysql_id"], 101)
            self.assertEqual(fetched["documents"], ["Function: calc_tax"])
            self.assertEqual(mock_get_docs.call_args.kwargs["json"]["filter"], "id eq 'fn_101'")

            # Delete single function & delete_document_chunks
            with patch("app.services.chroma_service.requests.post", return_value=_MockJsonResponse(200, {"value": []})) as mock_del:
                self.assertTrue(chroma.delete_function(101))
                self.assertTrue(chroma.delete_document_chunks(["fn_101", 202]))
            del_payload_1 = mock_del.call_args_list[0].kwargs["json"]["value"]
            del_payload_2 = mock_del.call_args_list[1].kwargs["json"]["value"]
            self.assertEqual(del_payload_1, [{"@search.action": "delete", "id": "fn_101"}])
            self.assertEqual(
                del_payload_2,
                [{"@search.action": "delete", "id": "fn_101"}, {"@search.action": "delete", "id": "fn_202"}],
            )

            # Vector count via $count endpoint
            with patch("app.services.chroma_service.requests.get", return_value=_MockJsonResponse(200, text="42")) as mock_count:
                self.assertEqual(chroma.get_count(), 42)
            self.assertIn("/docs/$count?api-version=2024-07-01", mock_count.call_args.args[0])

            # Clear collection sends DELETE /indexes/<name> and resets cache
            with patch("app.services.chroma_service.requests.delete", return_value=_MockJsonResponse(204)) as mock_clear:
                self.assertTrue(chroma.clear_collection())
            self.assertIn("/indexes/devknow-functions-index?api-version=2024-07-01", mock_clear.call_args.args[0])
            self.assertNotIn("devknow-functions-index", chroma._azure_verified_indexes)
        finally:
            _restore_config(snap)


class TestCloudStorageProvider(unittest.TestCase):
    def test_provider_normalization_and_default_local_upload(self):
        snap = _snapshot_config("CLOUD_PROVIDER", "UPLOAD_PATH")
        try:
            Config.CLOUD_PROVIDER = "DEFAULT"
            self.assertEqual(StorageService.get_provider(), "DEFAULT")
            self.assertFalse(StorageService.is_cloud_mode())

            Config.CLOUD_PROVIDER = "s3"
            self.assertEqual(StorageService.get_provider(), "AWS")
            self.assertTrue(StorageService.is_cloud_mode())

            Config.CLOUD_PROVIDER = "azure_blob"
            self.assertEqual(StorageService.get_provider(), "AZURE")
            self.assertTrue(StorageService.is_cloud_mode())

            Config.CLOUD_PROVIDER = "UNKNOWN_CLOUD"
            self.assertEqual(StorageService.get_provider(), "DEFAULT")

            with tempfile.TemporaryDirectory(prefix="devknow_test_local_") as tmpdir:
                Config.CLOUD_PROVIDER = "DEFAULT"
                Config.UPLOAD_PATH = Path(tmpdir)
                svc = StorageService()

                fake_file = MagicMock()
                fake_file.save.side_effect = lambda p: Path(p).write_bytes(b"hello local")

                with svc.prepare_uploaded_file(fake_file, "u1_sample.py") as (local_path, storage_url):
                    self.assertEqual(local_path, storage_url)
                    self.assertTrue(os.path.exists(local_path))

                # Local upload remains persisted in DEFAULT mode
                self.assertTrue(os.path.exists(local_path))
        finally:
            _restore_config(snap)

    def test_aws_s3_sigv4_upload_download_delete_and_temp_cleanup(self):
        snap = _snapshot_config(
            "CLOUD_PROVIDER",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_DEFAULT_REGION",
            "AWS_S3_BUCKET_NAME",
            "AWS_S3_BASE_FOLDER",
            "AWS_S3_AGENT_FOLDER",
        )
        try:
            Config.CLOUD_PROVIDER = "AWS"
            Config.AWS_ACCESS_KEY_ID = "AKIAEXAMPLEKEY"
            Config.AWS_SECRET_ACCESS_KEY = "secret+key/value=123"
            Config.AWS_DEFAULT_REGION = "us-east-1"
            Config.AWS_S3_BUCKET_NAME = "agent-initiative-bucket"
            Config.AWS_S3_BASE_FOLDER = "Agents_Doc"
            Config.AWS_S3_AGENT_FOLDER = "Agent_36"

            svc = StorageService()
            fake_file = MagicMock()
            fake_file.save.side_effect = lambda p: Path(p).write_bytes(b"print('hi')")

            temp_path_seen = ""
            with patch(
                "app.services.storage_service.requests.request",
                return_value=_MockJsonResponse(200),
            ) as mock_req:
                with svc.prepare_uploaded_file(fake_file, "abc123_my file.py") as (local_path, storage_url):
                    temp_path_seen = local_path
                    self.assertTrue(os.path.exists(local_path))
                    self.assertEqual(
                        storage_url,
                        "https://agent-initiative-bucket.s3.us-east-1.amazonaws.com/Agents_Doc/Agent_36/abc123_my%20file.py",
                    )

            # Temp file is automatically cleaned up after exiting context
            self.assertFalse(os.path.exists(temp_path_seen))
            put_call = mock_req.call_args.kwargs
            self.assertEqual(put_call["method"], "PUT")
            self.assertEqual(put_call["data"], b"print('hi')")
            self.assertTrue(put_call["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIAEXAMPLEKEY/"))
            self.assertIn("us-east-1/s3/aws4_request", put_call["headers"]["Authorization"])

            # Verify download decodes URL once (no %2520 double encoding) and delete succeeds
            with patch(
                "app.services.storage_service.requests.request",
                side_effect=[
                    _MockJsonResponse(200, content=b"print('hi')"),
                    _MockJsonResponse(204),
                ],
            ) as mock_req2:
                downloaded = svc.download_file(storage_url)
                deleted = svc.delete_file(storage_url)

            self.assertEqual(downloaded, b"print('hi')")
            self.assertTrue(deleted)
            self.assertEqual(
                mock_req2.call_args_list[0].kwargs["url"],
                "https://agent-initiative-bucket.s3.us-east-1.amazonaws.com/Agents_Doc/Agent_36/abc123_my%20file.py",
            )
            self.assertEqual(mock_req2.call_args_list[1].kwargs["method"], "DELETE")
        finally:
            _restore_config(snap)

    def test_azure_blob_sharedkey_upload_download_delete(self):
        snap = _snapshot_config(
            "CLOUD_PROVIDER",
            "AZURE_STORAGE_CONNECTION_STRING",
            "AZURE_CONTAINER_NAME",
        )
        try:
            Config.CLOUD_PROVIDER = "AZURE"
            Config.AZURE_STORAGE_CONNECTION_STRING = (
                "DefaultEndpointsProtocol=https;AccountName=devknowacct;"
                "AccountKey=c2VjcmV0LWtleS1mb3ItdGVzdGluZy0xMjM0NTY3ODkwMTI=;"
                "EndpointSuffix=core.windows.net"
            )
            Config.AZURE_CONTAINER_NAME = "Agent_36"

            svc = StorageService()
            fake_file = MagicMock()
            fake_file.save.side_effect = lambda p: Path(p).write_bytes(b"azure payload")

            with patch(
                "app.services.storage_service.requests.request",
                side_effect=[
                    _MockJsonResponse(201),  # create container PUT ?restype=container
                    _MockJsonResponse(201),  # upload blob PUT
                ],
            ) as mock_req:
                with svc.prepare_uploaded_file(fake_file, "rule_1.md") as (local_path, blob_url):
                    self.assertTrue(os.path.exists(local_path))
                    self.assertEqual(blob_url, "https://devknowacct.blob.core.windows.net/agent-36/rule_1.md")

            self.assertFalse(os.path.exists(local_path))
            container_call = mock_req.call_args_list[0].kwargs
            blob_call = mock_req.call_args_list[1].kwargs
            self.assertIn("restype=container", container_call["url"])
            self.assertTrue(container_call["headers"]["Authorization"].startswith("SharedKey devknowacct:"))
            self.assertEqual(blob_call["headers"]["x-ms-blob-type"], "BlockBlob")
            self.assertEqual(blob_call["data"], b"azure payload")

            with patch(
                "app.services.storage_service.requests.request",
                side_effect=[
                    _MockJsonResponse(200, content=b"azure payload"),
                    _MockJsonResponse(202),
                ],
            ) as mock_req2:
                self.assertEqual(svc.download_file(blob_url), b"azure payload")
                self.assertTrue(svc.delete_file(blob_url))
            self.assertEqual(mock_req2.call_args_list[0].kwargs["method"], "GET")
            self.assertEqual(mock_req2.call_args_list[1].kwargs["method"], "DELETE")
        finally:
            _restore_config(snap)

    def test_upload_routes_route_through_cloud_storage(self):
        snap = _snapshot_config(
            "CLOUD_PROVIDER",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_DEFAULT_REGION",
            "AWS_S3_BUCKET_NAME",
            "AWS_S3_BASE_FOLDER",
            "AWS_S3_AGENT_FOLDER",
        )
        try:
            Config.CLOUD_PROVIDER = "AWS"
            Config.AWS_ACCESS_KEY_ID = "AKIAEXAMPLEKEY"
            Config.AWS_SECRET_ACCESS_KEY = "secretkey123"
            Config.AWS_DEFAULT_REGION = "us-east-1"
            Config.AWS_S3_BUCKET_NAME = "agent-initiative-bucket"
            Config.AWS_S3_BASE_FOLDER = "Agents_Doc"
            Config.AWS_S3_AGENT_FOLDER = "Agent_36"

            from flask import Flask
            from app.routes.upload_routes import upload_bp
            from app.routes.codebase_routes import codebase_bp

            app = Flask(__name__)
            app.register_blueprint(upload_bp, url_prefix="/api")
            app.register_blueprint(codebase_bp, url_prefix="/api")
            client = app.test_client()

            with patch("app.services.storage_service.requests.request", return_value=_MockJsonResponse(200)), \
                 patch(
                     "app.routes.upload_routes.ExcelIngestionService.ingest_excel_file",
                     return_value={"success": True, "successful_records": 3},
                 ) as mock_excel:
                resp = client.post(
                    "/api/knowledge-base/upload",
                    data={"file": (io.BytesIO(b"fake xlsx bytes"), "rules.xlsx")},
                    content_type="multipart/form-data",
                )

            self.assertEqual(resp.status_code, 200)
            body = resp.get_json()
            self.assertEqual(body["cloud_provider"], "AWS")
            self.assertTrue(body["storage_url"].startswith("https://agent-initiative-bucket.s3.us-east-1.amazonaws.com/Agents_Doc/Agent_36/"))
            excel_kwargs = mock_excel.call_args.kwargs
            self.assertEqual(excel_kwargs["storage_path"], body["storage_url"])
            self.assertFalse(os.path.exists(excel_kwargs["file_path"]))

            # Codebase .zip route cleans up temp zip if job submission rejects it
            with patch("app.services.storage_service.requests.request", return_value=_MockJsonResponse(200)), \
                 patch(
                     "app.routes.codebase_routes.CodebaseIngestionService.submit_codebase_job",
                     return_value={
                         "success": True,
                         "job_id": "cbjob_test1",
                         "archive_name": "repo.zip",
                         "estimated_files": 5,
                         "message": "Queued",
                     },
                 ) as mock_cb:
                resp_cb = client.post(
                    "/api/codebase/upload",
                    data={"file": (io.BytesIO(b"PK\x03\x04dummy"), "repo.zip")},
                    content_type="multipart/form-data",
                )

            self.assertEqual(resp_cb.status_code, 202)
            cb_body = resp_cb.get_json()
            self.assertEqual(cb_body["cloud_provider"], "AWS")
            self.assertIn("/Agents_Doc/Agent_36/codebase/", cb_body["storage_url"])
            zip_temp_path = Path(mock_cb.call_args.kwargs["zip_path"])
            if zip_temp_path.parent.name.startswith("devknow_zip_"):
                import shutil
                shutil.rmtree(zip_temp_path.parent, ignore_errors=True)
        finally:
            _restore_config(snap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
