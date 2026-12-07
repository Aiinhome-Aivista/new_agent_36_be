"""
Centralized Configuration Module for DevKnow.
Loads environment variables from .env, defines system paths,
database connection strings, LLM provider settings, vector database configuration,
and Excel ingestion schema mappings.
"""
import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv

# Base backend directory: <root>/new_agent_36_be/
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file automatically from backend root
env_path = BASE_DIR / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

class Config:
    """
    Application-wide configuration object referenced across routes and services.
    Encapsulates all runtime tunables and storage paths.
    """
    BASE_DIR = BASE_DIR
    APP_NAME = os.getenv("APP_NAME", "DevKnow - Multi-Language Developer Knowledge Assistant")
    APP_ENV = os.getenv("APP_ENV", "development")
    DEBUG = APP_ENV == "development"

    # Server Settings
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 5000))
    API_PREFIX = os.getenv("API_PREFIX", "/api")
    FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")

    # Database Settings (Options: "DEFAULT", "AWS", "AZURE" | also supports "MYSQL", "SQLITE", "LOCAL")
    DB_PROVIDER = (os.getenv("DB_PROVIDER") or "DEFAULT").strip().upper()
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "mysql+pymysql://root:@localhost:3306/devknow_db?charset=utf8mb4"
    ).strip()

    # Local / Default MySQL Settings (used when DATABASE_URL is omitted/empty)
    DB_HOST = (os.getenv("DB_HOST") or "localhost").strip()
    DB_PORT = int(os.getenv("DB_PORT") or 3306)
    DB_USER = (os.getenv("DB_USER") or "root").strip()
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")
    DB_NAME = (os.getenv("DB_NAME") or "devknow_db").strip()

    # AWS RDS MySQL Settings (used when DB_PROVIDER=AWS)
    AWS_RDS_HOST = (os.getenv("AWS_RDS_HOST") or "").strip()
    AWS_RDS_PORT = int(os.getenv("AWS_RDS_PORT") or 3306)
    AWS_RDS_DATABASE = (os.getenv("AWS_RDS_DATABASE") or "devknow_db").strip()
    AWS_RDS_USER = (os.getenv("AWS_RDS_USER") or "").strip()
    AWS_RDS_PASSWORD = os.getenv("AWS_RDS_PASSWORD", "")

    # Azure MySQL Settings (used when DB_PROVIDER=AZURE)
    AZURE_DB_HOST = (os.getenv("AZURE_DB_HOST") or "").strip()
    AZURE_DB_PORT = int(os.getenv("AZURE_DB_PORT") or 3306)
    AZURE_DB_DATABASE = (os.getenv("AZURE_DB_DATABASE") or "devknow_db").strip()
    AZURE_DB_USER = (os.getenv("AZURE_DB_USER") or "").strip()
    AZURE_DB_PASSWORD = os.getenv("AZURE_DB_PASSWORD", "")

    # Cloud & Local File Storage Configuration (Options: DEFAULT, AWS, AZURE)
    CLOUD_PROVIDER = (os.getenv("CLOUD_PROVIDER") or "DEFAULT").strip().upper()
    UPLOAD_PATH = BASE_DIR / (os.getenv("UPLOAD_PATH") or "data/uploads").strip()
    CHROMA_PATH = BASE_DIR / (os.getenv("CHROMA_PATH") or "data/chroma_db").strip()
    LOGS_PATH = BASE_DIR / (os.getenv("LOGS_PATH") or "data/logs").strip()
    LOG_LEVEL = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()
    TREESITTER_LOGS_PATH = LOGS_PATH / "treesitter"
    INGESTION_LOGS_PATH = LOGS_PATH / "ingestion"
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB") or 50)
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # AWS S3 Storage Settings (used when CLOUD_PROVIDER=AWS)
    AWS_ACCESS_KEY_ID = (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    AWS_DEFAULT_REGION = (os.getenv("AWS_DEFAULT_REGION") or "us-east-1").strip()
    AWS_S3_BUCKET_NAME = (os.getenv("AWS_S3_BUCKET_NAME") or "").strip()
    AWS_S3_BASE_FOLDER = (os.getenv("AWS_S3_BASE_FOLDER") or "Agents_Doc").strip()
    AWS_S3_AGENT_FOLDER = (os.getenv("AWS_S3_AGENT_FOLDER") or "Agent_36").strip()

    # Azure Blob Storage Settings (used when CLOUD_PROVIDER=AZURE)
    AZURE_STORAGE_CONNECTION_STRING = (os.getenv("AZURE_STORAGE_CONNECTION_STRING") or "").strip()
    AZURE_CONTAINER_NAME = (os.getenv("AZURE_CONTAINER_NAME") or "agent-36").strip()

    # LLM Provider Configuration
    # Supported options: "gemini" | "openai" | "claude" | "azure_openai" | "ollama" | "custom"
    LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    LLM_MODE = (os.getenv("LLM_MODE") or "STRICT").strip().upper()  # STRICT = low temperature 0.1 for zero-hallucination
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE") or (0.1 if LLM_MODE == "STRICT" else 0.7))
    LLM_TOP_P = float(os.getenv("LLM_TOP_P") or 0.95)
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS") or 8192)

    # 1. Google Gemini Settings
    GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
    GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-flash-lite-latest").strip()

    # 2. OpenAI Settings
    OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
    OPENAI_MODEL = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    OPENAI_BASE_URL = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()

    # 3. Anthropic Claude Settings
    ANTHROPIC_API_KEY = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    ANTHROPIC_MODEL = (os.getenv("ANTHROPIC_MODEL") or "claude-3-5-sonnet-20241022").strip()

    # 4. Azure OpenAI Settings
    AZURE_OPENAI_API_KEY = (os.getenv("AZURE_OPENAI_API_KEY") or "").strip()
    AZURE_OPENAI_ENDPOINT = (os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip()
    AZURE_OPENAI_DEPLOYMENT = (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4o").strip()
    AZURE_OPENAI_API_VERSION = (os.getenv("AZURE_OPENAI_API_VERSION") or "2024-02-01").strip()

    # 5. Local / Ollama / Custom LLM
    LLM_API_URL = (os.getenv("LLM_API_URL") or "http://localhost:11434").strip()
    LLM_MODEL = (os.getenv("LLM_MODEL") or "mistral-small:24b").strip()
    LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT") or 300)

    # Embedding Settings & Modes
    # Options: "LOCAL" / "HUGGINGFACE" (SentenceTransformers on CPU, default)
    #          "GEMINI" (Google Gemini embeddings)
    #          "OPENAI" (OpenAI /v1/embeddings)
    #          "OLLAMA" (Local Ollama /api/embed with /api/embeddings fallback)
    EMBEDDING_PROVIDER = (os.getenv("EMBEDDING_PROVIDER") or "LOCAL").strip().upper()
    EMBEDDING_MODEL = (os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2").strip()
    GEMINI_EMBEDDING_API_KEY = (os.getenv("GEMINI_EMBEDDING_API_KEY") or "").strip()
    GEMINI_EMBEDDING_MODEL = (os.getenv("GEMINI_EMBEDDING_MODEL") or "models/text-embedding-004").strip()
    OPENAI_EMBEDDING_API_KEY = (os.getenv("OPENAI_EMBEDDING_API_KEY") or "").strip()
    OPENAI_EMBEDDING_MODEL = (os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small").strip()
    OPENAI_EMBEDDING_BASE_URL = (os.getenv("OPENAI_EMBEDDING_BASE_URL") or "").strip()
    OLLAMA_EMBEDDING_URL = (os.getenv("OLLAMA_EMBEDDING_URL") or "").strip()
    OLLAMA_EMBEDDING_MODEL = (os.getenv("OLLAMA_EMBEDDING_MODEL") or "nomic-embed-text").strip()

    # Vector Database Configuration (Options: CHROMA, AZURE, DEFAULT)
    VECTOR_DB_PROVIDER = (os.getenv("VECTOR_DB_PROVIDER") or "CHROMA").strip().upper()
    CHROMA_COLLECTION_NAME = (os.getenv("CHROMA_COLLECTION_NAME") or "devknow_functions").strip()

    # Azure AI Search Vector Database Settings (used when VECTOR_DB_PROVIDER=AZURE)
    AZURE_SEARCH_ENDPOINT = (os.getenv("AZURE_SEARCH_ENDPOINT") or "").strip().rstrip("/")
    AZURE_SEARCH_API_KEY = (os.getenv("AZURE_SEARCH_API_KEY") or "").strip()
    AZURE_SEARCH_INDEX_NAME = (os.getenv("AZURE_SEARCH_INDEX_NAME") or "devknow-functions-index").strip()
    AZURE_SEARCH_API_VERSION = (os.getenv("AZURE_SEARCH_API_VERSION") or "2024-07-01").strip()

    # RAG Tuning Parameters
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 5))
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.50))
    CONVERSATION_MEMORY_TURNS = int(os.getenv("CONVERSATION_MEMORY_TURNS", 10))
    AUTO_SAVE_LLM_ANSWERS = os.getenv("AUTO_SAVE_LLM_ANSWERS", "false").lower() == "true"

    # ── Call-Graph Dependency Expansion & Query Reformulation Settings ──────────
    ENABLE_CALL_GRAPH_EXPANSION = os.getenv("ENABLE_CALL_GRAPH_EXPANSION", "true").lower() == "true"
    CALL_GRAPH_MAX_DEPTH = int(os.getenv("CALL_GRAPH_MAX_DEPTH", 2))
    CALL_GRAPH_TOKEN_BUDGET = int(os.getenv("CALL_GRAPH_TOKEN_BUDGET", 1200))
    CALL_GRAPH_STUB_THRESHOLD_LINES = int(os.getenv("CALL_GRAPH_STUB_THRESHOLD_LINES", 50))
    CALL_GRAPH_PROXIMITY_BOOST = os.getenv("CALL_GRAPH_PROXIMITY_BOOST", "true").lower() == "true"
    CALL_GRAPH_MAX_CHILDREN = int(os.getenv("CALL_GRAPH_MAX_CHILDREN", 5))
    ENABLE_QUERY_REFORMULATION = os.getenv("ENABLE_QUERY_REFORMULATION", "true").lower() == "true"

    # ── Hybrid Retrieval & Reciprocal Rank Fusion (RRF) Settings ────────────────
    RRF_K = int(os.getenv("RRF_K", 60))
    RRF_VECTOR_WEIGHT = float(os.getenv("RRF_VECTOR_WEIGHT", 1.0))
    RRF_KEYWORD_WEIGHT = float(os.getenv("RRF_KEYWORD_WEIGHT", 1.25))
    RRF_CANDIDATE_LIMIT = int(os.getenv("RRF_CANDIDATE_LIMIT", 15))
    RRF_CANDIDATE_MULTIPLIER = int(os.getenv("RRF_CANDIDATE_MULTIPLIER", 3))

    # Keyword Channel Scoring Weights
    RRF_KEYWORD_EXACT_FN_SCORE = float(os.getenv("RRF_KEYWORD_EXACT_FN_SCORE", 10.0))
    RRF_KEYWORD_PARTIAL_FN_SCORE = float(os.getenv("RRF_KEYWORD_PARTIAL_FN_SCORE", 5.0))
    RRF_KEYWORD_CLASS_SCORE = float(os.getenv("RRF_KEYWORD_CLASS_SCORE", 8.0))
    RRF_KEYWORD_HEADER_SCORE = float(os.getenv("RRF_KEYWORD_HEADER_SCORE", 3.0))

    # RAG Grounding Attribution Bounds (Min/Max % split for KB hits)
    RAG_KB_RATIO_MIN = int(os.getenv("RAG_KB_RATIO_MIN", 65))
    RAG_KB_RATIO_MAX = int(os.getenv("RAG_KB_RATIO_MAX", 95))

    # Code Ingestion & Blueprint Settings
    FILE_SUMMARY_PREFIX = os.getenv("FILE_SUMMARY_PREFIX", "FileSummary_")
    DEFAULT_INITIAL_VERSION = os.getenv("DEFAULT_INITIAL_VERSION", "1.0.0")
    CODEBASE_MAX_FILE_SIZE_KB = int(os.getenv("CODEBASE_MAX_FILE_SIZE_KB", 500))
    SEMANTIC_BATCH_SIZE = int(os.getenv("SEMANTIC_BATCH_SIZE", 8))

    # Ingestion Exclusions (Configurable via comma-separated string in .env)
    CODEBASE_SKIP_DIRS = [
        d.strip() for d in os.getenv(
            "CODEBASE_SKIP_DIRS",
            "__pycache__,node_modules,.git,.hg,.svn,bin,obj,dist,build,.venv,venv,env,.tox,.mypy_cache,.pytest_cache,coverage,.idea,.vscode,migrations,__MACOSX"
        ).split(",") if d.strip()
    ]
    CODEBASE_SKIP_FILENAME_PATTERNS = [
        p.strip() for p in os.getenv(
            "CODEBASE_SKIP_FILENAME_PATTERNS",
            "test_,_test,.test.,.spec.,.min.,.bundle.,setup.cfg,pyproject.toml,package-lock.json,yarn.lock,requirements.txt,Pipfile,Pipfile.lock,.env"
        ).split(",") if p.strip()
    ]

    # Default Excel Column Mapping (matches company runbook spreadsheet columns; optional COL_* env overrides)
    EXCEL_COLUMNS = {
        "rule_version_name": (os.getenv("COL_RULE_NAME") or "RuleVersionName").strip(),
        "rule_version_description": (os.getenv("COL_RULE_DESC") or "RuleVersionDescription").strip(),
        "script_header": (os.getenv("COL_SCRIPT_HEADER") or "Rule Version Script Header/Name").strip(),
        "script_body": (os.getenv("COL_SCRIPT_BODY") or "Rule Version Script Body").strip(),
        "language": (os.getenv("COL_LANGUAGE") or "Programming Language").strip(),
        "framework": (os.getenv("COL_FRAMEWORK") or "Framework").strip(),
        "version": (os.getenv("COL_VERSION") or "Version").strip(),
        "class_name": (os.getenv("COL_CLASS") or "Class Name").strip(),
        "namespace": (os.getenv("COL_NAMESPACE") or "Namespace").strip(),
        "description": (os.getenv("COL_DESCRIPTION") or "Description").strip(),
        "metadata": (os.getenv("COL_METADATA") or "Additional Metadata").strip(),
    }

    @classmethod
    def get_gemini_embedding_api_key(cls) -> str:
        """Returns dedicated GEMINI_EMBEDDING_API_KEY if set, else falls back to GEMINI_API_KEY."""
        return (cls.GEMINI_EMBEDDING_API_KEY or cls.GEMINI_API_KEY or "").strip()

    @classmethod
    def get_openai_embedding_api_key(cls) -> str:
        """Returns dedicated OPENAI_EMBEDDING_API_KEY if set, else falls back to OPENAI_API_KEY."""
        return (cls.OPENAI_EMBEDDING_API_KEY or cls.OPENAI_API_KEY or "").strip()

    @classmethod
    def get_openai_embedding_base_url(cls) -> str:
        """Returns OpenAI embedding base URL, falling back to OPENAI_BASE_URL or default OpenAI API."""
        return (cls.OPENAI_EMBEDDING_BASE_URL or cls.OPENAI_BASE_URL or "https://api.openai.com/v1").strip().rstrip("/")

    @classmethod
    def get_ollama_base_url(cls, raw_url: str = "") -> str:
        """
        Normalizes an Ollama / local LLM endpoint URL to its clean base origin
        (stripping /api/generate, /api/chat, /api/embed, /api/embeddings).
        """
        candidate = (raw_url or cls.LLM_API_URL or "http://localhost:11434").strip().rstrip("/")
        for suffix in ("/api/generate", "/api/chat", "/api/embeddings", "/api/embed"):
            if candidate.endswith(suffix):
                candidate = candidate[: -len(suffix)].rstrip("/")
                break
        return candidate or "http://localhost:11434"

    @staticmethod
    def _build_mysql_uri(user: str, password: str, host: str, port: int, database: str) -> str:
        safe_user = quote_plus((user or "root").strip())
        safe_pass = f":{quote_plus(password)}" if password else ""
        safe_host = (host or "localhost").strip()
        safe_port = int(port or 3306)
        safe_db = (database or "devknow_db").strip()
        return f"mysql+pymysql://{safe_user}{safe_pass}@{safe_host}:{safe_port}/{safe_db}?charset=utf8mb4"

    @classmethod
    def get_database_uri(cls) -> str:
        """
        Constructs and normalizes the SQLAlchemy Database URI checking DB_PROVIDER first.
        - `AWS`: uses AWS_RDS_* settings when AWS_RDS_HOST is set (else falls back to DATABASE_URL).
        - `AZURE`: uses AZURE_DB_* settings when AZURE_DB_HOST is set (else falls back to DATABASE_URL).
        - `SQLITE` / `LOCAL`: resolves directly to local SQLite storage (`data/devknow.db`).
        - `DEFAULT` / `MYSQL`: uses `DATABASE_URL` when set, else builds MySQL URI from DB_* fields.

        Returns:
            str: Connection URI string for SQLAlchemy engine creation.
        """
        provider = (cls.DB_PROVIDER or "DEFAULT").strip().upper()

        if provider == "AWS" and cls.AWS_RDS_HOST:
            return cls._build_mysql_uri(
                user=cls.AWS_RDS_USER,
                password=cls.AWS_RDS_PASSWORD,
                host=cls.AWS_RDS_HOST,
                port=cls.AWS_RDS_PORT,
                database=cls.AWS_RDS_DATABASE,
            )

        if provider == "AZURE" and cls.AZURE_DB_HOST:
            return cls._build_mysql_uri(
                user=cls.AZURE_DB_USER,
                password=cls.AZURE_DB_PASSWORD,
                host=cls.AZURE_DB_HOST,
                port=cls.AZURE_DB_PORT,
                database=cls.AZURE_DB_DATABASE,
            )

        if provider in ("SQLITE", "LOCAL"):
            if cls.DATABASE_URL and cls.DATABASE_URL.startswith("sqlite:///"):
                return cls.DATABASE_URL
            sqlite_dir = cls.BASE_DIR / "data"
            sqlite_dir.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{sqlite_dir / 'devknow.db'}"

        if cls.DATABASE_URL:
            if cls.DATABASE_URL.startswith("mysql://"):
                return cls.DATABASE_URL.replace("mysql://", "mysql+pymysql://", 1)
            return cls.DATABASE_URL

        if provider in ("DEFAULT", "MYSQL", "AWS", "AZURE"):
            return cls._build_mysql_uri(
                user=cls.DB_USER,
                password=cls.DB_PASSWORD,
                host=cls.DB_HOST,
                port=cls.DB_PORT,
                database=cls.DB_NAME,
            )

        # Fallback to local SQLite database in data directory
        sqlite_dir = cls.BASE_DIR / "data"
        sqlite_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{sqlite_dir / 'devknow.db'}"

    @classmethod
    def ensure_directories(cls) -> None:
        """Ensures all required data, vector store, and logging directories exist on disk."""
        cls.UPLOAD_PATH.mkdir(parents=True, exist_ok=True)
        cls.CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        cls.LOGS_PATH.mkdir(parents=True, exist_ok=True)
        cls.TREESITTER_LOGS_PATH.mkdir(parents=True, exist_ok=True)
        cls.INGESTION_LOGS_PATH.mkdir(parents=True, exist_ok=True)


