import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR

# Absolute path to backend/.env derived strictly from this file's location
ENV_FILE = BACKEND_DIR / ".env"


def load_environment(override: bool = False) -> None:
    """
    Load environment variables from backend/.env using an absolute path
    derived from config.py's location, independent of the current working directory.
    Never reads from .env.example or fallback directories.
    """
    if ENV_FILE.is_file():
        load_dotenv(dotenv_path=ENV_FILE, override=override)


# Initial load when config module is imported
load_environment()

APP_TITLE = "AI PDF Chat"
APP_DESCRIPTION = "Ask questions about your PDF documents."
APP_VERSION = "0.4.0"

def get_allowed_origins() -> list[str]:
    """
    Retrieve configured CORS allowed origins.
    Preserves default local development origins (http://localhost:5173, http://127.0.0.1:5173)
    and merges any comma-separated origins configured via ALLOWED_ORIGINS or CORS_ORIGINS.
    """
    load_environment()
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    raw = os.getenv("ALLOWED_ORIGINS") or os.getenv("CORS_ORIGINS") or ""
    if raw.strip():
        for o in raw.split(","):
            clean = o.strip()
            if clean and clean not in origins:
                origins.append(clean)
    return origins


# Allowed origins for CORS (React + Vite development server + production origins)
ALLOWED_ORIGINS = get_allowed_origins()

# Directory for storing uploaded PDFs
PDF_STORAGE_DIR = BASE_DIR / "storage" / "pdfs"
PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Database Configuration (Module 8)
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()


def get_database_url() -> str | None:
    """
    Retrieve DATABASE_URL from backend/.env.
    Ensures load_environment(override=True) executes before evaluating.
    Returns None if missing or empty.
    Never prints, logs, or exposes the database credentials.
    """
    load_environment(override=True)
    raw_url = os.getenv("DATABASE_URL", "").strip()
    return raw_url if raw_url else None


# Database Connection Pool Mode (Module 10.2)
DATABASE_POOL_MODE = os.getenv("DATABASE_POOL_MODE", "queue").strip().lower()


def get_database_pool_mode() -> str:
    """
    Retrieve configured database connection pool mode ('queue' or 'nullpool').
    Defaults to 'queue' for persistent servers / local dev.
    Returns 'nullpool' if DATABASE_POOL_MODE is 'nullpool' or 'serverless'.
    """
    load_environment(override=True)
    mode = os.getenv("DATABASE_POOL_MODE", "queue").strip().lower()
    if mode in ("nullpool", "serverless"):
        return "nullpool"
    return "queue"


# Qdrant Vector Storage Configuration (Dual-Mode: Local Embedded & Qdrant Cloud)
QDRANT_STORAGE_DIR = Path(
    os.getenv("QDRANT_STORAGE_DIR", str(BACKEND_DIR / "storage" / "qdrant"))
).resolve()
QDRANT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "pdf_chunks")
DEFAULT_VECTOR_SIZE = int(os.getenv("QDRANT_VECTOR_SIZE", "3072"))

# Qdrant Cloud Settings (Module 10.2)
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_TIMEOUT_SECONDS = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "20.0"))


def get_qdrant_cloud_config() -> tuple[str | None, str | None]:
    """
    Retrieve Qdrant Cloud configuration (url, api_key).
    Returns (None, None) if both are absent (indicating local embedded mode).
    Raises ValueError if only one is configured (incomplete cloud config).
    Returns (clean_url, clean_api_key) if both are valid.
    Never logs or exposes the API key.
    """
    load_environment(override=True)
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if not url and not api_key:
        return None, None

    if bool(url) != bool(api_key):
        missing = "QDRANT_API_KEY" if url else "QDRANT_URL"
        present = "QDRANT_URL" if url else "QDRANT_API_KEY"
        raise ValueError(
            f"Incomplete Qdrant Cloud configuration: {present} is set but {missing} is missing. "
            f"Both QDRANT_URL and QDRANT_API_KEY are required for cloud mode."
        )

    clean_url = url.rstrip("/")
    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        raise ValueError(
            f"Invalid QDRANT_URL '{clean_url}'. URL must begin with 'http://' or 'https://'."
        )

    return clean_url, api_key


def is_qdrant_cloud_configured() -> bool:
    """Check if Qdrant Cloud is configured."""
    url, key = get_qdrant_cloud_config()
    return url is not None and key is not None


def mask_qdrant_api_key(api_key: str | None) -> str:
    """Safely mask Qdrant API key for logging."""
    if not api_key:
        return "<none>"
    if len(api_key) <= 8:
        return "***"
    return f"{api_key[:4]}***{api_key[-4:]}"

# Embedding Configuration
EMBEDDING_MODEL = "gemini-embedding-001"



def get_google_api_key() -> str:
    """
    Retrieve GOOGLE_API_KEY from environment.
    Ensures load_dotenv() executes before os.getenv("GOOGLE_API_KEY") is evaluated.
    Raises ValueError with a clear actionable message if missing or empty.
    Never prints, logs, or exposes the actual key value.
    """
    # Ensure load_dotenv() executes before evaluating os.getenv("GOOGLE_API_KEY")
    load_environment(override=True)
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Please set GOOGLE_API_KEY in backend/.env "
            "to generate embeddings via Google Gemini API."
        )
    return key


# LLM Provider Configuration (Module 6.5)
DEFAULT_LLM_PROVIDER = "mistral"
SUPPORTED_LLM_PROVIDERS = ("mistral", "groq")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()


def get_llm_provider() -> str:
    """
    Retrieve configured LLM provider ("mistral" or "groq").
    Defaults to "mistral" to preserve backwards compatibility.
    """
    load_environment(override=True)
    val = os.getenv("LLM_PROVIDER", "")
    provider = val.strip().lower() if val and val.strip() else DEFAULT_LLM_PROVIDER
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported providers are: {', '.join(SUPPORTED_LLM_PROVIDERS)}."
        )
    return provider


# Mistral LLM Configuration
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
MISTRAL_TIMEOUT_SECONDS = float(os.getenv("MISTRAL_TIMEOUT_SECONDS", "30.0"))
MISTRAL_MAX_RETRIES = int(os.getenv("MISTRAL_MAX_RETRIES", "2"))


def get_mistral_api_key() -> str:
    """
    Retrieve MISTRAL_API_KEY from environment.
    Ensures load_environment(override=True) executes before os.getenv("MISTRAL_API_KEY") is evaluated.
    Raises ValueError with a clear actionable message if missing or empty.
    Never prints, logs, or exposes the actual key value.
    """
    load_environment(override=True)
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "MISTRAL_API_KEY is not configured. Please set MISTRAL_API_KEY in backend/.env "
            "to generate text via Mistral Small LLM."
        )
    return key


# Groq LLM Configuration (Module 6.5)
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30.0"))
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "2"))
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))


def get_groq_api_key() -> str:
    """
    Retrieve GROQ_API_KEY from environment.
    Ensures load_environment(override=True) executes before evaluating os.getenv("GROQ_API_KEY").
    Raises ValueError with a clear actionable message if missing or empty.
    Never prints, logs, or exposes the actual key value.
    """
    load_environment(override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "GROQ_API_KEY is not configured. Please set GROQ_API_KEY in backend/.env "
            "to generate text via Groq."
        )
    return key


# Module 9: Multi-Document RAG Configuration
MIN_MULTI_DOC_COUNT = 1
MAX_MULTI_DOC_COUNT = 10
MIN_TOP_K = 1
MAX_TOP_K = 20
DEFAULT_TOP_K = 5
MAX_CONTEXT_CHARACTERS = 12000

# Module 10.3: Vercel Blob PDF Storage Configuration (Dual-Mode)
DEFAULT_PDF_STORAGE_MODE = "local"
SUPPORTED_PDF_STORAGE_MODES = ("local", "vercel_blob")

PDF_STORAGE_MODE = os.getenv("PDF_STORAGE_MODE", DEFAULT_PDF_STORAGE_MODE).strip().lower()
BLOB_READ_WRITE_TOKEN = os.getenv("BLOB_READ_WRITE_TOKEN", "").strip()


def get_pdf_storage_mode() -> str:
    """
    Retrieve configured PDF storage mode ('local' or 'vercel_blob').
    Defaults to 'local' for backward compatibility.
    Raises ValueError if an unsupported mode is provided or if 'vercel_blob' is set
    without a valid BLOB_READ_WRITE_TOKEN.
    """
    raw_mode = os.getenv("PDF_STORAGE_MODE", "").strip().lower()
    if not raw_mode:
        load_environment()
        raw_mode = os.getenv("PDF_STORAGE_MODE", DEFAULT_PDF_STORAGE_MODE).strip().lower()
    mode = raw_mode if raw_mode else DEFAULT_PDF_STORAGE_MODE

    if mode not in SUPPORTED_PDF_STORAGE_MODES:
        raise ValueError(
            f"Unsupported PDF_STORAGE_MODE '{mode}'. Supported modes are: {', '.join(SUPPORTED_PDF_STORAGE_MODES)}."
        )

    if mode == "vercel_blob":
        token = get_blob_token()
        if not token:
            raise ValueError(
                "PDF_STORAGE_MODE is set to 'vercel_blob' but BLOB_READ_WRITE_TOKEN is missing or empty. "
                "Please configure BLOB_READ_WRITE_TOKEN in backend/.env to use Vercel Blob storage."
            )

    return mode


def get_blob_token() -> str | None:
    """
    Retrieve BLOB_READ_WRITE_TOKEN from backend/.env.
    Returns None if missing or empty.
    Never prints, logs, or exposes the token value.
    """
    token = os.getenv("BLOB_READ_WRITE_TOKEN", "").strip()
    if not token:
        load_environment()
        token = os.getenv("BLOB_READ_WRITE_TOKEN", "").strip()
    return token if token else None



def mask_blob_token(token: str | None) -> str:
    """Safely mask Vercel Blob read-write token for logging and diagnostics."""
    if not token:
        return "<none>"
    if len(token) <= 12:
        return "***"
    return f"{token[:8]}***{token[-4:]}"



