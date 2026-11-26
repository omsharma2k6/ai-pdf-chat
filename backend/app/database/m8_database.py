"""
Database engine, session management, and configuration for Module 8.

Supports PostgreSQL via psycopg 3 driver with connection pooling and health checks.
Allows isolated SQLite database engines during unit and acceptance tests.
Never exposes credentials in logs, exceptions, or API responses.
"""

import os
import re
import logging
import urllib.parse
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import NullPool

try:
    from app.config import (
        BACKEND_DIR,
        get_database_url as config_get_db_url,
        get_database_pool_mode,
    )
except ImportError:
    from config import (
        BACKEND_DIR,
        get_database_url as config_get_db_url,
        get_database_pool_mode,
    )

logger = logging.getLogger("app.database")

Base = declarative_base()

_engine: Engine | None = None
_sessionmaker: sessionmaker | None = None
_engine_mode: str | None = None


def mask_database_url(url: str | None) -> str:
    """
    Safely mask credentials in a database URL for logging and error reporting.
    Never prints or reveals cleartext passwords.
    """
    if not url:
        return "<not-configured>"
    return re.sub(r":([^:@]+)@", r":***@", url)


def ensure_ssl_mode(url: str | None, sslmode: str = "require") -> str | None:
    """
    Ensure SSL is configured for remote PostgreSQL connections without duplicate parameters.
    Does not modify SQLite or local connections (localhost, 127.0.0.1, ::1).
    Preserves existing sslmode or ssl parameters if already specified.
    """
    if not url:
        return url
    if url.startswith("sqlite"):
        return url

    try:
        parts = urllib.parse.urlsplit(url)
        hostname = (parts.hostname or "").lower()
        # Local development databases do not require SSL
        if hostname in ("localhost", "127.0.0.1", "::1", ""):
            return url

        # Check existing query parameters
        query_dict = urllib.parse.parse_qs(parts.query)
        if "sslmode" in query_dict or "ssl" in query_dict:
            return url

        # Safely append sslmode
        new_query = f"{parts.query}&sslmode={sslmode}" if parts.query else f"sslmode={sslmode}"
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))
    except Exception:
        return url


def get_database_url() -> str | None:
    """
    Retrieve DATABASE_URL from environment variables via centralized config.
    Returns None if not configured.
    """
    return config_get_db_url()


def get_engine(
    database_url: str | None = None,
    echo: bool = False,
    pool_mode: str | None = None,
) -> Engine:
    """
    Get or create SQLAlchemy Engine.
    Supports dual connection pooling modes:
    - 'queue' (default): Connection pool with pre-ping checks for local dev / persistent servers.
    - 'nullpool': Ephemeral connections with NullPool for serverless / Vercel executions.
    Configures check_same_thread=False for SQLite instances.
    """
    global _engine, _sessionmaker, _engine_mode

    target_url = database_url or get_database_url()
    if not target_url:
        is_prod = (
            os.getenv("ENVIRONMENT", "").lower() == "production"
            or os.getenv("APP_ENV", "").lower() == "production"
        )
        if is_prod:
            raise ValueError(
                "DATABASE_URL is not configured in production environment. "
                "Please configure DATABASE_URL in backend/.env to connect to PostgreSQL."
            )
        dev_db_dir = BACKEND_DIR / "storage"
        dev_db_dir.mkdir(parents=True, exist_ok=True)
        dev_db_path = dev_db_dir / "documents.db"
        target_url = f"sqlite:///{dev_db_path.as_posix()}"
        logger.warning(
            "DATABASE_URL not configured. Running in local development/test mode with SQLite at %s",
            dev_db_path,
        )

    is_sqlite = target_url.startswith("sqlite")

    # Safely apply SSL for remote PostgreSQL instances if not already configured
    if not is_sqlite:
        target_url = ensure_ssl_mode(target_url)

    # Determine desired connection pooling mode
    active_pool_mode = (pool_mode or get_database_pool_mode()).lower()

    # Return existing engine if URL and pool mode match
    if _engine is not None and str(_engine.url) == target_url and _engine_mode == active_pool_mode:
        return _engine

    masked = mask_database_url(target_url)
    logger.info("Initializing database engine with URL: %s (pool_mode=%s)", masked, active_pool_mode)

    if is_sqlite:
        _engine = create_engine(
            target_url,
            echo=echo,
            connect_args={"check_same_thread": False},
        )
        # In SQLite dev/test mode, ensure tables exist
        Base.metadata.create_all(bind=_engine)
        _engine_mode = "sqlite"
    elif active_pool_mode in ("nullpool", "serverless"):
        _engine = create_engine(
            target_url,
            echo=echo,
            poolclass=NullPool,
        )
        _engine_mode = "nullpool"
    else:
        _engine = create_engine(
            target_url,
            echo=echo,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
        )
        _engine_mode = "queue"

    _sessionmaker = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    return _engine


def reset_engine() -> None:
    """
    Dispose and clear existing engine and sessionmaker.
    Used during testing when switching test databases.
    """
    global _engine, _sessionmaker, _engine_mode
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            pass
        _engine = None
        _sessionmaker = None
        _engine_mode = None


def get_sessionmaker(engine: Engine | None = None) -> sessionmaker:
    """Get or create configured sessionmaker factory."""
    global _sessionmaker
    if engine is not None:
        return sessionmaker(autocommit=False, autoflush=False, bind=engine)
    if _sessionmaker is None:
        eng = get_engine()
        _sessionmaker = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    return _sessionmaker


# Alias for backward and forward compatibility
get_session_factory = get_sessionmaker



def get_db_session(engine: Engine | None = None) -> Session:
    """Instantiate and return a new database Session."""
    sm = get_sessionmaker(engine)
    return sm()
