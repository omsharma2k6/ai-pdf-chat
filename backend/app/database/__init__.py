"""
Database package for PostgreSQL integration and document management (Module 8).
"""

from app.database.m8_database import (
    Base,
    get_database_url,
    get_db_session,
    get_engine,
    mask_database_url,
    reset_engine,
)
from app.database.m8_dependencies import get_db
from app.database.m8_models import Document, DocumentStatus

__all__ = [
    "Base",
    "Document",
    "DocumentStatus",
    "get_database_url",
    "get_db",
    "get_db_session",
    "get_engine",
    "mask_database_url",
    "reset_engine",
]

