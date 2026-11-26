"""
SQLAlchemy ORM models for Module 8 Document Management.
"""

from datetime import datetime, timezone
import enum
from typing import Any

from sqlalchemy import Column, DateTime, Index, Integer, String, Text
try:
    from app.database.m8_database import Base
except ImportError:
    from database.m8_database import Base


class DocumentStatus(str, enum.Enum):
    """
    Standardized document processing lifecycle statuses:
    uploaded -> extracted -> indexing -> indexed
    failure state: failed
    """
    UPLOADED = "uploaded"
    EXTRACTED = "extracted"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


def get_utc_now() -> datetime:
    """Return current timestamp in UTC timezone."""
    return datetime.now(timezone.utc)


class Document(Base):
    """
    PostgreSQL documents table tracking structured metadata and lifecycle status.
    Uses stable SHA-256 content-based ID ('doc_<hash>') generated during PDF upload.
    """
    __tablename__ = "documents"

    id = Column(String(128), primary_key=True, index=True)
    filename = Column(String(512), nullable=False)
    file_path = Column(String(1024), nullable=False)
    file_size = Column(Integer, nullable=True)
    page_count = Column(Integer, nullable=True)
    content_hash = Column(String(128), nullable=True)
    status = Column(String(32), nullable=False, default=DocumentStatus.UPLOADED.value)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=get_utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=get_utc_now, onupdate=get_utc_now)
    indexed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_created_at", "created_at"),
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert ORM model to dictionary representation."""
        return {
            "id": self.id,
            "filename": self.filename,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "content_hash": self.content_hash,
            "status": self.status,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "indexed_at": self.indexed_at.isoformat() if self.indexed_at else None,
        }
