"""
FastAPI dependency injection for database sessions (Module 8).
"""

from typing import Generator
import logging
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

try:
    from app.database.m8_database import get_db_session
except ImportError:
    from database.m8_database import get_db_session

logger = logging.getLogger("app.database.dependencies")


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding an isolated SQLAlchemy database session per request.
    Closes the session after request completion.
    Gracefully handles missing database configuration or connection errors.
    """
    try:
        session = get_db_session()
    except ValueError as err:
        logger.error("Database configuration error: %s", str(err))
        raise HTTPException(
            status_code=503,
            detail="Database service is not configured. DATABASE_URL is missing.",
        )
    except Exception as exc:
        logger.error("Failed to initialize database session: %s", str(exc))
        raise HTTPException(
            status_code=503,
            detail="Database connection error.",
        )

    try:
        yield session
    except SQLAlchemyError as db_err:
        session.rollback()
        logger.error("Database error during request: %s", type(db_err).__name__)
        raise
    finally:
        session.close()
