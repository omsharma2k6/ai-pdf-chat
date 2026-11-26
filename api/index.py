"""
Vercel Serverless Function entrypoint for FastAPI backend.

Exposes the existing singleton FastAPI application instance from backend/app/main.py
through the supported Vercel Python runtime ASGI interface.

Preserves:
- All existing endpoints, routing, and schema contracts.
- Lazy database initialization and session management.
- CORS configuration.
- Zero startup migrations or unneeded startup overhead.
"""

import os
import sys
from pathlib import Path

# Compute absolute paths to project root and backend directory
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"

# Ensure backend directory is in sys.path for internal imports (e.g. app.*, database, config)
backend_path_str = str(BACKEND_DIR)
if backend_path_str not in sys.path:
    sys.path.insert(0, backend_path_str)

# Also ensure project root is on sys.path
root_path_str = str(PROJECT_ROOT)
if root_path_str not in sys.path:
    sys.path.insert(0, root_path_str)

# Import the existing singleton FastAPI app instance from backend
from app.main import app  # noqa: E402

# Vercel Python runtime expects the ASGI app object exposed as 'app'
__all__ = ["app"]
