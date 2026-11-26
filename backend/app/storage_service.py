"""
Module 10.3: Storage Service Abstraction.
Supports dual-mode PDF storage:
1. Local filesystem storage (backend/storage/pdfs/) for local development and offline testing.
2. Vercel Blob cloud storage for serverless and production deployments.

Enforces:
- SSRF protection against private network probing and AWS metadata service (169.254.169.254).
- Safe bounded streaming downloads (max 50 MB) with timeouts.
- Zero local file writing when running in cloud storage mode.
- Complete credential isolation (never logs tokens).
"""

import base64
import gc
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import socket
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

try:
    from app.config import (
        PDF_STORAGE_DIR,
        get_blob_token,
        get_pdf_storage_mode,
        mask_blob_token,
    )
except ImportError:
    from config import (
        PDF_STORAGE_DIR,
        get_blob_token,
        get_pdf_storage_mode,
        mask_blob_token,
    )

logger = logging.getLogger("app.storage_service")

# Storage limits
MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
DOWNLOAD_TIMEOUT_SECONDS = 30.0

# Trusted Vercel Blob host pattern
TRUSTED_BLOB_HOST_REGEX = re.compile(
    r"^([a-zA-Z0-9-]+\.)?blob\.vercel-storage\.com$",
    re.IGNORECASE,
)



def is_ip_private_or_reserved(ip_str: str) -> bool:
    """
    Check if an IP address is private, loopback, link-local, multicast, or reserved.
    Prevents Server-Side Request Forgery (SSRF) against internal services (e.g. 169.254.169.254).
    """
    try:
        ip = ipaddress.ip_address(ip_str)
        return (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def is_safe_blob_url(url: str, custom_allowed_hosts: list[str] | None = None) -> bool:
    """
    Validate that a given blob URL is safe to fetch from:
    1. Scheme must be HTTPS.
    2. Hostname must be non-empty and not localhost/loopback.
    3. Hostname cannot be a private, loopback, or link-local IP (e.g. 169.254.169.254).
    4. Hostname must match trusted Vercel Blob domain pattern (*.blob.vercel-storage.com) or custom_allowed_hosts.
    5. Resolves hostname to verify target IP is not private (prevent DNS rebinding).
    """
    if not url or not isinstance(url, str):
        return False

    clean_url = url.strip()
    try:
        parts = urllib.parse.urlsplit(clean_url)
    except Exception:
        return False

    if parts.scheme.lower() != "https":
        return False

    hostname = (parts.hostname or "").lower().strip()
    if not hostname:
        return False

    # Block localhost explicitly
    if hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return False

    # Check if hostname itself is an IP literal
    if is_ip_private_or_reserved(hostname):
        return False

    # Allow custom hosts for automated testing / mocking if explicitly passed or via env
    test_host = os.getenv("TEST_ALLOWED_BLOB_HOST", "").strip().lower()
    allowed_hosts = list(custom_allowed_hosts or [])
    if test_host:
        allowed_hosts.append(test_host)

    is_custom_allowed = any(hostname == h or hostname.endswith(h) for h in allowed_hosts)
    is_trusted_host = is_custom_allowed or bool(TRUSTED_BLOB_HOST_REGEX.match(hostname))

    if not is_trusted_host:
        return False

    # Check resolved IP address to prevent DNS rebinding to internal addresses
    # (Skip DNS resolution if running offline tests with mock test hosts)
    if not is_custom_allowed:
        try:
            resolved_ip = socket.gethostbyname(hostname)
            if is_ip_private_or_reserved(resolved_ip):
                return False
        except socket.gaierror:
            return False

    return True


def generate_client_upload_token(
    pathname: str,
    allowed_content_types: list[str] | None = None,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
    valid_duration_seconds: int = 3600,
    client_payload: str | None = None,
    multipart: bool = False,
) -> str:
    """
    Generate an official Vercel Blob client upload token matching @vercel/blob/client.
    Formula:
      payload = base64(json({ pathname, validUntil, ... }))
      sig = hmac_sha256_hex(payload, BLOB_READ_WRITE_TOKEN)
      raw = "${sig}.${payload}"
      clientToken = "vercel_blob_client_${storeId}_${base64(raw)}"
    """
    token = get_blob_token()
    if not token:
        raise ValueError("BLOB_READ_WRITE_TOKEN is not configured.")

    parts = token.split("_")
    store_id = parts[3] if len(parts) >= 4 else "default"

    clean_pathname = os.path.basename(pathname.strip())
    valid_until = int((time.time() + valid_duration_seconds) * 1000)

    payload_dict: dict[str, Any] = {
        "pathname": clean_pathname,
        "validUntil": valid_until,
    }
    if allowed_content_types:
        payload_dict["allowedContentTypes"] = allowed_content_types
    if max_size_bytes:
        payload_dict["maximumSizeInBytes"] = max_size_bytes
    if client_payload is not None:
        payload_dict["clientPayload"] = client_payload
    if multipart:
        payload_dict["multipart"] = True

    payload_json = json.dumps(payload_dict, separators=(",", ":"))
    payload_b64 = base64.b64encode(payload_json.encode("utf-8")).decode("utf-8")

    sig_hex = hmac.new(
        token.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    raw_token = f"{sig_hex}.{payload_b64}"
    outer_b64 = base64.b64encode(raw_token.encode("utf-8")).decode("utf-8")

    return f"vercel_blob_client_{store_id}_{outer_b64}"



class StorageService:
    """
    Dual-mode PDF storage service.
    Handles storing, reading, deleting, and checking PDFs across local disk and Vercel Blob.
    """

    def __init__(self, mode: str | None = None, token: str | None = None):
        self._mode = (mode or get_pdf_storage_mode()).strip().lower()
        self._token = token or get_blob_token()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def token(self) -> str | None:
        return self._token

    def store_pdf(self, file_bytes: bytes, filename: str, document_id: str) -> str:
        """
        Store PDF file in configured storage provider.
        Returns the resolved file path string or public HTTPS Blob URL.
        """
        if not file_bytes:
            raise ValueError("Cannot store empty file bytes.")

        safe_filename = os.path.basename(filename)

        if self._mode == "vercel_blob":
            token = self._token or get_blob_token()
            if not token:
                raise ValueError("BLOB_READ_WRITE_TOKEN is required for Vercel Blob storage.")

            target_pathname = f"{document_id}_{safe_filename}"
            upload_url = f"https://blob.vercel-storage.com/{target_pathname}"
            headers = {
                "Authorization": f"Bearer {token}",
                "x-api-version": "7",
                "content-type": "application/pdf",
                "x-add-random-suffix": "0",
            }
            try:
                with httpx.Client(timeout=DOWNLOAD_TIMEOUT_SECONDS) as client:
                    resp = client.put(upload_url, content=file_bytes, headers=headers)
                    if resp.status_code not in (200, 201):
                        raise RuntimeError(
                            f"Vercel Blob store failed with status {resp.status_code}: {resp.text}"
                        )
                    data = resp.json()
                    blob_url = data.get("url")
                    if not blob_url:
                        raise RuntimeError("Vercel Blob response did not contain 'url'.")
                    return str(blob_url)
            except Exception as exc:
                logger.error("Failed to upload PDF to Vercel Blob: %s", str(exc))
                raise RuntimeError(f"Vercel Blob upload failed: {str(exc)}") from exc

        # Local filesystem mode
        doc_file_path = PDF_STORAGE_DIR / f"{document_id}.pdf"
        file_path = PDF_STORAGE_DIR / safe_filename
        meta_file_path = PDF_STORAGE_DIR / f"{document_id}.meta.json"

        with open(file_path, "wb") as f:
            f.write(file_bytes)
        with open(doc_file_path, "wb") as f:
            f.write(file_bytes)
        with open(meta_file_path, "w", encoding="utf-8") as f:
            json.dump({"document_id": document_id, "filename": safe_filename}, f)

        return str(doc_file_path.resolve())

    def read_pdf(self, file_path_or_url: str) -> bytes:
        """
        Read PDF bytes from local filesystem or download from Vercel Blob.
        Applies SSRF validation and bounded streaming (max 50 MB) for remote URLs.
        """
        clean_target = (file_path_or_url or "").strip()
        if not clean_target:
            raise ValueError("file_path_or_url must not be empty.")

        if clean_target.startswith(("http://", "https://")):
            current_url = clean_target
            max_redirects = 3
            redirect_count = 0

            try:
                with httpx.Client(timeout=DOWNLOAD_TIMEOUT_SECONDS) as client:
                    while True:
                        if not is_safe_blob_url(current_url):
                            if redirect_count > 0:
                                raise ValueError(f"Blocked unsafe redirect URL '{current_url}'. SSRF check failed.")
                            raise ValueError(
                                f"Blocked unsafe or untrusted blob URL '{current_url}'. "
                                f"Must be HTTPS and belong to trusted Vercel Blob domain."
                            )

                        headers = {}
                        if self.token:
                            headers["Authorization"] = f"Bearer {self.token}"

                        req = client.build_request("GET", current_url, headers=headers)
                        resp = client.send(req, stream=True)

                        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                            redirect_count += 1
                            if redirect_count > max_redirects:
                                resp.close()
                                raise ValueError(f"Exceeded maximum allowed redirects ({max_redirects}).")
                            location = resp.headers.get("Location")
                            resp.close()
                            if not location:
                                raise ValueError("Redirect response missing Location header.")
                            current_url = urllib.parse.urljoin(current_url, location)
                            continue

                        if resp.status_code != 200:
                            resp.close()
                            raise FileNotFoundError(f"Remote PDF blob returned HTTP {resp.status_code}: {current_url}")

                        try:
                            content_chunks = []
                            total_bytes = 0
                            for chunk in resp.iter_bytes(chunk_size=65536):
                                total_bytes += len(chunk)
                                if total_bytes > MAX_PDF_SIZE_BYTES:
                                    raise ValueError(
                                        f"PDF exceeds maximum allowed size of {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB."
                                    )
                                content_chunks.append(chunk)
                            data = b"".join(content_chunks)
                            if not data:
                                raise ValueError("Downloaded remote PDF is empty.")
                            return data
                        finally:
                            resp.close()
            except httpx.HTTPError as http_err:
                raise RuntimeError(f"Network error downloading PDF blob: {str(http_err)}") from http_err

        # Local filesystem read
        local_path = Path(clean_target)
        if not local_path.is_file():
            # Fallback check in PDF_STORAGE_DIR
            fallback = PDF_STORAGE_DIR / local_path.name
            if fallback.is_file():
                local_path = fallback
            else:
                raise FileNotFoundError(f"Local PDF file '{clean_target}' not found.")

        return local_path.read_bytes()

    def delete_pdf(self, file_path_or_url: str) -> bool:
        """
        Delete PDF from local filesystem or Vercel Blob storage.
        """
        clean_target = (file_path_or_url or "").strip()
        if not clean_target:
            return False

        if clean_target.startswith(("http://", "https://")):
            if not is_safe_blob_url(clean_target):
                logger.warning("Refusing to delete untrusted URL: %s", clean_target)
                return False

            token = self._token or get_blob_token()
            if not token:
                logger.warning("Cannot delete remote blob: BLOB_READ_WRITE_TOKEN is not configured.")
                return False

            try:
                delete_api_url = "https://blob.vercel-storage.com/delete"
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                }
                with httpx.Client(timeout=DOWNLOAD_TIMEOUT_SECONDS) as client:
                    resp = client.post(delete_api_url, json={"urls": [clean_target]}, headers=headers)
                    if resp.status_code in (200, 204):
                        return True
                    logger.warning("Blob delete returned HTTP %d: %s", resp.status_code, resp.text)
                    return resp.status_code < 400
            except Exception as exc:
                logger.error("Error deleting remote blob '%s': %s", clean_target, str(exc))
                return False

        # Local filesystem deletion
        gc.collect()
        local_path = Path(clean_target)
        deleted = False
        if local_path.is_file():
            try:
                local_path.unlink()
                deleted = True
            except OSError:
                pass

        # Also remove sidecar if applicable
        if local_path.name.endswith(".pdf"):
            sidecar = local_path.with_suffix(".meta.json")
            if sidecar.is_file():
                try:
                    sidecar.unlink()
                except OSError:
                    pass

        return deleted

    def pdf_exists(self, file_path_or_url: str) -> bool:
        """Check if PDF exists in local storage or remote blob."""
        clean_target = (file_path_or_url or "").strip()
        if not clean_target:
            return False

        if clean_target.startswith(("http://", "https://")):
            if not is_safe_blob_url(clean_target):
                return False
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.head(clean_target)
                    return resp.status_code == 200
            except Exception:
                return False

        local_path = Path(clean_target)
        if local_path.is_file():
            return True
        return (PDF_STORAGE_DIR / local_path.name).is_file()


_default_storage_service: StorageService | None = None


def get_storage_service() -> StorageService:
    """Return default singleton StorageService instance."""
    global _default_storage_service
    if _default_storage_service is None:
        _default_storage_service = StorageService()
    return _default_storage_service
