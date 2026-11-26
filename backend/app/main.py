from datetime import datetime, timezone
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func
from sqlalchemy.orm import Session

logger = logging.getLogger("app.main")


try:
    from app.config import (
        ALLOWED_ORIGINS,
        APP_DESCRIPTION,
        APP_TITLE,
        APP_VERSION,
        PDF_STORAGE_DIR,
        QDRANT_COLLECTION_NAME,
        get_blob_token,
        get_pdf_storage_mode,
    )
    from app.database import Document, DocumentStatus, get_db
    from app.pdf_service import extract_pdf_pages, extract_pdf_pages_from_bytes
    from app.schemas import (
        BlobRegisterRequest,
        BlobUploadHandlerRequest,
        DocumentChunkItem,
        DocumentChunksResponse,
        DocumentDeleteResponse,
        DocumentListResponse,
        DocumentResponse,
        LLMGenerateRequest,
        LLMGenerateResponse,
        RAGAskRequest,
        RAGAskResponse,
        RAGIndexRequest,
        RAGIndexResponse,
        RAGMultiAskRequest,
        RAGMultiAskResponse,
        RAGMultiRetrieveRequest,
        RAGMultiRetrieveResponse,
        RAGSourceChunk,
        SearchRequest,
        SearchResponse,
        SearchResultItem,
        StoreEmbeddingsRequest,
        StoreEmbeddingsResponse,
        UploadConfigResponse,
        UploadResponse,
    )
    from app.storage_service import (
        generate_client_upload_token,
        get_storage_service,
        is_safe_blob_url,
    )
    from app.vector_service import (
        delete_document_chunks,
        get_document_chunks,
        get_qdrant_client,
        search_chunks,
        search_chunks_batch,
        store_chunks,
    )
    from app.llm_service import generate_text, get_mistral_client
    from app.m6_rag_service import (
        answer_question_multi_doc,
        answer_question_with_rag,
        build_grounded_prompt_multi,
        generate_query_embedding,
        index_document_by_id,
        locate_pdf_by_document_id,
        retrieve_relevant_chunks_multi,
    )
except ImportError:
    from config import (
        ALLOWED_ORIGINS,
        APP_DESCRIPTION,
        APP_TITLE,
        APP_VERSION,
        PDF_STORAGE_DIR,
        QDRANT_COLLECTION_NAME,
        get_blob_token,
        get_pdf_storage_mode,
    )
    from database import Document, DocumentStatus, get_db
    from pdf_service import extract_pdf_pages, extract_pdf_pages_from_bytes
    from schemas import (
        BlobRegisterRequest,
        BlobUploadHandlerRequest,
        DocumentChunkItem,
        DocumentChunksResponse,
        DocumentDeleteResponse,
        DocumentListResponse,
        DocumentResponse,
        LLMGenerateRequest,
        LLMGenerateResponse,
        RAGAskRequest,
        RAGAskResponse,
        RAGIndexRequest,
        RAGIndexResponse,
        RAGMultiAskRequest,
        RAGMultiAskResponse,
        RAGMultiRetrieveRequest,
        RAGMultiRetrieveResponse,
        RAGSourceChunk,
        SearchRequest,
        SearchResponse,
        SearchResultItem,
        StoreEmbeddingsRequest,
        StoreEmbeddingsResponse,
        UploadConfigResponse,
        UploadResponse,
    )
    from storage_service import (
        generate_client_upload_token,
        get_storage_service,
        is_safe_blob_url,
    )
    from vector_service import (
        delete_document_chunks,
        get_document_chunks,
        get_qdrant_client,
        search_chunks,
        search_chunks_batch,
        store_chunks,
    )
    from llm_service import generate_text, get_mistral_client
    from m6_rag_service import (
        answer_question_multi_doc,
        answer_question_with_rag,
        build_grounded_prompt_multi,
        generate_query_embedding,
        index_document_by_id,
        locate_pdf_by_document_id,
        retrieve_relevant_chunks_multi,
    )

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
)

# Configure CORS to allow the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "AI PDF Chat API is running",
    }


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    # 1. Validate file presence and filename
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    # Prevent directory traversal by extracting strictly the basename
    safe_filename = os.path.basename(file.filename)

    # 2. Validate PDF file extension
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF files are allowed.",
        )

    # 3. Read uploaded file content
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF file is empty.",
        )

    # Compute stable content-based document ID using SHA-256 of original file bytes
    content_hash = hashlib.sha256(content).hexdigest()
    document_id = f"doc_{content_hash}"

    doc_file_path = PDF_STORAGE_DIR / f"{document_id}.pdf"
    file_path = PDF_STORAGE_DIR / safe_filename
    meta_file_path = PDF_STORAGE_DIR / f"{document_id}.meta.json"
    was_existing_pdf = doc_file_path.is_file()

    # 4. Save file to storage:
    # A. Save by safe_filename for backward compatibility with existing tests
    with open(file_path, "wb") as f:
        f.write(content)

    # B. Save by content-based document_id so distinct PDFs with identical filenames never collide
    with open(doc_file_path, "wb") as f:
        f.write(content)

    # C. Save lightweight metadata associating document_id with display filename
    with open(meta_file_path, "w", encoding="utf-8") as f:
        json.dump({"document_id": document_id, "filename": safe_filename}, f)

    # 5. Extract text page-by-page using PyMuPDF
    try:
        pages = extract_pdf_pages(str(file_path))
    except Exception:
        gc.collect()
        if not was_existing_pdf:
            for p in (file_path, doc_file_path, meta_file_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted PDF file.",
        )

    # 6. Validate extracted pages
    if len(pages) == 0:
        gc.collect()
        if not was_existing_pdf:
            for p in (file_path, doc_file_path, meta_file_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF contains no pages.",
        )

    # 7. Register or update document in PostgreSQL
    now_utc = datetime.now(timezone.utc)
    try:
        existing_doc = db.query(Document).filter(Document.id == document_id).first()
        if existing_doc:
            existing_doc.filename = safe_filename
            existing_doc.file_path = str(doc_file_path.resolve())
            existing_doc.file_size = len(content)
            existing_doc.page_count = len(pages)
            existing_doc.content_hash = content_hash
            if existing_doc.status in (DocumentStatus.UPLOADED.value, DocumentStatus.FAILED.value):
                existing_doc.status = DocumentStatus.EXTRACTED.value
                existing_doc.error_message = None
            existing_doc.updated_at = now_utc
            db_doc = existing_doc
        else:
            db_doc = Document(
                id=document_id,
                filename=safe_filename,
                file_path=str(doc_file_path.resolve()),
                file_size=len(content),
                page_count=len(pages),
                content_hash=content_hash,
                status=DocumentStatus.EXTRACTED.value,
                error_message=None,
                created_at=now_utc,
                updated_at=now_utc,
            )
            db.add(db_doc)
        db.commit()
        db.refresh(db_doc)
    except Exception as db_exc:
        db.rollback()
        # Compensating cleanup on DB failure if file was newly created
        if not was_existing_pdf:
            gc.collect()
            for p in (file_path, doc_file_path, meta_file_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        raise HTTPException(
            status_code=500,
            detail="Failed to register document in database.",
        )

    return UploadResponse(
        filename=safe_filename,
        page_count=len(pages),
        pages=pages,
        document_id=document_id,
        file_size=len(content),
        status=db_doc.status,
    )


@app.get("/documents/upload-config", response_model=UploadConfigResponse)
def get_upload_configuration():
    """
    Return active upload configuration for frontend client direct upload orchestration.
    """
    try:
        storage_mode = get_pdf_storage_mode()
    except Exception:
        storage_mode = "local"

    if storage_mode == "vercel_blob":
        token = get_blob_token()
        client_token = None
        if token:
            try:
                client_token = generate_client_upload_token("upload.pdf")
            except Exception as exc:
                logger.warning("Failed to generate client upload token for Vercel Blob: %s", exc)
        handler_url = os.getenv("BLOB_UPLOAD_HANDLER_URL", "/documents/blob-upload-handler")
        return UploadConfigResponse(
            storage_mode="vercel_blob",
            direct_upload=True,
            upload_url="https://blob.vercel-storage.com",
            client_token=client_token,
            upload_handler_url=handler_url,
        )

    return UploadConfigResponse(
        storage_mode="local",
        direct_upload=False,
    )


@app.post("/documents/blob-upload-handler")
@app.post("/api/blob-upload-handler")
def blob_upload_handler(
    request: BlobUploadHandlerRequest,
):
    """
    Official @vercel/blob/client upload handler endpoint.
    Handles 'blob.generate-client-token' and 'blob.upload-completed' handshake.
    """
    event_type = request.type
    payload = request.payload or {}

    if event_type == "blob.generate-client-token":
        pathname = payload.get("pathname", "upload.pdf")
        if not pathname.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only PDF files are allowed.",
            )
        client_payload = payload.get("clientPayload")
        multipart = bool(payload.get("multipart", False))
        token = get_blob_token()
        if not token:
            raise HTTPException(
                status_code=500,
                detail="BLOB_READ_WRITE_TOKEN is not configured on server.",
            )
        try:
            client_token = generate_client_upload_token(
                pathname=pathname,
                allowed_content_types=["application/pdf"],
                max_size_bytes=50 * 1024 * 1024,
                client_payload=client_payload,
                multipart=multipart,
            )
            return {
                "type": "blob.generate-client-token",
                "clientToken": client_token,
            }
        except Exception as exc:
            logger.error("Failed to generate client upload token: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to generate upload token: {exc}",
            )

    elif event_type == "blob.upload-completed":
        return {
            "type": "blob.upload-completed",
            "response": "ok",
        }

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported event type: '{event_type}'.",
        )


@app.post("/documents/register", response_model=UploadResponse)
def register_blob_document(
    payload: BlobRegisterRequest,
    db: Session = Depends(get_db),
):
    """
    Register a PDF document uploaded directly to Vercel Blob storage.
    1. Validates blob_url against SSRF (HTTPS, trusted Vercel Blob host, non-private IP).
    2. Downloads PDF content (max 50 MB, streaming with timeout).
    3. Validates PDF magic bytes (%PDF-).
    4. In-memory page text extraction via PyMuPDF (zero disk writes).
    5. Computes stable content-based SHA-256 document ID.
    6. Registers or updates document in PostgreSQL metadata database.
    """
    clean_url = payload.blob_url.strip()
    if not is_safe_blob_url(clean_url):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or untrusted blob_url '{clean_url}'. URL must be HTTPS and belong to trusted Vercel Blob storage.",
        )

    safe_filename = os.path.basename(payload.filename.strip())
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF files are allowed.",
        )

    storage = get_storage_service()
    try:
        content = storage.read_pdf(clean_url)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Remote PDF blob was not found at '{clean_url}'.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to download remote PDF: {str(exc)}",
        )

    if not content or len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF file is empty.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted PDF file (missing standard %PDF- header magic bytes).",
        )

    try:
        pages = extract_pdf_pages_from_bytes(content)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to extract text from PDF: {str(exc)}",
        )

    if len(pages) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF contains no pages.",
        )

    content_hash = hashlib.sha256(content).hexdigest()
    document_id = f"doc_{content_hash}"
    now_utc = datetime.now(timezone.utc)

    try:
        existing_doc = db.query(Document).filter(Document.id == document_id).first()
        if existing_doc:
            existing_doc.filename = safe_filename
            existing_doc.file_path = clean_url
            existing_doc.file_size = len(content)
            existing_doc.page_count = len(pages)
            existing_doc.content_hash = content_hash
            if existing_doc.status in (DocumentStatus.UPLOADED.value, DocumentStatus.FAILED.value):
                existing_doc.status = DocumentStatus.EXTRACTED.value
                existing_doc.error_message = None
            existing_doc.updated_at = now_utc
            db_doc = existing_doc
        else:
            db_doc = Document(
                id=document_id,
                filename=safe_filename,
                file_path=clean_url,
                file_size=len(content),
                page_count=len(pages),
                content_hash=content_hash,
                status=DocumentStatus.EXTRACTED.value,
                error_message=None,
                created_at=now_utc,
                updated_at=now_utc,
            )
            db.add(db_doc)
        db.commit()
        db.refresh(db_doc)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to register document in database.",
        )

    return UploadResponse(
        filename=safe_filename,
        page_count=len(pages),
        pages=pages,
        document_id=document_id,
        file_size=len(content),
        status=db_doc.status,
    )



@app.post("/vectors/store", response_model=StoreEmbeddingsResponse)
def store_document_vectors(payload: StoreEmbeddingsRequest):
    """
    Store a document's chunk embeddings and metadata in Qdrant.
    """
    if not payload.chunks:
        raise HTTPException(status_code=400, detail="Chunks list cannot be empty.")

    client = get_qdrant_client()
    try:
        chunks_data = [
            {
                "page_number": c.page_number,
                "text": c.text,
                "embedding": c.embedding,
                "chunk_index": c.chunk_index if c.chunk_index is not None else idx,
            }
            for idx, c in enumerate(payload.chunks)
        ]
        count = store_chunks(
            client=client,
            chunks=chunks_data,
            document_id=payload.document_id,
            filename=payload.filename,
        )
        return StoreEmbeddingsResponse(
            status="success",
            document_id=payload.document_id,
            chunks_stored=count,
            collection_name=QDRANT_COLLECTION_NAME,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to store embeddings in vector database.",
        )


@app.post("/vectors/search", response_model=SearchResponse)
def search_vectors(payload: SearchRequest):
    """
    Search stored vectors using an input query vector and optional document and page filters.
    """
    client = get_qdrant_client()
    try:
        results = search_chunks(
            client=client,
            query_vector=payload.query_vector,
            top_k=payload.top_k,
            document_id=payload.document_id,
            page_number=payload.page_number,
        )
        return SearchResponse(
            query_dimension=len(payload.query_vector),
            results_count=len(results),
            results=[SearchResultItem(**r) for r in results],
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to execute vector search.",
        )


@app.get("/vectors/documents/{document_id}", response_model=DocumentChunksResponse)
def get_chunks_for_document(document_id: str):
    """
    Retrieve stored chunk metadata for a given document.
    """
    client = get_qdrant_client()
    try:
        chunks = get_document_chunks(client=client, document_id=document_id)
        return DocumentChunksResponse(
            document_id=document_id,
            total_chunks=len(chunks),
            chunks=[DocumentChunkItem(**c) for c in chunks],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve document chunks.",
        )


@app.post("/llm/generate", response_model=LLMGenerateResponse)
def generate_llm_text(payload: LLMGenerateRequest):
    """
    Generate text using Mistral Small LLM based on user prompt and optional system instruction.
    """
    try:
        details = generate_text(
            prompt=payload.prompt,
            system_instruction=payload.system_instruction,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            model=payload.model,
            return_details=True,
        )
        return LLMGenerateResponse(
            status="success",
            generated_text=details["text"],
            model=details["model"],
            finish_reason=details.get("finish_reason"),
            usage=details.get("usage"),
        )
    except ValueError as err:
        err_msg = str(err)
        if "MISTRAL_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Mistral LLM service is not configured. MISTRAL_API_KEY is missing.",
            )
        raise HTTPException(status_code=400, detail=err_msg)
    except RuntimeError as err:
        err_msg = str(err)
        if "non-retryable error (401)" in err_msg or "non-retryable error (403)" in err_msg:
            raise HTTPException(
                status_code=502,
                detail="Authentication failed with Mistral LLM provider.",
            )
        raise HTTPException(
            status_code=502,
            detail="Failed to generate text from LLM provider.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error during text generation.",
        )


# ==========================================
# Module 8: Document Management Endpoints
# ==========================================

@app.get("/documents", response_model=DocumentListResponse)
def list_documents(
    skip: int = Query(default=0, ge=0, description="Offset for pagination"),
    limit: int = Query(default=20, ge=1, le=100, description="Number of documents to return"),
    db: Session = Depends(get_db),
):
    """
    Retrieve paginated list of uploaded documents ordered newest first (created_at DESC).
    """
    try:
        total_count = db.query(func.count(Document.id)).scalar() or 0
        docs = (
            db.query(Document)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        return DocumentListResponse(
            status="success",
            total=total_count,
            skip=skip,
            limit=limit,
            documents=[
                DocumentResponse(
                    id=d.id,
                    filename=d.filename,
                    file_size=d.file_size,
                    page_count=d.page_count,
                    status=d.status,
                    content_hash=d.content_hash,
                    error_message=d.error_message,
                    created_at=d.created_at,
                    updated_at=d.updated_at,
                    indexed_at=d.indexed_at,
                )
                for d in docs
            ],
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to retrieve documents.")


@app.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document_details(
    document_id: str,
    db: Session = Depends(get_db),
):
    """
    Retrieve metadata and processing status for a specific document by its document ID.
    Returns HTTP 404 if the document does not exist.
    """
    clean_id = document_id.strip() if document_id else ""
    if not clean_id:
        raise HTTPException(status_code=400, detail="document_id must not be empty.")

    doc = db.query(Document).filter(Document.id == clean_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{clean_id}' not found.")

    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        file_size=doc.file_size,
        page_count=doc.page_count,
        status=doc.status,
        content_hash=doc.content_hash,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        indexed_at=doc.indexed_at,
    )


@app.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def delete_document_endpoint(
    document_id: str,
    db: Session = Depends(get_db),
):
    """
    Safely delete a document and its associated multi-resource assets:
    1. Verify document exists in PostgreSQL (404 if missing).
    2. Delete document-scoped vectors from Qdrant.
    3. Delete associated filesystem files (canonical PDF, sidecar, and matching unreferenced aliases).
    4. Delete PostgreSQL record.
    """
    clean_id = document_id.strip() if document_id else ""
    if not clean_id:
        raise HTTPException(status_code=400, detail="document_id must not be empty.")

    doc = db.query(Document).filter(Document.id == clean_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{clean_id}' not found.")

    # Resolve target document content hash
    target_hash = (doc.content_hash or "").strip().lower()
    if not target_hash and clean_id.startswith("doc_"):
        target_hash = clean_id[4:].strip().lower()

    # Step 1: Remove associated Qdrant vectors strictly scoped to this document_id
    try:
        qdrant_client = get_qdrant_client()
        delete_document_chunks(client=qdrant_client, document_id=clean_id)
    except Exception as qdrant_exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to remove vector embeddings for document '{clean_id}': {str(qdrant_exc)}",
        )

    # Step 2: Remove associated filesystem or cloud storage assets
    # A. If doc.file_path is a remote Vercel Blob URL, delete remote blob
    if doc.file_path and doc.file_path.startswith(("http://", "https://")):
        try:
            storage = get_storage_service()
            storage.delete_pdf(doc.file_path)
        except Exception as blob_del_exc:
            logger.warning("Failed to delete remote blob '%s': %s", doc.file_path, blob_del_exc)

    # B. Remove associated filesystem files (canonical PDF, sidecar, and matching unreferenced aliases)
    gc.collect()
    doc_pdf = PDF_STORAGE_DIR / f"{clean_id}.pdf"
    doc_meta = PDF_STORAGE_DIR / f"{clean_id}.meta.json"


    # Identify files referenced by ANY other document in PostgreSQL to avoid deleting shared files
    other_docs = (
        db.query(Document.filename, Document.file_path)
        .filter(Document.id != clean_id)
        .all()
    )
    referenced_basenames = {
        os.path.basename(fn.strip()) for fn, _ in other_docs if fn and fn.strip()
    }
    referenced_resolved_paths = set()
    for _, fp in other_docs:
        if fp and fp.strip():
            try:
                referenced_resolved_paths.add(str(Path(fp.strip()).resolve()))
            except Exception:
                referenced_resolved_paths.add(fp.strip())
            referenced_basenames.add(os.path.basename(fp.strip()))

    def is_referenced_by_other(file_path: Path) -> bool:
        if file_path.name in referenced_basenames:
            return True
        try:
            if str(file_path.resolve()) in referenced_resolved_paths:
                return True
        except Exception:
            pass
        return False

    files_to_delete: set[Path] = set()

    # Canonical PDF (only delete if not referenced by another record)
    if doc_pdf.is_file() and not is_referenced_by_other(doc_pdf):
        files_to_delete.add(doc_pdf.resolve())

    # Canonical metadata sidecar
    if doc_meta.is_file():
        files_to_delete.add(doc_meta.resolve())

    # If target_hash is not known yet, compute from canonical PDF if it exists
    if not target_hash and doc_pdf.is_file():
        try:
            target_hash = hashlib.sha256(doc_pdf.read_bytes()).hexdigest().lower()
        except Exception:
            pass

    # Candidate alias files whose actual content SHA-256 matches target document hash
    if target_hash and PDF_STORAGE_DIR.is_dir():
        for candidate in PDF_STORAGE_DIR.glob("*.pdf"):
            try:
                if not candidate.is_file():
                    continue
                content = candidate.read_bytes()
                if hashlib.sha256(content).hexdigest().lower() == target_hash:
                    if not is_referenced_by_other(candidate):
                        files_to_delete.add(candidate.resolve())
            except Exception:
                continue

    # Explicitly check doc.filename and doc.file_path if stored
    for candidate_path in [
        PDF_STORAGE_DIR / doc.filename if doc.filename else None,
        Path(doc.file_path) if doc.file_path else None,
    ]:
        if candidate_path and candidate_path.is_file():
            try:
                content = candidate_path.read_bytes()
                if not target_hash or hashlib.sha256(content).hexdigest().lower() == target_hash:
                    if not is_referenced_by_other(candidate_path):
                        files_to_delete.add(candidate_path.resolve())
            except Exception:
                pass

    for p in files_to_delete:
        try:
            if p.is_file():
                p.unlink()
        except FileNotFoundError:
            pass
        except OSError as err:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to delete file '{p.name}': {str(err)}",
            )

    # Step 3: Remove PostgreSQL record
    try:
        db.delete(doc)
        db.commit()
    except Exception as db_exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document record from database: {str(db_exc)}",
        )

    return DocumentDeleteResponse(
        status="success",
        message=f"Document '{clean_id}' and associated resources deleted successfully.",
        document_id=clean_id,
    )


@app.post("/rag/index", response_model=RAGIndexResponse)
def index_document_endpoint(
    payload: RAGIndexRequest,
    db: Session = Depends(get_db),
):
    """
    Orchestrate full RAG indexing for an uploaded document:
    Extract page text -> Chunk text -> Embed via Gemini -> Upsert to Qdrant.
    Tracks state transitions in PostgreSQL: indexing -> indexed (or failed).
    """
    clean_id = payload.document_id.strip() if payload.document_id else ""
    doc = db.query(Document).filter(Document.id == clean_id).first()

    if not doc:
        try:
            pdf_path, display_name = locate_pdf_by_document_id(clean_id)
            pages = extract_pdf_pages(str(pdf_path))
            now_utc = datetime.now(timezone.utc)
            doc = Document(
                id=clean_id,
                filename=display_name or pdf_path.name,
                file_path=str(pdf_path.resolve()),
                file_size=pdf_path.stat().st_size if pdf_path.exists() else None,
                page_count=len(pages),
                status=DocumentStatus.EXTRACTED.value,
                created_at=now_utc,
                updated_at=now_utc,
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
        except FileNotFoundError:
            raise HTTPException(
                status_code=404,
                detail=f"PDF file for document_id '{clean_id}' was not found in storage.",
            )

    # Transition to indexing
    doc.status = DocumentStatus.INDEXING.value
    doc.updated_at = datetime.now(timezone.utc)
    db.commit()

    try:
        kwargs = {}
        if payload.chunk_size is not None:
            kwargs["chunk_size"] = payload.chunk_size
        if payload.chunk_overlap is not None:
            kwargs["chunk_overlap"] = payload.chunk_overlap

        result = index_document_by_id(document_id=clean_id, db_session=db, **kwargs)


        doc.status = DocumentStatus.INDEXED.value
        doc.indexed_at = datetime.now(timezone.utc)
        doc.updated_at = datetime.now(timezone.utc)
        doc.error_message = None
        db.commit()

        return RAGIndexResponse(**result)
    except FileNotFoundError as err:
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = str(err)[:500]
        doc.updated_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=404, detail=str(err))
    except ValueError as err:
        err_msg = str(err)
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = err_msg[:500]
        doc.updated_at = datetime.now(timezone.utc)
        db.commit()
        if "GOOGLE_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Embedding service is not configured. GOOGLE_API_KEY is missing.",
            )
        raise HTTPException(status_code=400, detail=err_msg)
    except RuntimeError as err:
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = str(err)[:500]
        doc.updated_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(
            status_code=502,
            detail="Failed to index document due to an embedding or vector storage error.",
        )
    except Exception:
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = "Internal server error during document indexing."
        doc.updated_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(
            status_code=500,
            detail="Internal server error during document indexing.",
        )


@app.post("/rag/ask", response_model=RAGAskResponse)
def ask_question_endpoint(
    payload: RAGAskRequest,
    db: Session = Depends(get_db),
):
    """
    Execute grounded question answering through the RAG pipeline:
    Embed question -> Semantic retrieval -> Grounded prompt assembly -> LLM answer generation.
    """
    if payload.document_id and str(payload.document_id).strip():
        clean_doc_id = str(payload.document_id).strip()
        doc = db.query(Document).filter(Document.id == clean_doc_id).first()

        if not doc:
            try:
                pdf_path, display_name = locate_pdf_by_document_id(clean_doc_id)
                now_utc = datetime.now(timezone.utc)
                doc = Document(
                    id=clean_doc_id,
                    filename=display_name or pdf_path.name,
                    file_path=str(pdf_path.resolve()),
                    status=DocumentStatus.INDEXED.value,
                    created_at=now_utc,
                    updated_at=now_utc,
                    indexed_at=now_utc,
                )
                db.add(doc)
                db.commit()
            except FileNotFoundError:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document '{clean_doc_id}' not found.",
                )

        if doc.status != DocumentStatus.INDEXED.value:
            raise HTTPException(
                status_code=400,
                detail=f"Document '{clean_doc_id}' is not indexed (status: '{doc.status}'). Please index the document before asking questions.",
            )

    try:
        result = answer_question_with_rag(
            question=payload.question,
            document_id=payload.document_id,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
        )
        return RAGAskResponse(**result)
    except ValueError as err:
        err_msg = str(err)
        if "GOOGLE_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Embedding service is not configured. GOOGLE_API_KEY is missing.",
            )
        if "MISTRAL_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Mistral LLM service is not configured. MISTRAL_API_KEY is missing.",
            )
        if "GROQ_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Groq LLM service is not configured. GROQ_API_KEY is missing.",
            )
        raise HTTPException(status_code=400, detail=err_msg)
    except RuntimeError as err:
        raise HTTPException(
            status_code=502,
            detail="Failed to process question answering due to an external service error.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error during question answering.",
        )


# ==========================================
# Module 9: Multi-Document RAG Endpoints
# ==========================================


def validate_multi_document_preflight(
    document_ids: list[str],
    db: Session,
) -> tuple[list[str], dict[str, str]]:
    """
    Validate requested document IDs against PostgreSQL before external API calls:
    1. Normalize and deduplicate IDs preserving original order.
    2. Check minimum (1) and maximum (10) selection limits.
    3. Verify all IDs exist in PostgreSQL (HTTP 404 if any missing).
    4. Verify all IDs have status 'indexed' (HTTP 400 if any unready).

    Returns:
        tuple[list[str], dict[str, str]]: (clean_document_ids, doc_id_to_filename_map)
    """
    clean_ids = list(dict.fromkeys(d.strip() for d in document_ids if d and str(d).strip()))
    if not clean_ids:
        raise HTTPException(
            status_code=400,
            detail="document_ids must contain at least one valid document ID.",
        )
    if len(clean_ids) > 10:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot query more than 10 documents simultaneously (received {len(clean_ids)} unique IDs).",
        )

    docs = db.query(Document).filter(Document.id.in_(clean_ids)).all()
    found_map = {doc.id: doc for doc in docs}

    missing_ids = [d for d in clean_ids if d not in found_map]
    if missing_ids:
        raise HTTPException(
            status_code=404,
            detail=f"The following document(s) were not found: {missing_ids}",
        )

    unindexed_docs = {
        d: found_map[d].status
        for d in clean_ids
        if found_map[d].status != DocumentStatus.INDEXED.value
    }
    if unindexed_docs:
        raise HTTPException(
            status_code=400,
            detail=f"The following document(s) are not indexed: {unindexed_docs}. Only indexed documents can be queried.",
        )

    doc_filenames = {d: found_map[d].filename for d in clean_ids if found_map[d].filename}
    return clean_ids, doc_filenames


@app.post("/rag/ask-multiple", response_model=RAGMultiAskResponse)
def ask_multiple_documents_endpoint(
    payload: RAGMultiAskRequest,
    db: Session = Depends(get_db),
):
    """
    Execute grounded multi-document question answering:
    Preflight DB validation -> Embed question -> Qdrant batch retrieval ->
    Two-tier allocation -> Multi-doc prompt assembly -> LLM generation.
    """
    clean_ids, doc_filenames = validate_multi_document_preflight(payload.document_ids, db)

    try:
        result = answer_question_multi_doc(
            question=payload.question,
            document_ids=clean_ids,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            doc_filenames=doc_filenames,
        )
        return RAGMultiAskResponse(**result)
    except ValueError as err:
        err_msg = str(err)
        if "GOOGLE_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Embedding service is not configured. GOOGLE_API_KEY is missing.",
            )
        if "MISTRAL_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Mistral LLM service is not configured. MISTRAL_API_KEY is missing.",
            )
        if "GROQ_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Groq LLM service is not configured. GROQ_API_KEY is missing.",
            )
        raise HTTPException(status_code=400, detail=err_msg)
    except RuntimeError as err:
        raise HTTPException(
            status_code=502,
            detail="Failed to process question answering due to an external service error.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error during multi-document question answering.",
        )


@app.post("/rag/retrieve-multiple", response_model=RAGMultiRetrieveResponse)
def retrieve_multiple_documents_endpoint(
    payload: RAGMultiRetrieveRequest,
    db: Session = Depends(get_db),
):
    """
    Diagnostic multi-document retrieval endpoint:
    Returns ranked retrieval candidates and attribution diagnostics across multiple documents
    without calling the LLM.
    """
    clean_ids, doc_filenames = validate_multi_document_preflight(payload.document_ids, db)

    try:
        query_vector = generate_query_embedding(payload.question)
        retrieved_chunks = retrieve_relevant_chunks_multi(
            query_vector=query_vector,
            document_ids=clean_ids,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
        )

        _, included_chunks, contributing_ids, unrepresented_ids = build_grounded_prompt_multi(
            question=payload.question,
            retrieved_chunks=retrieved_chunks,
            selected_document_ids=clean_ids,
            doc_filenames=doc_filenames,
        )

        source_items = [
            RAGSourceChunk(
                document_id=c.get("document_id", ""),
                filename=c.get("filename"),
                page_number=int(c.get("page_number", 1)),
                chunk_index=int(c.get("chunk_index", 0)),
                text=c.get("text", ""),
                score=float(c.get("score", 0.0)),
            )
            for c in included_chunks
        ]

        return RAGMultiRetrieveResponse(
            status="success",
            document_ids=clean_ids,
            contributing_document_ids=contributing_ids,
            unrepresented_document_ids=unrepresented_ids,
            results_count=len(source_items),
            chunks=source_items,
        )
    except ValueError as err:
        err_msg = str(err)
        if "GOOGLE_API_KEY is not configured" in err_msg:
            raise HTTPException(
                status_code=503,
                detail="Embedding service is not configured. GOOGLE_API_KEY is missing.",
            )
        raise HTTPException(status_code=400, detail=err_msg)
    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="Failed to retrieve chunks due to an embedding or vector storage error.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error during multi-document chunk retrieval.",
        )




