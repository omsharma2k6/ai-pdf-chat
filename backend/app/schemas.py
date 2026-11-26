from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class Page(BaseModel):
    page_number: int
    text: str


class UploadResponse(BaseModel):
    filename: str
    page_count: int
    pages: list[Page]
    document_id: str | None = None
    file_size: int | None = None
    status: str | None = None


class ChunkEmbeddingItem(BaseModel):
    page_number: int
    text: str
    embedding: list[float]
    chunk_index: int | None = None


class StoreEmbeddingsRequest(BaseModel):
    document_id: str
    filename: str | None = None
    chunks: list[ChunkEmbeddingItem]


class StoreEmbeddingsResponse(BaseModel):
    status: str = "success"
    document_id: str
    chunks_stored: int
    collection_name: str


class SearchRequest(BaseModel):
    query_vector: list[float]
    top_k: int = Field(default=5, ge=1)
    document_id: str | None = None
    page_number: int | None = None


class SearchResultItem(BaseModel):
    document_id: str
    filename: str | None = None
    page_number: int
    text: str
    chunk_index: int
    score: float


class SearchResponse(BaseModel):
    query_dimension: int
    results_count: int
    results: list[SearchResultItem]


class DocumentChunkItem(BaseModel):
    point_id: str
    document_id: str
    filename: str | None = None
    page_number: int
    text: str
    chunk_index: int


class DocumentChunksResponse(BaseModel):
    document_id: str
    total_chunks: int
    chunks: list[DocumentChunkItem]


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(..., description="Prompt text to send to Mistral.")
    system_instruction: str | None = Field(default=None, description="Optional system instruction.")
    max_tokens: int = Field(default=512, ge=1, le=4096, description="Maximum tokens to generate.")
    temperature: float = Field(default=0.2, ge=0.0, le=1.5, description="Sampling temperature.")
    model: str | None = Field(default=None, description="Optional model identifier override.")

    @field_validator("prompt")
    @classmethod
    def validate_non_empty_prompt(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Prompt must be a non-empty string.")
        return v.strip()


class LLMGenerateResponse(BaseModel):
    status: str = "success"
    generated_text: str
    model: str
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


# ==========================================
# Module 6: RAG Pipeline Request & Response Schemas
# ==========================================


class RAGIndexRequest(BaseModel):
    """Request payload to index an uploaded document's text chunks into Qdrant."""

    document_id: str = Field(..., description="Stable content-based document ID to index.")
    chunk_size: int | None = Field(
        default=None, ge=50, le=5000, description="Optional chunk size in characters."
    )
    chunk_overlap: int | None = Field(
        default=None, ge=0, le=1000, description="Optional chunk overlap in characters."
    )

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("document_id must be a non-empty string.")
        return v.strip()


class RAGIndexResponse(BaseModel):
    """Response returned upon successful document indexing."""

    status: str = "success"
    document_id: str
    filename: str | None = None
    chunks_indexed: int


class RAGSourceChunk(BaseModel):
    """Source attribution metadata for a retrieved document chunk."""

    document_id: str
    filename: str | None = None
    page_number: int
    chunk_index: int
    text: str
    score: float


class RAGAskRequest(BaseModel):
    """Request payload to ask a question via the grounded RAG pipeline."""

    question: str = Field(..., description="The user's query or question.")
    document_id: str | None = Field(
        default=None, description="Optional document ID to restrict retrieval scope."
    )
    top_k: int = Field(
        default=5, ge=1, le=20, description="Maximum number of relevant chunks to retrieve."
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity score threshold (e.g. 0.0).",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Question must be a non-empty string.")
        return v.strip()


class RAGAskResponse(BaseModel):
    """Response returned from the RAG question-answering pipeline."""

    status: str = "success"
    answer: str
    document_id: str | None = None
    has_context: bool
    sources: list[RAGSourceChunk]
    model: str


# ==========================================
# Module 9: Multi-Document RAG Schemas
# ==========================================


class RAGMultiAskRequest(BaseModel):
    """Request payload for querying across multiple indexed documents."""

    question: str = Field(..., description="The user's query or comparison question.")
    document_ids: list[str] = Field(
        ..., description="List of 1 to 10 indexed document IDs to query across."
    )
    top_k: int = Field(
        default=5, ge=1, le=20, description="Maximum number of relevant chunks to retrieve."
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity score threshold (e.g. 0.0).",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Question must be a non-empty string.")
        return v.strip()


class RAGMultiAskResponse(BaseModel):
    """Response returned from multi-document RAG question answering."""

    status: str = "success"
    answer: str
    has_context: bool
    document_ids: list[str]
    contributing_document_ids: list[str]
    unrepresented_document_ids: list[str]
    sources: list[RAGSourceChunk]
    model: str


class RAGMultiRetrieveRequest(BaseModel):
    """Request payload for multi-document retrieval diagnostic endpoint."""

    question: str = Field(..., description="The user's query or question.")
    document_ids: list[str] = Field(
        ..., description="List of 1 to 10 indexed document IDs to retrieve chunks for."
    )
    top_k: int = Field(
        default=5, ge=1, le=20, description="Maximum number of relevant chunks to retrieve."
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity score threshold.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Question must be a non-empty string.")
        return v.strip()


class RAGMultiRetrieveResponse(BaseModel):
    """Response returned from multi-document retrieval diagnostic endpoint."""

    status: str = "success"
    document_ids: list[str]
    contributing_document_ids: list[str]
    unrepresented_document_ids: list[str]
    results_count: int
    chunks: list[RAGSourceChunk]



# ==========================================
# Module 8: Document Management Schemas
# ==========================================

class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_size: int | None = None
    page_count: int | None = None
    status: str
    content_hash: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None = None


class DocumentListResponse(BaseModel):
    status: str = "success"
    total: int
    skip: int
    limit: int
    documents: list[DocumentResponse]


class DocumentDeleteResponse(BaseModel):
    status: str = "success"
    message: str
    document_id: str


# ==========================================
# Module 10.3: Vercel Blob PDF Storage Schemas
# ==========================================

class BlobRegisterRequest(BaseModel):
    """Request payload to register a PDF document uploaded directly to Vercel Blob."""

    blob_url: str = Field(..., description="Public HTTPS URL of the PDF in Vercel Blob storage.")
    filename: str = Field(..., description="Original filename of the uploaded PDF.")

    @field_validator("blob_url")
    @classmethod
    def validate_blob_url(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("blob_url must be a non-empty string.")
        return v.strip()

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("filename must be a non-empty string.")
        return v.strip()


class BlobUploadHandlerRequest(BaseModel):
    """Request payload matching official @vercel/blob/client handleUpload protocol."""

    type: str = Field(..., description="Event type: 'blob.generate-client-token' or 'blob.upload-completed'.")
    payload: dict = Field(default_factory=dict, description="Event payload options from client.")


class UploadConfigResponse(BaseModel):
    """Configuration information for frontend upload mechanism."""

    storage_mode: str = Field(..., description="Active PDF storage mode: 'local' or 'vercel_blob'.")
    direct_upload: bool = Field(..., description="Whether client should upload directly to cloud storage.")
    upload_url: str | None = Field(default=None, description="Direct upload URL if direct upload is active.")
    client_token: str | None = Field(default=None, description="Client authorization token for direct upload.")
    upload_handler_url: str | None = Field(default=None, description="URL for official @vercel/blob/client handleUpload handler.")
    max_file_size_bytes: int = Field(default=52428800, description="Maximum permitted PDF size in bytes (50 MB).")



