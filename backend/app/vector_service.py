"""
Vector storage and semantic retrieval service for AI PDF Chat System.

Uses the official qdrant-client package in local persistent embedded mode.
Manages persistent vector storage, stable point ID generation, metadata payloads,
and cosine similarity searches with document-level filtering.

Manual Data Reset:
To manually reset stored vectors, delete the contents of backend/storage/qdrant/
(preserving .gitkeep) or call client.delete_collection(collection_name).
Do not perform automatic or destructive resets on startup.
"""

import logging
import math
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    QueryRequest,
    VectorParams,
)

try:
    from app.config import (
        DEFAULT_VECTOR_SIZE,
        QDRANT_COLLECTION_NAME,
        QDRANT_STORAGE_DIR,
        QDRANT_TIMEOUT_SECONDS,
        get_qdrant_cloud_config,
        mask_qdrant_api_key,
    )
except ImportError:
    from config import (
        DEFAULT_VECTOR_SIZE,
        QDRANT_COLLECTION_NAME,
        QDRANT_STORAGE_DIR,
        QDRANT_TIMEOUT_SECONDS,
        get_qdrant_cloud_config,
        mask_qdrant_api_key,
    )

logger = logging.getLogger("app.vector_service")

# Shared client instance for reuse across requests in persistent mode
_client_instance: QdrantClient | None = None
_client_mode: str | None = None  # "local", "cloud"


def get_qdrant_client(
    storage_path: str | Path | None = None,
    in_memory: bool = False,
    url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
) -> QdrantClient:
    """
    Get or initialize a Qdrant client with dual-mode support:
    - Local mode: Embedded on-disk storage with portalocker locking (when cloud env vars absent).
    - Cloud mode: Remote Qdrant Cloud cluster via HTTPS (when QDRANT_URL and QDRANT_API_KEY configured).

    Args:
        storage_path: Optional custom path for on-disk persistence (e.g. for testing).
        in_memory: If True, returns a volatile in-memory client (useful for fast unit tests).
        url: Optional explicit Qdrant Cloud URL.
        api_key: Optional explicit Qdrant Cloud API key.
        timeout: Optional request timeout in seconds.

    Returns:
        QdrantClient instance.

    Raises:
        ValueError: If cloud configuration is incomplete or invalid.
    """
    global _client_instance, _client_mode

    if in_memory:
        return QdrantClient(":memory:")

    if storage_path is not None:
        return QdrantClient(path=str(storage_path))

    # Explicit cloud parameters take precedence
    if url is not None or api_key is not None:
        if not url or not api_key:
            missing = "api_key" if url else "url"
            raise ValueError(
                f"Both url and api_key must be provided for Qdrant Cloud client initialization. Missing {missing}."
            )
        clean_url = str(url).rstrip("/")
        if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            raise ValueError(f"Invalid Qdrant URL '{clean_url}'. URL must begin with 'http://' or 'https://'.")
        return QdrantClient(
            url=clean_url,
            api_key=api_key,
            timeout=timeout or QDRANT_TIMEOUT_SECONDS,
        )

    # Check centralized environment configuration
    cloud_url, cloud_api_key = get_qdrant_cloud_config()
    if cloud_url and cloud_api_key:
        if _client_instance is not None and _client_mode == "cloud":
            return _client_instance
        close_qdrant_client()
        logger.info("Initializing Qdrant client in cloud mode at URL: %s", cloud_url)
        _client_instance = QdrantClient(
            url=cloud_url,
            api_key=cloud_api_key,
            timeout=timeout or QDRANT_TIMEOUT_SECONDS,
        )
        _client_mode = "cloud"
        return _client_instance

    # Local embedded mode
    if _client_instance is not None and _client_mode == "local":
        return _client_instance
    close_qdrant_client()
    logger.info("Initializing Qdrant client in local embedded mode at: %s", QDRANT_STORAGE_DIR)
    _client_instance = QdrantClient(path=str(QDRANT_STORAGE_DIR))
    _client_mode = "local"
    return _client_instance


def close_qdrant_client() -> None:
    """Close the cached client instance if one exists."""
    global _client_instance, _client_mode
    if _client_instance is not None:
        try:
            _client_instance.close()
        except Exception:
            pass
        _client_instance = None
        _client_mode = None


def reset_qdrant_client() -> None:
    """Dispose and clear cached Qdrant client."""
    close_qdrant_client()


def generate_point_id(document_id: str, chunk_index: int) -> str:
    """
    Generate a deterministic, stable point ID using UUID5.

    Ensures that re-inserting or re-processing the same document and chunk
    produces the identical point ID, preventing duplicate points in Qdrant.
    """
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"aipdf://doc/{document_id}/chunk/{chunk_index}",
        )
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION_NAME,
    vector_size: int = DEFAULT_VECTOR_SIZE,
) -> None:
    """
    Ensure the Qdrant collection exists with the required vector dimension and Cosine distance.
    If the collection already exists, verifies its dimension and distance metric safely without deleting existing points.

    Args:
        client: QdrantClient instance.
        collection_name: Name of collection to check/create.
        vector_size: Expected dimension of embedding vectors.

    Raises:
        ValueError: If vector_size <= 0, or existing collection dimension or distance metric does not match.
    """
    if vector_size <= 0:
        raise ValueError("vector_size must be greater than 0")

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
    else:
        # Verify existing collection dimension and distance metric
        info = client.get_collection(collection_name)
        existing_size = info.config.params.vectors.size
        existing_distance = info.config.params.vectors.distance
        if existing_size != vector_size:
            raise ValueError(
                f"Collection '{collection_name}' already exists with vector size {existing_size}, "
                f"which does not match requested vector size {vector_size}."
            )
        if existing_distance != Distance.COSINE:
            raise ValueError(
                f"Collection '{collection_name}' already exists with distance metric '{existing_distance}', "
                f"which does not match required distance metric '{Distance.COSINE}'."
            )


def validate_vector(vector: Any, expected_dim: int | None = None) -> list[float]:
    """
    Validate that an embedding vector is a non-empty list of finite numbers.

    Args:
        vector: List of numeric values.
        expected_dim: Optional expected vector dimension.

    Returns:
        List of floats.

    Raises:
        ValueError: If vector is missing, contains non-numeric/infinite/NaN values,
                    or does not match expected_dim.
    """
    if vector is None or not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError("Vector must be a non-empty list of numbers.")

    cleaned_vec: list[float] = []
    for idx, v in enumerate(vector):
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(
                f"Vector contains invalid element at index {idx}: {v}. All elements must be finite numbers."
            )
        cleaned_vec.append(float(v))

    if expected_dim is not None and len(cleaned_vec) != expected_dim:
        raise ValueError(
            f"Vector dimension {len(cleaned_vec)} does not match expected dimension {expected_dim}."
        )

    return cleaned_vec


def store_chunks(
    client: QdrantClient,
    chunks: list[dict],
    document_id: str,
    filename: str | None = None,
    collection_name: str = QDRANT_COLLECTION_NAME,
) -> int:
    """
    Store chunk embeddings and associated metadata in Qdrant.

    Args:
        client: QdrantClient instance.
        chunks: List of chunk dictionaries, each containing:
                - 'embedding': list[float]
                - 'page_number': int
                - 'text': str
                - Optional 'chunk_index': int
        document_id: Unique document identifier string.
        filename: Optional source filename.
        collection_name: Qdrant collection name.

    Returns:
        Total number of points stored.

    Raises:
        ValueError: If document_id is missing or vectors/metadata are invalid.
    """
    if not document_id or not str(document_id).strip():
        raise ValueError("document_id must be a non-empty string.")

    if not chunks:
        return 0

    clean_doc_id = str(document_id).strip()
    safe_filename = filename.strip() if filename else ""

    # Validate first vector and determine batch dimension
    first_vec = validate_vector(chunks[0].get("embedding"))
    batch_dim = len(first_vec)

    # Ensure collection exists with this vector dimension
    ensure_collection(client, collection_name=collection_name, vector_size=batch_dim)

    points: list[PointStruct] = []
    for idx, chunk in enumerate(chunks):
        vec = validate_vector(chunk.get("embedding"), expected_dim=batch_dim)
        page_number = int(chunk.get("page_number", 1))
        text = str(chunk.get("text", "")).strip()
        chunk_index = int(chunk.get("chunk_index", idx))

        if not text:
            raise ValueError(f"Chunk at index {idx} has empty text.")

        point_id = generate_point_id(clean_doc_id, chunk_index)

        payload = {
            "document_id": clean_doc_id,
            "filename": safe_filename,
            "page_number": page_number,
            "text": text,
            "chunk_index": chunk_index,
        }

        points.append(
            PointStruct(
                id=point_id,
                vector=vec,
                payload=payload,
            )
        )

    new_point_ids = {p.id for p in points}

    client.upsert(
        collection_name=collection_name,
        points=points,
    )

    # After successfully upserting current points, remove any obsolete points
    # strictly belonging to this document_id (e.g. if re-indexed with fewer chunks)
    doc_filter = Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchValue(value=clean_doc_id),
            )
        ]
    )

    obsolete_point_ids: list[str | int] = []
    scroll_offset = None
    while True:
        existing_points, scroll_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=doc_filter,
            limit=1000,
            offset=scroll_offset,
            with_payload=False,
            with_vectors=False,
        )
        for pt in existing_points:
            if pt.id not in new_point_ids:
                obsolete_point_ids.append(pt.id)
        if scroll_offset is None:
            break

    if obsolete_point_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=obsolete_point_ids),
        )

    return len(points)


def search_chunks(
    client: QdrantClient,
    query_vector: list[float],
    top_k: int = 5,
    document_id: str | None = None,
    collection_name: str = QDRANT_COLLECTION_NAME,
    page_number: int | None = None,
) -> list[dict]:
    """
    Perform semantic vector search using cosine similarity.

    Args:
        client: QdrantClient instance.
        query_vector: Dense vector embedding for the search query.
        top_k: Maximum number of results to return (must be >= 1).
        document_id: Optional document filter to constrain search to a single document.
        collection_name: Target Qdrant collection.
        page_number: Optional page filter to constrain search strictly to a single page.

    Returns:
        List of dictionaries with document_id, filename, page_number, text, chunk_index, and score.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    clean_vector = validate_vector(query_vector)

    if not client.collection_exists(collection_name):
        return []

    # Validate dimension matches collection
    info = client.get_collection(collection_name)
    col_dim = info.config.params.vectors.size
    if len(clean_vector) != col_dim:
        raise ValueError(
            f"Query vector dimension {len(clean_vector)} does not match collection dimension {col_dim}."
        )

    must_conditions: list[FieldCondition] = []
    if document_id and str(document_id).strip():
        must_conditions.append(
            FieldCondition(
                key="document_id",
                match=MatchValue(value=str(document_id).strip()),
            )
        )
    if page_number is not None:
        must_conditions.append(
            FieldCondition(
                key="page_number",
                match=MatchValue(value=int(page_number)),
            )
        )

    query_filter: Filter | None = (
        Filter(must=must_conditions) if must_conditions else None
    )

    query_response = client.query_points(
        collection_name=collection_name,
        query=clean_vector,
        query_filter=query_filter,
        limit=top_k,
    )

    results: list[dict] = []
    for point in query_response.points:
        payload = point.payload or {}
        results.append(
            {
                "document_id": payload.get("document_id", ""),
                "filename": payload.get("filename") or None,
                "page_number": int(payload.get("page_number", 1)),
                "text": payload.get("text", ""),
                "chunk_index": int(payload.get("chunk_index", 0)),
                "score": float(point.score),
            }
        )

    return results


def search_chunks_batch(
    client: QdrantClient,
    query_vector: list[float],
    document_ids: list[str],
    k_per_doc: int = 5,
    similarity_threshold: float | None = None,
    collection_name: str = QDRANT_COLLECTION_NAME,
) -> dict[str, list[dict]]:
    """
    Perform batch semantic vector search across multiple documents using Qdrant's
    native query_batch_points API.

    Constructs one independent QueryRequest per selected document to mathematically
    guarantee per-document candidate coverage and prevent any single document from
    crowding out another during candidate retrieval.

    Args:
        client: QdrantClient instance.
        query_vector: Dense vector embedding for the search query.
        document_ids: List of unique document IDs to search across.
        k_per_doc: Maximum candidate chunks to retrieve per document (>= 1).
        similarity_threshold: Optional minimum cosine similarity score.
        collection_name: Target Qdrant collection.

    Returns:
        dict[str, list[dict]]: Dictionary mapping each document_id to its list of
        retrieved chunk dicts (ordered by score descending).
    """
    if not document_ids:
        return {}

    clean_ids = list(dict.fromkeys(str(d).strip() for d in document_ids if str(d).strip()))
    if not clean_ids:
        return {}

    clean_vector = validate_vector(query_vector)

    if not client.collection_exists(collection_name):
        return {doc_id: [] for doc_id in clean_ids}

    # Validate dimension matches collection
    info = client.get_collection(collection_name)
    col_dim = info.config.params.vectors.size
    if len(clean_vector) != col_dim:
        raise ValueError(
            f"Query vector dimension {len(clean_vector)} does not match collection dimension {col_dim}."
        )

    bounded_k = max(1, int(k_per_doc))

    requests: list[QueryRequest] = []
    for doc_id in clean_ids:
        req_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=doc_id),
                )
            ]
        )
        requests.append(
            QueryRequest(
                query=clean_vector,
                filter=req_filter,
                limit=bounded_k,
                with_payload=True,
                score_threshold=similarity_threshold if similarity_threshold is not None else None,
            )
        )

    batch_responses = client.query_batch_points(
        collection_name=collection_name,
        requests=requests,
    )

    results_by_doc: dict[str, list[dict]] = {doc_id: [] for doc_id in clean_ids}
    for doc_id, query_resp in zip(clean_ids, batch_responses):
        doc_chunks: list[dict] = []
        for point in query_resp.points:
            payload = point.payload or {}
            score = float(point.score)
            if similarity_threshold is not None and score < float(similarity_threshold):
                continue
            text = payload.get("text", "").strip()
            if not text:
                continue
            doc_chunks.append(
                {
                    "document_id": doc_id,
                    "filename": payload.get("filename") or None,
                    "page_number": int(payload.get("page_number", 1)),
                    "text": text,
                    "chunk_index": int(payload.get("chunk_index", 0)),
                    "score": score,
                    "point_id": str(point.id),
                }
            )
        results_by_doc[doc_id] = doc_chunks

    return results_by_doc



def get_document_chunks(
    client: QdrantClient,
    document_id: str,
    collection_name: str = QDRANT_COLLECTION_NAME,
    limit: int = 1000,
) -> list[dict]:
    """
    Retrieve all stored chunks for a specific document without performing vector search.

    Args:
        client: QdrantClient instance.
        document_id: Document ID to retrieve chunks for.
        collection_name: Target collection name.
        limit: Max chunks to retrieve.

    Returns:
        List of chunk dicts ordered by chunk_index.
    """
    if not document_id or not str(document_id).strip():
        return []

    if not client.collection_exists(collection_name):
        return []

    clean_doc_id = str(document_id).strip()
    doc_filter = Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchValue(value=clean_doc_id),
            )
        ]
    )

    points, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=doc_filter,
        limit=limit,
    )

    # Sort stably by chunk_index
    points.sort(key=lambda p: (p.payload or {}).get("chunk_index", 0))

    return [
        {
            "point_id": str(p.id),
            "document_id": (p.payload or {}).get("document_id", ""),
            "filename": (p.payload or {}).get("filename") or None,
            "page_number": int((p.payload or {}).get("page_number", 1)),
            "text": (p.payload or {}).get("text", ""),
            "chunk_index": int((p.payload or {}).get("chunk_index", 0)),
        }
        for p in points
    ]


def delete_document_chunks(
    client: QdrantClient,
    document_id: str,
    collection_name: str = QDRANT_COLLECTION_NAME,
) -> int:
    """
    Delete all stored vector points strictly belonging to document_id.
    Ensures safe, document-scoped deletion without modifying or deleting other documents.
    Returns the count of points deleted.
    """
    if not document_id or not str(document_id).strip():
        return 0

    if not client.collection_exists(collection_name):
        return 0

    clean_doc_id = str(document_id).strip()
    doc_filter = Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchValue(value=clean_doc_id),
            )
        ]
    )

    point_ids: list[str | int] = []
    scroll_offset = None
    while True:
        points, scroll_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=doc_filter,
            limit=1000,
            offset=scroll_offset,
            with_payload=False,
            with_vectors=False,
        )
        for pt in points:
            point_ids.append(pt.id)
        if scroll_offset is None:
            break

    if point_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=point_ids),
        )

    return len(point_ids)
