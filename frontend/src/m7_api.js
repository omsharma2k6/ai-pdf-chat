import { upload } from "@vercel/blob/client";

/**
 * Centralized API client for AI PDF Chat System.
 * Connects the React frontend to the FastAPI backend endpoints.
 * Never stores or transmits provider API keys (Groq, Gemini, Mistral).
 */

const API_BASE_URL = (typeof import.meta !== "undefined" && import.meta.env && import.meta.env.VITE_API_BASE_URL) || "http://127.0.0.1:8000";

/**
 * Helper to parse backend error responses and generate user-friendly error messages.
 *
 * @param {Response} response - Fetch API Response object
 * @returns {Promise<string>} Detailed error message
 */
async function parseErrorMessage(response) {
  try {
    const errorData = await response.json();
    if (errorData && errorData.detail) {
      if (typeof errorData.detail === "string") {
        return errorData.detail;
      }
      if (Array.isArray(errorData.detail)) {
        return errorData.detail.map((err) => err.msg || JSON.stringify(err)).join(", ");
      }
      return JSON.stringify(errorData.detail);
    }
  } catch {
    // If response is not JSON
  }
  return `Server returned HTTP ${response.status} (${response.statusText || "Error"})`;
}

/**
 * Check backend health status via GET /health.
 *
 * @returns {Promise<{ status: string, message: string }>}
 */
export async function checkBackendHealth() {
  const url = `${API_BASE_URL}/health`;
  try {
    const response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      if (!data || typeof data !== "object") {
        throw new Error("Malformed data structure returned by backend server.");
      }
      return data;
    }
    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Cannot connect to backend at ${API_BASE_URL}. Ensure the server is running.`);
    }
    throw error;
  }
}

/**
 * Check active PDF upload configuration (local filesystem vs Vercel Blob).
 *
 * @returns {Promise<{ storage_mode: string, direct_upload: boolean, upload_url?: string, client_token?: string }>}
 */
export async function getUploadConfig() {
  const url = `${API_BASE_URL}/documents/upload-config`;
  try {
    const response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (response.ok) {
      return await response.json();
    }
  } catch {
    // Default to local mode if endpoint unreachable
  }
  return { storage_mode: "local", direct_upload: false };
}

/**
 * Register a document uploaded directly to Vercel Blob via POST /documents/register.
 *
 * @param {string} blobUrl - Public HTTPS URL of the PDF in Vercel Blob
 * @param {string} filename - Original filename of the uploaded PDF
 * @returns {Promise<{ document_id: string, filename: string, page_count: number, pages: Array }>}
 */
export async function registerBlobDocument(blobUrl, filename) {
  const url = `${API_BASE_URL}/documents/register`;
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ blob_url: blobUrl, filename: filename }),
  });

  if (response.ok) {
    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error("Invalid response format received from backend server.");
    }
    return data;
  }

  const errorMsg = await parseErrorMessage(response);
  throw new Error(errorMsg);
}

/**
 * Upload a PDF document via direct Vercel Blob upload (cloud mode) or POST /documents/upload (local mode).
 *
 * @param {File} file - PDF file selected by user
 * @returns {Promise<{ document_id: string, filename: string, page_count: number, pages: Array }>}
 */
export async function uploadPdfDocument(file) {
  if (!file) {
    throw new Error("No PDF file provided for upload.");
  }
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    throw new Error("Invalid file type. Only PDF documents (.pdf) are supported.");
  }

  // Attempt direct cloud upload if Vercel Blob is active and configured
  try {
    const config = await getUploadConfig();
    if (config?.storage_mode === "vercel_blob" && config?.direct_upload) {
      const handlerUrl = config.upload_handler_url
        ? (config.upload_handler_url.startsWith("http") ? config.upload_handler_url : `${API_BASE_URL}${config.upload_handler_url}`)
        : `${API_BASE_URL}/documents/blob-upload-handler`;

      const blob = await upload(file.name, file, {
        access: "public",
        handleUploadUrl: handlerUrl,
      });

      if (blob?.url) {
        return await registerBlobDocument(blob.url, file.name);
      }
    }
  } catch (cloudErr) {
    // If direct cloud upload fails, log warning and gracefully fall back to local multipart upload
    console.warn("Direct blob upload failed or unconfigured, falling back to local server upload:", cloudErr);
  }

  const url = `${API_BASE_URL}/documents/upload`;
  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(url, {
      method: "POST",
      body: formData,
    });

    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      if (!data || typeof data !== "object") {
        throw new Error("Malformed data structure returned by backend server.");
      }
      return data;
    }

    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Failed to upload PDF: Backend server is unreachable at ${API_BASE_URL}.`);
    }
    throw error;
  }
}


/**
 * Trigger RAG indexing for an uploaded PDF via POST /rag/index.
 * Extracts text, generates Gemini embeddings, and upserts to Qdrant.
 *
 * @param {string} documentId - Unique content-based document ID
 * @param {number} [chunkSize=1000] - Character size per chunk
 * @param {number} [chunkOverlap=150] - Character overlap between chunks
 * @returns {Promise<{ status: string, document_id: string, filename: string, chunks_indexed: number }>}
 */
export async function indexDocument(documentId, chunkSize = 1000, chunkOverlap = 150) {
  if (!documentId || !documentId.trim()) {
    throw new Error("Document ID is required to initiate indexing.");
  }

  const url = `${API_BASE_URL}/rag/index`;
  const payload = {
    document_id: documentId.trim(),
    chunk_size: chunkSize,
    chunk_overlap: chunkOverlap,
  };

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      if (!data || typeof data !== "object") {
        throw new Error("Malformed data structure returned by backend server.");
      }
      return data;
    }

    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Failed to index document: Backend server is unreachable at ${API_BASE_URL}.`);
    }
    throw error;
  }
}

/**
 * Ask a grounded question against an indexed document via POST /rag/ask.
 *
 * @param {string} question - User question text
 * @param {string} [documentId] - Optional document ID to scope retrieval
 * @param {number} [topK=5] - Number of chunks to retrieve
 * @param {number|null} [similarityThreshold=null] - Optional minimum similarity score
 * @returns {Promise<{ status: string, answer: string, document_id: string|null, has_context: boolean, sources: Array, model: string }>}
 */
export async function askQuestion(question, documentId = null, topK = 5, similarityThreshold = null) {
  const cleanQuestion = question ? question.trim() : "";
  if (!cleanQuestion) {
    throw new Error("Question text cannot be empty.");
  }

  const url = `${API_BASE_URL}/rag/ask`;
  const payload = {
    question: cleanQuestion,
    top_k: topK,
  };

  if (documentId && documentId.trim()) {
    payload.document_id = documentId.trim();
  }
  if (similarityThreshold !== null && similarityThreshold !== undefined) {
    payload.similarity_threshold = similarityThreshold;
  }

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      if (!data || typeof data !== "object") {
        throw new Error("Malformed data structure returned by backend server.");
      }
      return data;
    }

    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Failed to ask question: Backend server is unreachable at ${API_BASE_URL}.`);
    }
    throw error;
  }
}

/**
 * Fetch list of registered documents from PostgreSQL via GET /documents.
 *
 * @param {number} [skip=0]
 * @param {number} [limit=100]
 * @returns {Promise<{ status: string, total: number, skip: number, limit: number, documents: Array }>}
 */
export async function fetchDocuments(skip = 0, limit = 100) {
  const url = `${API_BASE_URL}/documents?skip=${skip}&limit=${limit}`;
  try {
    const response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      return data;
    }

    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Failed to fetch documents: Backend server is unreachable at ${API_BASE_URL}.`);
    }
    throw error;
  }
}

/**
 * Ask a grounded question across multiple indexed documents via POST /rag/ask-multiple.
 *
 * @param {string} question - User question text
 * @param {Array<string>} documentIds - List of 1 to 10 indexed document IDs
 * @param {number} [topK=5] - Number of chunks to retrieve
 * @param {number|null} [similarityThreshold=null] - Optional minimum similarity score
 * @returns {Promise<{ status: string, answer: string, document_ids: Array, contributing_document_ids: Array, unrepresented_document_ids: Array, has_context: boolean, sources: Array, model: string }>}
 */
export async function askMultipleDocuments(
  question,
  documentIds = [],
  topK = 5,
  similarityThreshold = null
) {
  const cleanQuestion = question ? question.trim() : "";
  if (!cleanQuestion) {
    throw new Error("Question text cannot be empty.");
  }
  if (!Array.isArray(documentIds) || documentIds.length === 0) {
    throw new Error("At least one document must be selected to ask questions.");
  }

  const url = `${API_BASE_URL}/rag/ask-multiple`;
  const payload = {
    question: cleanQuestion,
    document_ids: documentIds,
    top_k: topK,
  };

  if (similarityThreshold !== null && similarityThreshold !== undefined) {
    payload.similarity_threshold = similarityThreshold;
  }

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (response.ok) {
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid response format received from backend server.");
      }
      if (!data || typeof data !== "object") {
        throw new Error("Malformed data structure returned by backend server.");
      }
      return data;
    }

    const errorMsg = await parseErrorMessage(response);
    throw new Error(errorMsg);
  } catch (error) {
    if (error.name === "TypeError" && error.message.includes("fetch")) {
      throw new Error(`Failed to query multiple documents: Backend server is unreachable at ${API_BASE_URL}.`);
    }
    throw error;
  }
}

export { API_BASE_URL };
