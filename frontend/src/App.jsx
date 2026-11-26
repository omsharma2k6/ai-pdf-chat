import { useState, useEffect, useCallback } from "react";
import Sidebar from "./components/m7_Sidebar";
import ChatArea from "./components/m7_ChatArea";
import {
  checkBackendHealth,
  uploadPdfDocument,
  indexDocument,
  fetchDocuments,
  askQuestion,
  askMultipleDocuments,
} from "./m7_api";
import "./App.css";

/**
 * Main application component for AI PDF Chat System.
 * Coordinates document upload, vector indexing, multi-document selection,
 * and grounded multi-document chat pipelines.
 */
function App() {
  // Backend health status state
  const [backendStatus, setBackendStatus] = useState("Checking...");

  // Registered documents from PostgreSQL (Module 8 & 9)
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);

  // Single-document upload/indexing active state (Module 7 backward compatibility)
  const [uploadedDoc, setUploadedDoc] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);

  // Document indexing state
  const [isIndexing, setIsIndexing] = useState(false);
  const [indexResult, setIndexResult] = useState(null);
  const [indexError, setIndexError] = useState(null);

  // Chat conversation state
  const [messages, setMessages] = useState([]);
  const [isAsking, setIsAsking] = useState(false);
  const [askingError, setAskingError] = useState(null);

  // Function to load all documents from PostgreSQL
  const loadDocuments = useCallback(async () => {
    try {
      const res = await fetchDocuments(0, 100);
      if (res?.documents) {
        setDocuments(res.documents);
        // Ensure selectedDocIds only contains documents that still exist
        const activeIds = new Set(res.documents.map((d) => d.id));
        setSelectedDocIds((prev) => {
          const valid = prev.filter((id) => activeIds.has(id));
          // If no documents were selected, auto-select indexed documents up to 10
          if (valid.length === 0) {
            const indexed = res.documents
              .filter((d) => d.status === "indexed")
              .slice(0, 10)
              .map((d) => d.id);
            return indexed;
          }
          return valid;
        });
      }
    } catch {
      // Backend not yet ready or polling
    }
  }, []);

  // Health check polling and document loading
  useEffect(() => {
    let isMounted = true;
    const runCheck = async () => {
      try {
        const res = await checkBackendHealth();
        if (isMounted) {
          const isConnected = res?.status === "ok";
          setBackendStatus(isConnected ? "Connected" : "Disconnected");
          if (isConnected) {
            loadDocuments();
          }
        }
      } catch {
        if (isMounted) {
          setBackendStatus("Disconnected");
        }
      }
    };

    runCheck();
    const timer = setInterval(runCheck, 5000);
    return () => {
      isMounted = false;
      clearInterval(timer);
    };
  }, [loadDocuments]);

  // Document selection toggling (enforces max 10)
  const handleToggleSelectDoc = (docId) => {
    setSelectedDocIds((prev) => {
      if (prev.includes(docId)) {
        return prev.filter((id) => id !== docId);
      }
      if (prev.length >= 10) {
        return prev;
      }
      return [...prev, docId];
    });
  };

  // Select all indexed documents (capped at 10)
  const handleSelectAllDocs = () => {
    const indexedIds = documents
      .filter((d) => d.status === "indexed")
      .slice(0, 10)
      .map((d) => d.id);
    setSelectedDocIds(indexedIds);
  };

  // Clear document selection
  const handleClearDocSelection = () => {
    setSelectedDocIds([]);
  };

  // Handler for uploading a PDF document
  const handleUploadFile = async (file) => {
    setIsUploading(true);
    setUploadError(null);
    setIndexResult(null);
    setIndexError(null);

    try {
      const data = await uploadPdfDocument(file);
      setUploadedDoc({
        filename: data.filename,
        page_count: data.page_count,
        document_id: data.document_id,
      });
      await loadDocuments();
    } catch (err) {
      setUploadError(err.message || "Failed to upload document.");
    } finally {
      setIsUploading(false);
    }
  };

  // Handler for indexing the uploaded document
  const handleIndexDocument = async () => {
    if (!uploadedDoc?.document_id || isIndexing) return;

    setIsIndexing(true);
    setIndexError(null);

    try {
      const data = await indexDocument(uploadedDoc.document_id);
      setIndexResult({
        chunks_indexed: data.chunks_indexed,
        document_id: data.document_id,
        filename: data.filename,
      });
      await loadDocuments();
      // Auto-select the newly indexed document if room in selectedDocIds
      setSelectedDocIds((prev) => {
        if (!prev.includes(data.document_id) && prev.length < 10) {
          return [...prev, data.document_id];
        }
        return prev;
      });
    } catch (err) {
      setIndexError(err.message || "Failed to index document.");
    } finally {
      setIsIndexing(false);
    }
  };

  // Handler for sending a question in the chat
  const handleSendMessage = async (questionText) => {
    const cleanText = questionText ? questionText.trim() : "";
    if (!cleanText || isAsking || selectedDocIds.length === 0) return;

    const userMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      text: cleanText,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsAsking(true);
    setAskingError(null);

    try {
      let response;
      if (selectedDocIds.length === 1) {
        // Query single document
        response = await askQuestion(cleanText, selectedDocIds[0], 5);
      } else {
        // Query multi-document
        response = await askMultipleDocuments(cleanText, selectedDocIds, 5);
      }

      const rawAnswer = response && typeof response.answer === "string" ? response.answer.trim() : "";
      const displayAnswer = rawAnswer.length > 0
        ? rawAnswer
        : "The AI model returned an empty response. This may occur if the completion token limit was reached during reasoning.";

      const assistantMessage = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        text: displayAnswer,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        hasContext: Boolean(response.has_context),
        sources: Array.isArray(response.sources) ? response.sources : [],
        model: response.model || "openai/gpt-oss-20b",
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      setAskingError(err.message || "Failed to generate answer.");
    } finally {
      setIsAsking(false);
    }
  };

  // Reset current document and chat state
  const handleResetDocument = () => {
    setUploadedDoc(null);
    setIndexResult(null);
    setUploadError(null);
    setIndexError(null);
    setAskingError(null);
  };

  // Clear chat transcript only
  const handleClearChat = () => {
    setMessages([]);
    setAskingError(null);
  };

  const isDocumentIndexed = Boolean(uploadedDoc && indexResult);

  return (
    <div className="app-layout">
      {/* Sidebar: Document Upload, Indexing & Multi-Doc Selection */}
      <Sidebar
        backendStatus={backendStatus}
        uploadedDoc={uploadedDoc}
        isUploading={isUploading}
        uploadError={uploadError}
        isIndexing={isIndexing}
        indexResult={indexResult}
        indexError={indexError}
        documents={documents}
        selectedDocIds={selectedDocIds}
        onUploadFile={handleUploadFile}
        onIndexDocument={handleIndexDocument}
        onResetDocument={handleResetDocument}
        onToggleSelectDoc={handleToggleSelectDoc}
        onSelectAllDocs={handleSelectAllDocs}
        onClearDocSelection={handleClearDocSelection}
      />

      {/* Main Content Area: Multi-Doc Chat and Sources */}
      <main className="main-content-panel">
        <ChatArea
          uploadedDoc={uploadedDoc}
          isDocumentIndexed={isDocumentIndexed}
          selectedDocIds={selectedDocIds}
          documents={documents}
          messages={messages}
          isAsking={isAsking}
          askingError={askingError}
          onSendMessage={handleSendMessage}
          onClearChat={handleClearChat}
        />
      </main>
    </div>
  );
}

export default App;
