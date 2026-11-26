import { useState, useRef } from "react";

/**
 * Sidebar component managing PDF upload, backend connection status,
 * document metadata display, and vector indexing operations.
 */
export default function Sidebar({
  backendStatus,
  uploadedDoc,
  isUploading,
  uploadError,
  isIndexing,
  indexResult,
  indexError,
  documents = [],
  selectedDocIds = [],
  onUploadFile,
  onIndexDocument,
  onResetDocument,
  onToggleSelectDoc,
  onSelectAllDocs,
  onClearDocSelection,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [copiedId, setCopiedId] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = (file) => {
    if (file) {
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        alert("Only PDF files (.pdf) are supported.");
        return;
      }
      setSelectedFile(file);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleUploadSubmit = (e) => {
    e.preventDefault();
    if (selectedFile && !isUploading) {
      onUploadFile(selectedFile);
    }
  };

  const handleCopyDocId = () => {
    if (uploadedDoc?.document_id) {
      navigator.clipboard.writeText(uploadedDoc.document_id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    }
  };

  const formatFileSize = (bytes) => {
    if (!bytes) return "0 KB";
    const kb = bytes / 1024;
    return kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb.toFixed(1)} KB`;
  };

  return (
    <aside className="sidebar-container" aria-label="Document Management Sidebar">
      {/* App Header */}
      <div className="sidebar-header">
        <div className="logo-group">
          <div className="logo-icon">📄</div>
          <div>
            <h1 className="sidebar-title">AI PDF Chat</h1>
            <p className="sidebar-subtitle">Grounded Question Answering</p>
          </div>
        </div>

        {/* Backend Status Badge */}
        <div className="status-pill-wrapper">
          <div
            className={`status-pill status-${backendStatus.toLowerCase()}`}
            title={`Backend Status: ${backendStatus}`}
          >
            <span className="status-pulse-dot" />
            <span className="status-label">Backend: {backendStatus}</span>
          </div>
        </div>
      </div>

      <div className="sidebar-scroll-content">
        {/* Upload Section */}
        <section className="sidebar-section" aria-labelledby="upload-section-title">
          <div className="section-header-row">
            <h2 id="upload-section-title" className="section-heading">
              1. Document Upload
            </h2>
            {uploadedDoc && (
              <span className="step-complete-badge">✓ Uploaded</span>
            )}
          </div>

          {!uploadedDoc ? (
            <form onSubmit={handleUploadSubmit} className="upload-box-form">
              <div
                className={`dropzone ${isDragOver ? "dropzone-active" : ""} ${
                  selectedFile ? "dropzone-selected" : ""
                }`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    fileInputRef.current?.click();
                  }
                }}
                aria-label="Click or drag and drop a PDF file to select"
              >
                <input
                  type="file"
                  ref={fileInputRef}
                  accept=".pdf,application/pdf"
                  className="hidden-file-input"
                  onChange={(e) => handleFileSelect(e.target.files[0])}
                />
                <span className="dropzone-icon">📥</span>
                {selectedFile ? (
                  <div className="selected-file-meta">
                    <p className="selected-name" title={selectedFile.name}>
                      {selectedFile.name}
                    </p>
                    <span className="selected-size">
                      {formatFileSize(selectedFile.size)}
                    </span>
                  </div>
                ) : (
                  <div className="dropzone-text">
                    <p className="dropzone-main-text">
                      Click to choose or drag & drop PDF
                    </p>
                    <span className="dropzone-sub-text">
                      Strictly .pdf format up to 50 MB
                    </span>
                  </div>
                )}
              </div>

              {uploadError && (
                <div className="alert-box alert-error" role="alert">
                  <span className="alert-icon">⚠️</span>
                  <span>{uploadError}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={!selectedFile || isUploading}
                className="btn btn-primary btn-block"
              >
                {isUploading ? (
                  <>
                    <span className="spinner" />
                    <span>Uploading & Extracting...</span>
                  </>
                ) : (
                  "Upload Document"
                )}
              </button>
            </form>
          ) : (
            <div className="doc-summary-card">
              <div className="doc-info-row">
                <span className="doc-label">File</span>
                <span className="doc-val doc-name" title={uploadedDoc.filename}>
                  {uploadedDoc.filename}
                </span>
              </div>
              <div className="doc-info-row">
                <span className="doc-label">Pages</span>
                <span className="doc-val">{uploadedDoc.page_count} pages</span>
              </div>
              <div className="doc-info-row doc-id-row">
                <span className="doc-label">Doc ID</span>
                <div className="doc-id-group">
                  <code className="doc-id-code" title={uploadedDoc.document_id}>
                    {uploadedDoc.document_id.slice(0, 10)}...
                    {uploadedDoc.document_id.slice(-6)}
                  </code>
                  <button
                    type="button"
                    onClick={handleCopyDocId}
                    className="btn-icon"
                    title="Copy full Document ID"
                  >
                    {copiedId ? "✓" : "📋"}
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Indexing Section */}
        <section className="sidebar-section" aria-labelledby="index-section-title">
          <div className="section-header-row">
            <h2 id="index-section-title" className="section-heading">
              2. Vector Indexing
            </h2>
            {indexResult && (
              <span className="step-complete-badge">✓ Indexed</span>
            )}
          </div>

          {!uploadedDoc ? (
            <p className="section-placeholder-text">
              Upload a PDF document first to enable semantic indexing and vector storage.
            </p>
          ) : !indexResult ? (
            <div className="indexing-action-card">
              <p className="indexing-desc">
                Chunks document text, generates Google Gemini embeddings, and stores
                vectors in persistent Qdrant for semantic search.
              </p>

              {indexError && (
                <div className="alert-box alert-error" role="alert">
                  <span className="alert-icon">⚠️</span>
                  <span>{indexError}</span>
                </div>
              )}

              <button
                type="button"
                onClick={onIndexDocument}
                disabled={isIndexing}
                className="btn btn-emerald btn-block"
              >
                {isIndexing ? (
                  <>
                    <span className="spinner" />
                    <span>Indexing Chunks & Vectors...</span>
                  </>
                ) : (
                  "Index Document for RAG"
                )}
              </button>
              <p className="rate-limit-hint">
                💡 Powered by Gemini embeddings & Qdrant vector storage.
              </p>
            </div>
          ) : (
            <div className="indexed-summary-card">
              <div className="indexed-success-badge">
                <span className="check-icon">✓</span>
                <span>Ready for Grounded Chat</span>
              </div>
              <div className="doc-info-row">
                <span className="doc-label">Indexed Chunks</span>
                <span className="doc-val">
                  {indexResult.chunks_indexed} vectors
                </span>
              </div>
              <div className="doc-info-row">
                <span className="doc-label">Vector Store</span>
                <span className="doc-val">Qdrant (Cosine)</span>
              </div>
            </div>
          )}
        </section>

        {/* Multi-Document Selection Section (Module 9) */}
        <section className="sidebar-section multi-doc-section" aria-labelledby="multi-doc-section-title">
          <div className="section-header-row">
            <h2 id="multi-doc-section-title" className="section-heading">
              3. Document Selection
            </h2>
            <span className="multi-doc-count-badge">
              Selected: {selectedDocIds.length} / 10
            </span>
          </div>

          <div className="multi-doc-toolbar">
            <span className="helper-hint">Query 1 to 10 PDFs</span>
            <div className="multi-doc-actions">
              <button
                type="button"
                onClick={onSelectAllDocs}
                className="btn-link-action"
                title="Select all indexed documents (up to 10)"
              >
                Select All
              </button>
              <span>•</span>
              <button
                type="button"
                onClick={onClearDocSelection}
                className="btn-link-action"
                title="Clear document selection"
              >
                Clear
              </button>
            </div>
          </div>

          {documents.length === 0 ? (
            <p className="section-placeholder-text">
              No registered documents available. Upload and index PDFs to select them for chat.
            </p>
          ) : (
            <div className="multi-doc-list" role="group" aria-label="Available PDF documents for selection">
              {documents.map((doc) => {
                const isIndexed = doc.status === "indexed";
                const isSelected = selectedDocIds.includes(doc.id);
                const isLimitReached = !isSelected && selectedDocIds.length >= 10;

                return (
                  <div
                    key={doc.id}
                    className={`multi-doc-item ${isSelected ? "selected" : ""} ${
                      !isIndexed || isLimitReached ? "disabled" : ""
                    }`}
                    onClick={() => {
                      if (isIndexed && (!isLimitReached || isSelected)) {
                        onToggleSelectDoc(doc.id);
                      }
                    }}
                    role="checkbox"
                    aria-checked={isSelected}
                    tabIndex={isIndexed ? 0 : -1}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        if (isIndexed && (!isLimitReached || isSelected)) {
                          onToggleSelectDoc(doc.id);
                        }
                      }
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={isSelected}
                      disabled={!isIndexed || isLimitReached}
                      onChange={() => {}} // Handled by container click
                      className="multi-doc-checkbox"
                      aria-label={`Select ${doc.filename}`}
                    />
                    <div className="multi-doc-info">
                      <span className="multi-doc-filename" title={doc.filename}>
                        {doc.filename}
                      </span>
                      <div className="multi-doc-meta-row">
                        <span>{doc.page_count ? `${doc.page_count} pgs` : "PDF"}</span>
                        <span>•</span>
                        <span className={isIndexed ? "pill-indexed" : "pill-pending"}>
                          {isIndexed ? "Ready" : doc.status}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Reset / New Document Action */}
        {uploadedDoc && (
          <div className="reset-action-wrapper">
            <button
              type="button"
              onClick={() => {
                if (window.confirm("Switch to another PDF? Your current chat session will be cleared.")) {
                  setSelectedFile(null);
                  onResetDocument();
                }
              }}
              className="btn btn-secondary btn-block"
            >
              🔄 Upload Another PDF
            </button>
          </div>
        )}
      </div>

      {/* Footer Info */}
      <footer className="sidebar-footer">
        <span className="footer-tag">Groq LLM + Gemini Embeddings + Qdrant</span>
      </footer>
    </aside>
  );
}
