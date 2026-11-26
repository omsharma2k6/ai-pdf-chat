import { useState, useRef, useEffect } from "react";
import SourceCards from "./m7_SourceCards";

/**
 * ChatArea component rendering the grounded Q&A transcript,
 * prompt input, source citations, and suggested question starters.
 */
export default function ChatArea({
  uploadedDoc,
  _isDocumentIndexed,
  selectedDocIds = [],
  documents = [],
  messages,
  isAsking,
  askingError,
  onSendMessage,
  onClearChat,
}) {
  const [inputText, setInputText] = useState("");
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  const selectedDocs = documents.filter((d) => selectedDocIds.includes(d.id));
  const hasSelection = selectedDocs.length > 0;

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isAsking]);

  const handleSubmit = (e) => {
    e?.preventDefault();
    const cleanText = inputText.trim();
    if (!cleanText || isAsking || !hasSelection) return;
    onSendMessage(cleanText);
    setInputText("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleTextareaInput = (e) => {
    setInputText(e.target.value);
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
  };

  const handleSuggestionClick = (question) => {
    if (!isAsking && hasSelection) {
      onSendMessage(question);
    }
  };

  const suggestedQuestions = selectedDocs.length > 1
    ? [
        "Compare the main methodologies and approaches used across these documents.",
        "What key findings or evaluation results differ between these papers?",
        "Summarize the complementary strengths and limitations of these documents.",
        "Synthesize the shared conclusions drawn by the authors.",
      ]
    : [
        "What are the three main components of the PIER-QA system, and what does each component do?",
        "According to the paper's Table 1, which system and LLM combination achieved the highest reported similarity score, and what was that score?",
        "Summarize the key objectives and main findings of this research paper.",
        "What are the stated limitations of this system?",
      ];

  let headerTitle = "No Document Selected";
  let headerSubtitle = "";
  if (selectedDocs.length === 1) {
    headerTitle = selectedDocs[0].filename;
  } else if (selectedDocs.length > 1) {
    headerTitle = `Multi-Document (${selectedDocs.length} PDFs Selected)`;
    headerSubtitle = selectedDocs.map((d) => d.filename).join(", ");
  } else if (uploadedDoc) {
    headerTitle = uploadedDoc.filename;
  }

  return (
    <section className="chat-container" aria-label="PDF Question Answering Chat">
      {/* Chat Area Header */}
      <header className="chat-header">
        <div className="chat-header-info">
          <div className="active-doc-badge">
            <span className="doc-type-icon">{selectedDocs.length > 1 ? "📚" : "📑"}</span>
            <span className="active-doc-title" title={headerSubtitle || headerTitle}>
              {headerTitle}
            </span>
          </div>

          {hasSelection && (
            <span className="index-status-pill pill-indexed">
              {selectedDocs.length > 1
                ? `✓ ${selectedDocs.length} PDFs Active`
                : "✓ Ready for Q&A"}
            </span>
          )}
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            onClick={onClearChat}
            className="btn-clear-chat"
            title="Clear current session transcript"
          >
            Clear Chat
          </button>
        )}
      </header>

      {/* Transcript Messages Container */}
      <div className="chat-transcript">
        {!hasSelection ? (
          <div className="empty-state-card">
            <div className="empty-state-icon">📖</div>
            <h2 className="empty-state-title">Select Documents to Begin</h2>
            <p className="empty-state-desc">
              Select 1 to 10 indexed PDF documents in the sidebar to ask questions, compare approaches, or extract facts with grounded citations.
            </p>

            <div className="workflow-steps-grid">
              <div className="workflow-step step-active">
                <span className="step-num">1</span>
                <strong>Select PDFs</strong>
                <p>Choose 1 to 10 indexed documents from sidebar</p>
              </div>
              <div className="workflow-step">
                <span className="step-num">2</span>
                <strong>Ask Questions</strong>
                <p>Query across multiple documents simultaneously</p>
              </div>
              <div className="workflow-step">
                <span className="step-num">3</span>
                <strong>Verified Sources</strong>
                <p>Sources tagged by document and page number</p>
              </div>
            </div>
          </div>
        ) : messages.length === 0 ? (
          <div className="welcome-chat-card">
            <div className="welcome-icon">{selectedDocs.length > 1 ? "📚" : "💬"}</div>
            <h2 className="welcome-title">
              {selectedDocs.length > 1
                ? `Ready to query ${selectedDocs.length} documents!`
                : "Document Ready for Questions!"}
            </h2>
            <p className="welcome-subtitle">
              {selectedDocs.length > 1 ? (
                <>
                  Querying across: <strong>{selectedDocs.map((d) => d.filename).join(", ")}</strong>.
                  All answers are strictly grounded in retrieved excerpts with verified document and page attributions.
                </>
              ) : (
                <>
                  Ask anything about <strong>{selectedDocs[0].filename}</strong> ({selectedDocs[0].page_count || "?"} pages).
                  All answers are strictly grounded in retrieved passages with verified source citations.
                </>
              )}
            </p>

            <div className="suggestions-section">
              <span className="suggestions-label">Try asking:</span>
              <div className="suggestions-grid">
                {suggestedQuestions.map((q, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className="suggestion-chip"
                    onClick={() => handleSuggestionClick(q)}
                  >
                    "{q}"
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="messages-stream">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`message-row message-${msg.role}`}
                role="article"
                aria-label={`${msg.role === "user" ? "User question" : "Assistant answer"}`}
              >
                <div className="message-avatar">
                  {msg.role === "user" ? "👤" : "⚡"}
                </div>

                <div className="message-bubble-wrapper">
                  <div className="message-bubble-meta">
                    <span className="sender-name">
                      {msg.role === "user" ? "You" : "AI Assistant"}
                    </span>
                    {msg.model && (
                      <span className="model-tag" title={`Generated by ${msg.model}`}>
                        {msg.model}
                      </span>
                    )}
                    {msg.hasContext !== undefined && (
                      <span
                        className={`grounding-tag ${
                          msg.hasContext ? "grounded-tag" : "no-context-tag"
                        }`}
                      >
                        {msg.hasContext ? "✓ Grounded" : "⚠️ No Direct Context"}
                      </span>
                    )}
                    <span className="message-time">{msg.timestamp}</span>
                  </div>

                  <div className="message-body">
                    {msg.text.split("\n\n").map((para, pIdx) => (
                      <p key={pIdx} className="message-paragraph">
                        {para}
                      </p>
                    ))}
                  </div>

                  {/* Grounded Source Citations */}
                  {msg.sources && msg.sources.length > 0 && (
                    <SourceCards sources={msg.sources} />
                  )}
                </div>
              </div>
            ))}

            {/* In-Flight Typing / Generation Indicator */}
            {isAsking && (
              <div className="message-row message-assistant" aria-live="polite">
                <div className="message-avatar">⚡</div>
                <div className="message-bubble-wrapper">
                  <div className="thinking-bubble">
                    <span className="pulsing-dot" />
                    <span className="pulsing-dot" />
                    <span className="pulsing-dot" />
                    <span className="thinking-text">
                      Searching document & generating answer...
                    </span>
                  </div>
                </div>
              </div>
            )}

            {askingError && (
              <div className="chat-error-banner" role="alert">
                <span className="alert-icon">⚠️</span>
                <span>{askingError}</span>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Chat Prompt Input Bar */}
      <footer className="chat-footer">
        <form onSubmit={handleSubmit} className="chat-input-form">
          <div className="input-bar-container">
            <textarea
              ref={textareaRef}
              rows={1}
              value={inputText}
              onChange={handleTextareaInput}
              onKeyDown={handleKeyDown}
              disabled={!hasSelection || isAsking}
              placeholder={
                !hasSelection
                  ? "Select at least 1 indexed document in the sidebar to ask questions..."
                  : selectedDocs.length > 1
                  ? `Ask a grounded question across ${selectedDocs.length} selected PDFs... (Press Enter to send)`
                  : "Ask a grounded question about this PDF... (Press Enter to send)"
              }
              className="chat-textarea"
              aria-label="Ask a question about the selected documents"
            />

            <button
              type="submit"
              disabled={!inputText.trim() || !hasSelection || isAsking}
              className="btn-send"
              aria-label="Send question"
              title="Send question (Enter)"
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <line x1="22" y1="2" x2="11" y2="13" />
                <polygon points="22 2 15 22 11 13 2 9 22 2" />
              </svg>
            </button>
          </div>

          <div className="input-helper-bar">
            <span className="helper-hint">
              Press <strong>Enter</strong> to send, <strong>Shift + Enter</strong> for a new line.
            </span>
            <span className="helper-guard">
              🛡️ Anti-hallucination prompt safeguards active
            </span>
          </div>
        </form>
      </footer>
    </section>
  );
}
