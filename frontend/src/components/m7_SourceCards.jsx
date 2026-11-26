import { useState } from "react";

/**
 * Component to display grounded source chunks retrieved from Qdrant.
 * Accurately displays filename, page number, chunk index, similarity score, and excerpt text.
 *
 * @param {{ sources: Array }} props
 */
export default function SourceCards({ sources }) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [expandedChunks, setExpandedChunks] = useState({});

  if (!sources || sources.length === 0) {
    return null;
  }

  const toggleChunkExpand = (idx) => {
    setExpandedChunks((prev) => ({
      ...prev,
      [idx]: !prev[idx],
    }));
  };

  return (
    <div className="source-cards-wrapper" aria-label="Grounded document sources">
      <button
        type="button"
        className="source-toggle-btn"
        onClick={() => setIsExpanded(!isExpanded)}
        aria-expanded={isExpanded}
      >
        <span className="source-icon">📚</span>
        <span className="source-toggle-text">
          {sources.length} Grounded Source{sources.length > 1 ? "s" : ""} Used
        </span>
        <span className={`source-chevron ${isExpanded ? "chevron-open" : ""}`}>
          ▼
        </span>
      </button>

      {isExpanded && (
        <div className="sources-container">
          {sources.map((source, idx) => {
            const isChunkOpen = !!expandedChunks[idx];
            const textContent = source.text || "";
            const isLong = textContent.length > 220;
            const displayText = isLong && !isChunkOpen
              ? `${textContent.slice(0, 220)}...`
              : textContent;

            return (
              <div key={idx} className="source-card">
                <div className="source-card-header">
                  <div className="source-badges">
                    {source.filename && (
                      <span className="source-badge file-badge" title={`Document: ${source.filename}`}>
                        📄 {source.filename}
                      </span>
                    )}
                    <span className="source-badge page-badge">
                      Page {source.page_number}
                    </span>
                    <span className="source-badge chunk-badge">
                      Chunk #{source.chunk_index}
                    </span>
                    {typeof source.score === "number" && (
                      <span className="source-badge score-badge" title="Cosine similarity score">
                        Score: {source.score.toFixed(4)}
                      </span>
                    )}
                  </div>
                </div>

                <div className="source-excerpt">
                  <blockquote className="source-blockquote">
                    "{displayText}"
                  </blockquote>
                  {isLong && (
                    <button
                      type="button"
                      className="chunk-expand-link"
                      onClick={() => toggleChunkExpand(idx)}
                    >
                      {isChunkOpen ? "Show less" : "Show full text"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
