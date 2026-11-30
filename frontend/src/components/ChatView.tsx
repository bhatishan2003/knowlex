import { useEffect, useRef, useState } from "react";
import {
  Bot,
  ChevronDown,
  ChevronUp,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import type { ChatMessage, ChatSession, Citation, PaperSummary, RetrievalMode } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";

const STORAGE_KEY = "knowlex_chat_sessions_v1";

function createNewSession(): ChatSession {
  const now = new Date().toISOString();
  return {
    id: crypto.randomUUID(),
    title: "New Research Chat",
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as ChatSession[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore storage errors
  }
  return [createNewSession()];
}

function formatPages(start?: number | null, end?: number | null): string {
  if (start && end && start !== end) return `pp. ${start}–${end}`;
  if (start) return `p. ${start}`;
  return "p. ?";
}

function CitationList({ citations }: { citations: Citation[] }) {
  const [openIdx, setOpenIdx] = useState<number | null>(1);

  if (!citations.length) return null;
  return (
    <div className="citations-section">
      <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--text-muted)" }}>
        Sources & Citations ({citations.length})
      </div>
      {citations.map((c) => {
        const isOpen = openIdx === c.citation_index;
        return (
          <div key={`${c.citation_index}_${c.paper_id}`} className="citation-card">
            <div
              className="citation-header"
              onClick={() => setOpenIdx(isOpen ? null : c.citation_index)}
            >
              <span>
                <span style={{ color: "var(--cyan)" }}>[{c.citation_index}]</span>{" "}
                {c.paper_title || c.paper_id}{" "}
                <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>
                  ({c.year ?? "n.d."} • {formatPages(c.page_start, c.page_end)})
                </span>
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
                <span className="tag accent">Score {c.score.toFixed(2)}</span>
                {isOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
              </span>
            </div>
            {isOpen && (
              <div style={{ marginTop: "0.45rem" }}>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                  <strong>Section:</strong> {c.section_path || c.section_heading} •{" "}
                  <strong>Authors:</strong> {c.authors?.join(", ") || "Unknown"}
                </div>
                <div className="citation-excerpt">{c.excerpt}</div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function ChatView({ papers }: { papers: PaperSummary[] }) {
  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);
  const [activeId, setActiveId] = useState<string>(() => loadSessions()[0].id);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [topK, setTopK] = useState(5);
  const [selectedPaperId, setSelectedPaperId] = useState<string>("");
  const bottomRef = useRef<HTMLDivElement>(null);

  const activeSession = sessions.find((s) => s.id === activeId) || sessions[0];

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch {
      // ignore quota errors
    }
  }, [sessions]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.messages.length, loading]);

  function handleNewChat() {
    const fresh = createNewSession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    setInput("");
  }

  function handleDeleteChat(id: string, e: React.MouseEvent) {
    e.stopPropagation();
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createNewSession();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (activeId === id) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
  }

  async function sendMessage(textOverride?: string) {
    const question = (textOverride ?? input).trim();
    if (!question || loading || !activeSession) return;

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
      createdAt: new Date().toISOString(),
    };

    const targetSessionId = activeSession.id;
    setInput("");
    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetSessionId
          ? {
              ...s,
              title: s.messages.length === 0 ? question.slice(0, 48) : s.title,
              updatedAt: new Date().toISOString(),
              messages: [...s.messages, userMsg],
            }
          : s
      )
    );

    setLoading(true);
    try {
      const res = await api.ask({
        question,
        top_k: topK,
        paper_ids: selectedPaperId ? [selectedPaperId] : null,
        retrieval_mode: retrievalMode,
      });

      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: res.answer,
        createdAt: new Date().toISOString(),
        modelUsed: res.model_used,
        retrievalMode: res.retrieval_mode,
        subQueries: res.sub_queries,
        hydeUsed: res.hyde_used,
        contextStats: res.context_stats,
        citations: res.citations,
      };

      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetSessionId
            ? { ...s, updatedAt: new Date().toISOString(), messages: [...s.messages, assistantMsg] }
            : s
        )
      );
    } catch (err) {
      const errMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: `**Request failed:** ${err instanceof Error ? err.message : "Unknown error"}`,
        createdAt: new Date().toISOString(),
        error: "failed",
      };
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetSessionId
            ? { ...s, updatedAt: new Date().toISOString(), messages: [...s.messages, errMsg] }
            : s
        )
      );
    } finally {
      setLoading(false);
    }
  }

  const starters = [
    "How does Scaled Dot-Product Attention work?",
    "Compare LoRA and QLoRA in terms of memory efficiency.",
    "How does FlashAttention reduce HBM memory overhead?",
  ];

  return (
    <div className="chat-layout">
      {/* Left Chat History Sidebar */}
      <aside className="chat-sidebar">
        <button className="new-chat-btn" onClick={handleNewChat}>
          <MessageSquarePlus size={17} />
          New Chat
        </button>

        <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", padding: "0 0.2rem" }}>
          CHAT HISTORY ({sessions.length})
        </div>

        <div className="chat-list">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`chat-item ${s.id === activeSession.id ? "active" : ""}`}
              onClick={() => setActiveId(s.id)}
              title={s.title}
            >
              <div className="chat-item-main">
                <div className="chat-item-title">{s.title}</div>
                <div className="chat-item-meta">
                  {s.messages.length} msg{s.messages.length === 1 ? "" : "s"}
                </div>
              </div>
              <button
                className="icon-btn-danger"
                onClick={(e) => handleDeleteChat(s.id, e)}
                title="Delete chat"
                aria-label={`Delete chat ${s.title}`}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Main Visible Chat Area */}
      <section className="chat-main">
        <div className="chat-messages">
          {activeSession.messages.length === 0 ? (
            <div className="chat-empty">
              <div
                className="brand-icon"
                style={{ width: 48, height: 48, margin: "0 auto 1rem", borderRadius: 14 }}
              >
                <Sparkles size={24} />
              </div>
              <h2 style={{ margin: "0 0 0.4rem" }}>Ask Knowlex Research Assistant</h2>
              <p style={{ color: "var(--text-muted)", margin: 0, fontSize: "0.94rem" }}>
                Hybrid semantic + BM25 search over your indexed research papers with traceable
                section & page citations.
              </p>
              <div className="starter-grid">
                {starters.map((q) => (
                  <button key={q} className="starter-card" onClick={() => sendMessage(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            activeSession.messages.map((msg) =>
              msg.role === "user" ? (
                <div key={msg.id} className="msg-row user">
                  <div className="msg-bubble-user">{msg.content}</div>
                </div>
              ) : (
                <div key={msg.id} className="msg-row">
                  <div className="msg-avatar">
                    <Bot size={18} />
                  </div>
                  <div className="msg-card-assistant">
                    {(msg.modelUsed || msg.retrievalMode) && (
                      <div className="msg-meta-bar">
                        {msg.modelUsed && <span className="tag accent">{msg.modelUsed}</span>}
                        {msg.retrievalMode && <span className="tag">{msg.retrievalMode}</span>}
                        {msg.hydeUsed && <span className="tag">HyDE</span>}
                        {msg.contextStats?.estimated_tokens && (
                          <span className="tag">{msg.contextStats.estimated_tokens} tokens</span>
                        )}
                      </div>
                    )}

                    {msg.subQueries && msg.subQueries.length > 1 && (
                      <details style={{ marginBottom: "0.7rem", fontSize: "0.82rem" }}>
                        <summary style={{ cursor: "pointer", color: "var(--text-muted)" }}>
                          Expanded Sub-Queries ({msg.subQueries.length})
                        </summary>
                        <ul style={{ margin: "0.4rem 0 0 1.1rem", color: "var(--text-muted)" }}>
                          {msg.subQueries.map((sq) => (
                            <li key={sq}>{sq}</li>
                          ))}
                        </ul>
                      </details>
                    )}

                    <MarkdownRenderer content={msg.content} />
                    {msg.citations && <CitationList citations={msg.citations} />}
                  </div>
                </div>
              )
            )
          )}

          {loading && (
            <div className="msg-row">
              <div className="msg-avatar">
                <Bot size={18} />
              </div>
              <div className="msg-card-assistant" style={{ color: "var(--text-muted)" }}>
                Searching Qdrant & synthesizing grounded answer...
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Sticky Bottom Composer */}
        <div className="chat-composer">
          <div className="composer-inner">
            <div className="composer-controls">
              <label>
                Strategy:{" "}
                <select
                  className="select select-sm"
                  value={retrievalMode}
                  onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                >
                  <option value="hybrid">Hybrid (Vector + BM25 + RRF)</option>
                  <option value="hybrid_rerank">Hybrid + Cross-Encoder Rerank</option>
                  <option value="advanced">Full Advanced (Multi-Query + HyDE)</option>
                  <option value="vector">Vector Only</option>
                  <option value="bm25">BM25 Keyword Only</option>
                </select>
              </label>

              <label>
                Top-K:{" "}
                <select
                  className="select select-sm"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                >
                  {[3, 5, 8, 10].map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                Paper:{" "}
                <select
                  className="select select-sm"
                  value={selectedPaperId}
                  onChange={(e) => setSelectedPaperId(e.target.value)}
                  style={{ maxWidth: 240 }}
                >
                  <option value="">All Indexed Papers ({papers.length})</option>
                  {papers.map((p) => (
                    <option key={p.paper_id} value={p.paper_id}>
                      {p.title.slice(0, 42)}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="composer-box">
              <textarea
                className="composer-textarea"
                rows={1}
                placeholder="Ask a research question... (Enter to send, Shift+Enter for new line)"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
              />
              <button
                className="btn"
                onClick={() => sendMessage()}
                disabled={loading || !input.trim()}
              >
                <Send size={15} />
                Send
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
