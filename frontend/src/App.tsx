import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Bot,
  Brain,
  Compass,
  FolderOpen,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import { api } from "./api";
import { AgentsView } from "./components/AgentsView";
import { ChatView } from "./components/ChatView";
import { DiscoveryView } from "./components/DiscoveryView";
import { EvalView } from "./components/EvalView";
import { IntelligenceView } from "./components/IntelligenceView";
import { LibraryView } from "./components/LibraryView";
import type { PaperSummary } from "./types";

type Tab = "chat" | "agents" | "intelligence" | "discovery" | "library" | "eval";

export function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [chunkCount, setChunkCount] = useState<number>(0);
  const [healthy, setHealthy] = useState<boolean>(false);
  const [indexing, setIndexing] = useState<boolean>(false);

  const refresh = useCallback(async () => {
    try {
      const [h, p, s] = await Promise.all([api.health(), api.listPapers(), api.ragStats()]);
      setHealthy(h.status === "healthy");
      setPapers(p.papers);
      setChunkCount(s.points_count ?? 0);
    } catch {
      setHealthy(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function handleReindex() {
    setIndexing(true);
    try {
      await api.indexAll();
      await refresh();
    } finally {
      setIndexing(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <BookOpen size={18} />
          </div>
          <span>Knowlex</span>
        </div>

        <nav className="nav-tabs">
          {(
            [
              ["chat", "Research Chat", MessageSquare],
              ["agents", "Research Agents", Bot],
              ["intelligence", "Intelligence", Brain],
              ["discovery", "Literature & Discovery", Compass],
              ["library", "Paper Library", FolderOpen],
              ["eval", "Evaluation", BarChart3],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              className={`nav-tab ${tab === id ? "active" : ""}`}
              onClick={() => setTab(id)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </nav>

        <div className="status-pills">
          <span className="pill">
            <span className={`dot ${healthy ? "green" : "red"}`} />
            {healthy ? "API Online" : "API Offline"}
          </span>
          <span className="pill">{papers.length} Papers</span>
          <span className="pill">{chunkCount} Chunks</span>
          <button
            className="btn btn-secondary"
            style={{ padding: "0.3rem 0.65rem", fontSize: "0.78rem" }}
            onClick={handleReindex}
            disabled={indexing || !healthy}
            title="Re-index all parsed papers into Qdrant"
          >
            <RefreshCw size={13} />
            {indexing ? "Indexing..." : "Index"}
          </button>
        </div>
      </header>

      <main className="main-area">
        {tab === "chat" && <ChatView papers={papers} />}
        {tab === "agents" && <AgentsView papers={papers} />}
        {tab === "intelligence" && <IntelligenceView papers={papers} />}
        {tab === "discovery" && <DiscoveryView />}
        {tab === "library" && <LibraryView papers={papers} onRefresh={refresh} />}
        {tab === "eval" && <EvalView />}
      </main>
    </div>
  );
}
