import { useEffect, useState } from "react";
import { Bot, CheckCircle2, Play, ShieldAlert, XCircle } from "lucide-react";
import { api } from "../api";
import type { AgentRunResponse, PaperSummary } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface AgentsViewProps {
  papers: PaperSummary[];
}

const EXAMPLE_GOAL =
  "Investigate efficient attention mechanisms and prepare a comparative research report";

export function AgentsView({ papers }: AgentsViewProps) {
  const [goal, setGoal] = useState(EXAMPLE_GOAL);
  const [autoApprove, setAutoApprove] = useState(false);
  const [includeMath, setIncludeMath] = useState(true);
  const [includeCode, setIncludeCode] = useState(true);
  const [includeGaps, setIncludeGaps] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runState, setRunState] = useState<AgentRunResponse | null>(null);

  // HITL editable controls
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [outlineText, setOutlineText] = useState("");
  const [selectedGaps, setSelectedGaps] = useState<string[]>([]);

  useEffect(() => {
    const cp = runState?.checkpoint;
    if (!cp) return;
    if (cp.checkpoint_type === "approve_papers") {
      setSelectedPaperIds(cp.candidate_papers.map((p) => p.paper_id));
    } else if (cp.checkpoint_type === "approve_outline") {
      setOutlineText(cp.outline.join("\n"));
    } else if (cp.checkpoint_type === "review_gaps") {
      setSelectedGaps(
        cp.research_gaps.map((g) => String(g.gap_title || g.title || "")).filter(Boolean)
      );
    }
  }, [runState]);

  async function handleStart() {
    if (!goal.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.runAgentWorkflow({
        goal: goal.trim(),
        auto_approve: autoApprove,
        include_math: includeMath,
        include_code: includeCode,
        include_gaps: includeGaps,
      });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start workflow");
    } finally {
      setLoading(false);
    }
  }

  async function handleDecision(approved: boolean) {
    if (!runState || !runState.checkpoint) return;
    setLoading(true);
    setError(null);
    const cpType = runState.checkpoint.checkpoint_type;
    try {
      const res = await api.resumeAgentWorkflow({
        thread_id: runState.thread_id,
        approved,
        selected_paper_ids: cpType === "approve_papers" ? selectedPaperIds : null,
        edited_outline:
          cpType === "approve_outline"
            ? outlineText
                .split("\n")
                .map((s) => s.trim())
                .filter(Boolean)
            : null,
        selected_gaps: cpType === "review_gaps" ? selectedGaps : null,
      });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resume workflow");
    } finally {
      setLoading(false);
    }
  }

  function togglePaper(pid: string) {
    setSelectedPaperIds((prev) =>
      prev.includes(pid) ? prev.filter((id) => id !== pid) : [...prev, pid]
    );
  }

  function toggleGap(title: string) {
    setSelectedGaps((prev) =>
      prev.includes(title) ? prev.filter((t) => t !== title) : [...prev, title]
    );
  }

  const cp = runState?.checkpoint;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", padding: "1rem" }}>
      <div className="card" style={{ padding: "1rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.5rem" }}>
          <Bot size={18} />
          <h2 style={{ margin: 0, fontSize: "1.05rem" }}>
            Agentic Research Assistant
          </h2>
          <span className="pill" style={{ marginLeft: "auto" }}>
            {papers.length} Library Papers
          </span>
        </div>

        <textarea
          rows={2}
          value={goal}
          onChange={(e) => setGoal(e.target.value)}
          placeholder="Enter a multi-step research goal..."
          style={{ width: "100%", padding: "0.6rem", borderRadius: "6px", marginBottom: "0.75rem" }}
        />

        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem", alignItems: "center" }}>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
            <input
              type="checkbox"
              checked={autoApprove}
              onChange={(e) => setAutoApprove(e.target.checked)}
            />
            Auto-approve HITL checkpoints
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
            <input
              type="checkbox"
              checked={includeMath}
              onChange={(e) => setIncludeMath(e.target.checked)}
            />
            Math Agent
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
            <input
              type="checkbox"
              checked={includeGaps}
              onChange={(e) => setIncludeGaps(e.target.checked)}
            />
            Gap Agent
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
            <input
              type="checkbox"
              checked={includeCode}
              onChange={(e) => setIncludeCode(e.target.checked)}
            />
            Code Assistant Agent
          </label>

          <button
            className="btn btn-primary"
            onClick={handleStart}
            disabled={loading || !goal.trim()}
            style={{ marginLeft: "auto" }}
          >
            <Play size={14} />
            {loading ? "Running..." : "Run Research Workflow"}
          </button>
        </div>

        {error && (
          <div style={{ color: "#ef4444", marginTop: "0.6rem", fontSize: "0.85rem" }}>{error}</div>
        )}
      </div>

      {runState && cp && runState.status === "awaiting_approval" && (
        <div
          className="card"
          style={{ padding: "1rem", border: "1px solid #f59e0b", background: "rgba(245, 158, 11, 0.06)" }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.4rem" }}>
            <ShieldAlert size={18} color="#f59e0b" />
            <strong>HITL Checkpoint: {cp.title}</strong>
            <span className="pill" style={{ marginLeft: "auto" }}>
              {cp.checkpoint_type}
            </span>
          </div>
          <p style={{ margin: "0 0 0.75rem", fontSize: "0.88rem", opacity: 0.9 }}>
            {cp.instructions}
          </p>

          {cp.checkpoint_type === "approve_papers" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", marginBottom: "0.75rem" }}>
              {cp.candidate_papers.map((p) => (
                <label
                  key={p.paper_id}
                  style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.86rem" }}
                >
                  <input
                    type="checkbox"
                    checked={selectedPaperIds.includes(p.paper_id)}
                    onChange={() => togglePaper(p.paper_id)}
                  />
                  <span>
                    <strong>{p.title}</strong> ({p.year ?? "n.d."}) — score {p.relevance_score}
                  </span>
                </label>
              ))}
            </div>
          )}

          {cp.checkpoint_type === "approve_outline" && (
            <textarea
              rows={7}
              value={outlineText}
              onChange={(e) => setOutlineText(e.target.value)}
              style={{ width: "100%", padding: "0.5rem", borderRadius: "6px", marginBottom: "0.75rem" }}
            />
          )}

          {cp.checkpoint_type === "review_gaps" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", marginBottom: "0.75rem" }}>
              {cp.research_gaps.map((g, idx) => {
                const title = String(g.gap_title || g.title || `Gap ${idx + 1}`);
                return (
                  <label
                    key={title}
                    style={{ display: "flex", alignItems: "flex-start", gap: "0.5rem", fontSize: "0.86rem" }}
                  >
                    <input
                      type="checkbox"
                      checked={selectedGaps.includes(title)}
                      onChange={() => toggleGap(title)}
                    />
                    <span>
                      <strong>{title}</strong>: {String(g.description || "")}
                    </span>
                  </label>
                );
              })}
            </div>
          )}

          {cp.checkpoint_type === "approve_code" && (
            <pre
              style={{
                padding: "0.75rem",
                borderRadius: "6px",
                background: "rgba(0,0,0,0.25)",
                overflowX: "auto",
                fontSize: "0.8rem",
                marginBottom: "0.75rem",
              }}
            >
              {cp.code_snippet}
            </pre>
          )}

          <div style={{ display: "flex", gap: "0.6rem" }}>
            <button className="btn btn-primary" disabled={loading} onClick={() => handleDecision(true)}>
              <CheckCircle2 size={14} /> Approve & Continue
            </button>
            <button
              className="btn btn-secondary"
              disabled={loading}
              onClick={() => handleDecision(false)}
            >
              <XCircle size={14} />{" "}
              {cp.checkpoint_type === "approve_code" || cp.checkpoint_type === "review_gaps"
                ? "Skip This Step"
                : "Cancel Workflow"}
            </button>
          </div>
        </div>
      )}

      {runState && (
        <div className="card" style={{ padding: "1rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "0.6rem" }}>
            <strong>Agent Execution Trace</strong>
            <span className="pill">Status: {runState.status}</span>
            <span className="pill">Thread: {runState.thread_id}</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem", fontSize: "0.85rem" }}>
            {runState.trace.map((step, i) => (
              <div key={i} style={{ display: "flex", gap: "0.5rem", alignItems: "baseline" }}>
                <span className="pill">{step.agent}</span>
                <span>{step.summary}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {runState && runState.final_report && (
        <div className="card" style={{ padding: "1rem" }}>
          <h3 style={{ marginTop: 0 }}>Comparative Research Report</h3>
          <MarkdownRenderer content={runState.final_report} />
        </div>
      )}
    </div>
  );
}
