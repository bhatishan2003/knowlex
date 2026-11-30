import { useState } from "react";
import { api } from "../api";
import { MarkdownRenderer } from "./MarkdownRenderer";

type SubTab = "review" | "timeline" | "trends" | "gaps";

export function DiscoveryView() {
  const [subTab, setSubTab] = useState<SubTab>("review");
  const [topic, setTopic] = useState("Evolution of Attention Mechanisms and RAG");
  const [review, setReview] = useState<Awaited<ReturnType<typeof api.generateLitReview>> | null>(null);
  const [timeline, setTimeline] = useState<Awaited<ReturnType<typeof api.getTimeline>> | null>(null);
  const [trends, setTrends] = useState<Awaited<ReturnType<typeof api.getTrends>> | null>(null);
  const [gaps, setGaps] = useState<Awaited<ReturnType<typeof api.identifyGaps>> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function runReview() {
    setLoading(true);
    setError(null);
    try {
      setReview(await api.generateLitReview(topic));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setLoading(false);
    }
  }

  async function runTimeline() {
    setLoading(true);
    setError(null);
    try {
      setTimeline(await api.getTimeline());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setLoading(false);
    }
  }

  async function runTrends() {
    setLoading(true);
    setError(null);
    try {
      setTrends(await api.getTrends());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setLoading(false);
    }
  }

  async function runGaps() {
    setLoading(true);
    setError(null);
    try {
      setGaps(await api.identifyGaps());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="subtab-bar">
          {(
            [
              ["review", "Literature Review Generator"],
              ["timeline", "Research Timeline"],
              ["trends", "Trend Analysis"],
              ["gaps", "Research Gaps"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              className={`nav-tab ${subTab === id ? "active" : ""}`}
              onClick={() => setSubTab(id)}
            >
              {label}
            </button>
          ))}
        </div>

        {error && (
          <div className="card" style={{ borderColor: "var(--red)", color: "var(--red)" }}>
            {error}
          </div>
        )}

        {subTab === "review" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <div style={{ display: "flex", gap: "0.75rem" }}>
              <input className="input" value={topic} onChange={(e) => setTopic(e.target.value)} />
              <button className="btn" onClick={runReview} disabled={loading}>
                {loading ? "Generating..." : "Generate Review"}
              </button>
            </div>
            {review && (
              <div>
                <div className="tag accent" style={{ display: "inline-block", marginBottom: "0.75rem" }}>
                  {review.papers_included} papers • {review.model_used}
                </div>
                {Object.entries(review.sections).map(([k, v]) => (
                  <div key={k} style={{ marginBottom: "1.1rem" }}>
                    <h3 style={{ margin: "0 0 0.35rem", color: "var(--cyan)" }}>
                      {k.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                    </h3>
                    <MarkdownRenderer content={v} />
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {subTab === "timeline" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <button className="btn" onClick={runTimeline} disabled={loading} style={{ alignSelf: "flex-start" }}>
              {loading ? "Loading..." : "Load Research Timeline"}
            </button>
            {timeline?.entries.map((entry) => (
              <div key={entry.paper_id} className="card" style={{ background: "var(--bg-elevated)" }}>
                <div style={{ fontWeight: 700, color: "var(--cyan)" }}>
                  {entry.year ?? "n.d."} — {entry.title}
                </div>
                <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", margin: "0.25rem 0" }}>
                  {entry.authors.join(", ")}
                </div>
                <div style={{ fontSize: "0.88rem" }}>{entry.contributions}</div>
              </div>
            ))}
          </div>
        )}

        {subTab === "trends" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <button className="btn" onClick={runTrends} disabled={loading} style={{ alignSelf: "flex-start" }}>
              {loading ? "Analyzing..." : "Analyze Trends"}
            </button>
            {trends && (
              <>
                <p style={{ margin: 0 }}>{trends.emerging_summary}</p>
                <div className="grid-3">
                  {[
                    ["Top Architectures", trends.top_architectures],
                    ["Top Datasets", trends.top_datasets],
                    ["Top Metrics", trends.top_metrics],
                  ].map(([title, items]) => (
                    <div key={title as string} className="card" style={{ background: "var(--bg-elevated)" }}>
                      <h4 style={{ margin: "0 0 0.5rem" }}>{title as string}</h4>
                      {(items as { name: string; count: number }[]).map((it) => (
                        <div key={it.name} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.86rem", padding: "0.2rem 0" }}>
                          <span>{it.name}</span>
                          <span className="tag">{it.count}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {subTab === "gaps" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <button className="btn" onClick={runGaps} disabled={loading} style={{ alignSelf: "flex-start" }}>
              {loading ? "Identifying..." : "Identify Research Gaps"}
            </button>
            {gaps && (
              <>
                <div className="card" style={{ borderColor: "var(--amber)", color: "var(--amber)" }}>
                  {gaps.disclaimer}
                </div>
                {gaps.gaps.map((g, i) => (
                  <div key={i} className="card" style={{ background: "var(--bg-elevated)" }}>
                    <h4 style={{ margin: "0 0 0.35rem", color: "var(--cyan)" }}>{g.gap_title}</h4>
                    <p style={{ margin: "0 0 0.4rem", fontSize: "0.88rem" }}>{g.description}</p>
                    <div style={{ fontSize: "0.85rem" }}>
                      <strong>Proposed Direction:</strong> {g.proposed_direction}
                    </div>
                  </div>
                ))}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
