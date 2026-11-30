import { useState } from "react";
import { api } from "../api";
import type { PaperAnalysis, PaperSummary } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { MermaidDiagram } from "./MermaidDiagram";

type SubTab = "analyze" | "compare" | "math" | "arch";

export function IntelligenceView({ papers }: { papers: PaperSummary[] }) {
  const [subTab, setSubTab] = useState<SubTab>("analyze");
  const [selectedPid, setSelectedPid] = useState<string>(papers[0]?.paper_id || "");
  const [analysis, setAnalysis] = useState<{ title: string; model: string; data: PaperAnalysis } | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>(papers.slice(0, 2).map((p) => p.paper_id));
  const [compareFocus, setCompareFocus] = useState("");
  const [compareResult, setCompareResult] = useState<Awaited<ReturnType<typeof api.comparePapers>> | null>(null);
  const [formula, setFormula] = useState("");
  const [mathResult, setMathResult] = useState<Awaited<ReturnType<typeof api.explainMath>> | null>(null);
  const [archResult, setArchResult] = useState<Awaited<ReturnType<typeof api.getArchitecture>> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pid = selectedPid || papers[0]?.paper_id || "";

  async function runAnalyze() {
    if (!pid) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzePaper(pid);
      setAnalysis({ title: res.title, model: res.model_used, data: res.analysis });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setLoading(false);
    }
  }

  async function runCompare() {
    if (compareIds.length < 2) return;
    setLoading(true);
    setError(null);
    try {
      setCompareResult(await api.comparePapers(compareIds, compareFocus));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  }

  async function runMath() {
    if (!pid) return;
    setLoading(true);
    setError(null);
    try {
      setMathResult(await api.explainMath(pid, formula));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Math explanation failed");
    } finally {
      setLoading(false);
    }
  }

  async function runArch() {
    if (!pid) return;
    setLoading(true);
    setError(null);
    try {
      setArchResult(await api.getArchitecture(pid));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Diagram generation failed");
    } finally {
      setLoading(false);
    }
  }

  if (papers.length === 0) {
    return (
      <div className="page-scroll">
        <div className="page-container card">No papers ingested yet. Upload or seed papers first.</div>
      </div>
    );
  }

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="subtab-bar">
          {(
            [
              ["analyze", "12-Dimension Analyzer"],
              ["compare", "Multi-Paper Comparison"],
              ["math", "Mathematical Explainer"],
              ["arch", "Architecture Visualizer"],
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

        {subTab === "analyze" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
              <select className="select" value={pid} onChange={(e) => setSelectedPid(e.target.value)}>
                {papers.map((p) => (
                  <option key={p.paper_id} value={p.paper_id}>
                    {p.title} ({p.paper_id})
                  </option>
                ))}
              </select>
              <button className="btn" onClick={runAnalyze} disabled={loading}>
                {loading ? "Analyzing..." : "Analyze Paper"}
              </button>
            </div>
            {analysis && (
              <div className="grid-2">
                {Object.entries(analysis.data).map(([k, v]) => (
                  <div key={k} className="card" style={{ background: "var(--bg-elevated)" }}>
                    <div style={{ fontWeight: 600, color: "var(--cyan)", marginBottom: "0.35rem" }}>
                      {k.replace(/_/g, " ").toUpperCase()}
                    </div>
                    <div style={{ fontSize: "0.88rem", lineHeight: 1.55 }}>{v}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {subTab === "compare" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            <div style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
              Select 2 or more papers to compare:
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
              {papers.map((p) => {
                const checked = compareIds.includes(p.paper_id);
                return (
                  <label key={p.paper_id} className="pill" style={{ cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        setCompareIds((prev) =>
                          checked ? prev.filter((x) => x !== p.paper_id) : [...prev, p.paper_id]
                        )
                      }
                    />
                    {p.title.slice(0, 36)}
                  </label>
                );
              })}
            </div>
            <div style={{ display: "flex", gap: "0.75rem" }}>
              <input
                className="input"
                placeholder="Optional focus (e.g. attention mechanism, training objective)"
                value={compareFocus}
                onChange={(e) => setCompareFocus(e.target.value)}
              />
              <button className="btn" onClick={runCompare} disabled={loading || compareIds.length < 2}>
                {loading ? "Comparing..." : "Compare"}
              </button>
            </div>

            {compareResult && (
              <>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Property</th>
                      {Object.entries(compareResult.paper_titles).map(([id, title]) => (
                        <th key={id}>{title.slice(0, 32)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {compareResult.comparison_table.map((row) => (
                      <tr key={row.property}>
                        <td style={{ fontWeight: 600 }}>{row.property}</td>
                        {Object.keys(compareResult.paper_titles).map((id) => (
                          <td key={id}>{row.values[id] || "—"}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {compareResult.experimental_caveats && (
                  <div className="card" style={{ borderColor: "var(--amber)", color: "var(--amber)" }}>
                    <strong>Experimental Caveats:</strong> {compareResult.experimental_caveats}
                  </div>
                )}
                {compareResult.synthesis && <MarkdownRenderer content={compareResult.synthesis} />}
              </>
            )}
          </div>
        )}

        {subTab === "math" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
            <select className="select" value={pid} onChange={(e) => setSelectedPid(e.target.value)}>
              {papers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  {p.title}
                </option>
              ))}
            </select>
            <input
              className="input"
              placeholder="Optional specific formula (leave blank to auto-extract)"
              value={formula}
              onChange={(e) => setFormula(e.target.value)}
            />
            <button className="btn" onClick={runMath} disabled={loading} style={{ alignSelf: "flex-start" }}>
              {loading ? "Explaining..." : "Explain Mathematics"}
            </button>
            {mathResult && (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                {mathResult.formulas_extracted.length > 0 && (
                  <div className="card" style={{ background: "var(--bg-elevated)" }}>
                    <strong>Extracted Formulas:</strong>
                    {mathResult.formulas_extracted.map((f, i) => (
                      <pre key={i} style={{ margin: "0.4rem 0", overflowX: "auto", fontSize: "0.82rem" }}>
                        {f}
                      </pre>
                    ))}
                  </div>
                )}
                <MarkdownRenderer content={mathResult.explanation} />
              </div>
            )}
          </div>
        )}

        {subTab === "arch" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
            <div style={{ display: "flex", gap: "0.75rem" }}>
              <select className="select" value={pid} onChange={(e) => setSelectedPid(e.target.value)}>
                {papers.map((p) => (
                  <option key={p.paper_id} value={p.paper_id}>
                    {p.title}
                  </option>
                ))}
              </select>
              <button className="btn" onClick={runArch} disabled={loading}>
                {loading ? "Generating..." : "Visualize Architecture"}
              </button>
            </div>
            {archResult && (
              <>
                <p style={{ color: "var(--text-muted)", margin: 0 }}>{archResult.summary}</p>
                <MermaidDiagram code={archResult.mermaid_diagram} />
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
