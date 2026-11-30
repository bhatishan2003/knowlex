import { useState } from "react";
import { api } from "../api";
import type { ExperimentMetrics } from "../types";

export function EvalView() {
  const [rawQueries, setRawQueries] = useState(
    "How does Scaled Dot-Product Attention work? | attention, softmax, query, key\n" +
      "What is Multi-Head Attention? | multi-head, attention, heads, projection"
  );
  const [k, setK] = useState(5);
  const [metrics, setMetrics] = useState<ExperimentMetrics[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function runEval() {
    setLoading(true);
    setError(null);
    try {
      const queries = rawQueries
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => {
          const [q, kwStr = ""] = line.split("|");
          return {
            query: q.trim(),
            relevant_keywords: kwStr
              .split(",")
              .map((s) => s.trim())
              .filter(Boolean),
          };
        });
      const res = await api.evaluateRetrieval(queries, k);
      setMetrics(res.experiments);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Evaluation failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          <h3 style={{ margin: 0 }}>Phase 4.5: Retrieval Evaluation (5 Progressive Experiments)</h3>
          <textarea
            className="textarea"
            rows={4}
            value={rawQueries}
            onChange={(e) => setRawQueries(e.target.value)}
          />
          <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
            <label style={{ fontSize: "0.85rem" }}>
              K:{" "}
              <input
                className="input"
                type="number"
                min={1}
                max={15}
                value={k}
                onChange={(e) => setK(Number(e.target.value))}
                style={{ width: 70, display: "inline-block" }}
              />
            </label>
            <button className="btn" onClick={runEval} disabled={loading}>
              {loading ? "Evaluating..." : "Run Evaluation"}
            </button>
          </div>
          {error && <div style={{ color: "var(--red)" }}>{error}</div>}
          {metrics.length > 0 && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Configuration</th>
                  <th>Recall@{k}</th>
                  <th>Precision@{k}</th>
                  <th>MRR</th>
                  <th>nDCG@{k}</th>
                  <th>Latency (ms)</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => (
                  <tr key={m.experiment}>
                    <td style={{ fontWeight: 600 }}>{m.experiment}</td>
                    <td>{m.configuration}</td>
                    <td>{m.recall_at_k.toFixed(3)}</td>
                    <td>{m.precision_at_k.toFixed(3)}</td>
                    <td>{m.mrr.toFixed(3)}</td>
                    <td>{m.ndcg_at_k.toFixed(3)}</td>
                    <td>{m.avg_latency_ms.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
