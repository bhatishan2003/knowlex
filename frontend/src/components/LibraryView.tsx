import { useState } from "react";
import { Trash2, Upload } from "lucide-react";
import { api } from "../api";
import type { PaperSummary, SectionNode } from "../types";

function SectionTree({ sections, depth = 0 }: { sections: SectionNode[]; depth?: number }) {
  return (
    <div style={{ marginLeft: depth * 16 }}>
      {sections.map((s) => (
        <details key={s.id} open={depth === 0} style={{ margin: "0.35rem 0" }}>
          <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: "0.88rem" }}>
            {s.heading}{" "}
            <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>
              (p. {s.page_start ?? "?"})
            </span>
          </summary>
          {s.content && (
            <p style={{ fontSize: "0.84rem", color: "var(--text-muted)", whiteSpace: "pre-wrap" }}>
              {s.content}
            </p>
          )}
          {s.children?.length > 0 && <SectionTree sections={s.children} depth={depth + 1} />}
        </details>
      ))}
    </div>
  );
}

export function LibraryView({
  papers,
  onRefresh,
}: {
  papers: PaperSummary[];
  onRefresh: () => Promise<void>;
}) {
  const [arxivQuery, setArxivQuery] = useState('ti:"Attention Is All You Need" AND au:Vaswani');
  const [maxResults, setMaxResults] = useState(2);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [structure, setStructure] = useState<{ title: string; sections: SectionNode[] } | null>(null);

  async function handleFileUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setLoading(true);
    setStatusMsg(null);
    try {
      for (const f of Array.from(files)) {
        const res = await api.uploadPaper(f);
        setStatusMsg(`${res.status.toUpperCase()}: ${res.title} (${res.paper_id})`);
      }
      await onRefresh();
    } catch (e) {
      setStatusMsg(`Upload error: ${e instanceof Error ? e.message : "Failed"}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleArxivFetch() {
    setLoading(true);
    setStatusMsg(null);
    try {
      const res = await api.ingestArxiv(arxivQuery, maxResults);
      setStatusMsg(
        `arXiv: ${res.successful} parsed, ${res.duplicates} duplicates, ${res.failed} failed.`
      );
      await onRefresh();
    } catch (e) {
      setStatusMsg(`arXiv error: ${e instanceof Error ? e.message : "Failed"}`);
    } finally {
      setLoading(false);
    }
  }

  async function inspectPaper(paperId: string) {
    try {
      const res = await api.getPaperStructure(paperId);
      setStructure({ title: res.title, sections: res.sections });
    } catch (e) {
      setStatusMsg(`Failed to load structure: ${e instanceof Error ? e.message : "Error"}`);
    }
  }

  async function removePaper(paperId: string) {
    try {
      await api.deletePaper(paperId);
      await onRefresh();
    } catch (e) {
      setStatusMsg(`Delete failed: ${e instanceof Error ? e.message : "Error"}`);
    }
  }

  return (
    <div className="page-scroll">
      <div className="page-container">
        {statusMsg && <div className="card">{statusMsg}</div>}

        <div className="grid-2">
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
            <h3 style={{ margin: 0 }}>Upload PDFs</h3>
            <label className="btn btn-secondary" style={{ cursor: "pointer" }}>
              <Upload size={15} />
              {loading ? "Uploading..." : "Choose PDF File(s)"}
              <input
                type="file"
                accept=".pdf"
                multiple
                hidden
                onChange={(e) => handleFileUpload(e.target.files)}
              />
            </label>
          </div>

          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
            <h3 style={{ margin: 0 }}>Bulk Fetch from arXiv</h3>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              <input
                className="input"
                value={arxivQuery}
                onChange={(e) => setArxivQuery(e.target.value)}
              />
              <input
                className="input"
                type="number"
                min={1}
                max={25}
                value={maxResults}
                onChange={(e) => setMaxResults(Number(e.target.value))}
                style={{ width: 75 }}
              />
              <button className="btn" onClick={handleArxivFetch} disabled={loading}>
                Fetch
              </button>
            </div>
          </div>
        </div>

        <div className="card">
          <h3 style={{ margin: "0 0 0.75rem" }}>Paper Library ({papers.length})</h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Title</th>
                <th>Year</th>
                <th>Pages</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {papers.map((p) => (
                <tr key={p.paper_id}>
                  <td>
                    <div style={{ fontWeight: 500 }}>{p.title}</div>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {p.paper_id} • {p.authors.slice(0, 3).join(", ")}
                    </div>
                  </td>
                  <td>{p.year ?? "—"}</td>
                  <td>{p.page_count ?? "—"}</td>
                  <td>
                    <span className="tag accent">{p.status}</span>
                  </td>
                  <td style={{ display: "flex", gap: "0.4rem" }}>
                    <button className="btn btn-secondary" onClick={() => inspectPaper(p.paper_id)}>
                      Structure
                    </button>
                    <button className="icon-btn-danger" onClick={() => removePaper(p.paper_id)}>
                      <Trash2 size={15} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {structure && (
          <div className="card">
            <h3 style={{ margin: "0 0 0.75rem" }}>Structure: {structure.title}</h3>
            <SectionTree sections={structure.sections} />
          </div>
        )}
      </div>
    </div>
  );
}
