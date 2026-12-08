import type {
  AgentRunResponse,
  Citation,
  ExperimentMetrics,
  PaperAnalysis,
  PaperSummary,
  RetrievalMode,
  SectionNode,
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, init);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  if (resp.status === 204) return undefined as T;
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; primary_parser: string }>("/health"),

  ragStats: () =>
    request<{ collection: string; exists: boolean; points_count: number; status?: string }>(
      "/api/v1/rag/stats"
    ),

  indexAll: () =>
    request<{ papers_processed: number; total_chunks_indexed: number }>("/api/v1/rag/index", {
      method: "POST",
    }),

  ask: (payload: {
    question: string;
    top_k: number;
    paper_ids?: string[] | null;
    retrieval_mode: RetrievalMode;
    max_context_tokens?: number;
  }) =>
    request<{
      question: string;
      processed_query: string;
      answer: string;
      model_used: string;
      retrieval_mode: string;
      sub_queries: string[];
      hyde_used: boolean;
      context_stats: Record<string, number>;
      citations: Citation[];
    }>("/api/v1/rag/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listPapers: () =>
    request<{ total: number; papers: PaperSummary[] }>("/api/v1/papers/?limit=200"),

  getPaperStructure: (paperId: string) =>
    request<{ paper_id: string; title: string; sections: SectionNode[] }>(
      `/api/v1/papers/${paperId}/structure`
    ),

  deletePaper: (paperId: string) =>
    request<void>(`/api/v1/papers/${paperId}`, { method: "DELETE" }),

  uploadPaper: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ paper_id: string; title: string; status: string; message: string }>(
      "/api/v1/papers/upload",
      { method: "POST", body: form }
    );
  },

  ingestArxiv: (query: string, maxResults: number) =>
    request<{
      total: number;
      successful: number;
      failed: number;
      duplicates: number;
      results: { paper_id: string; title: string; status: string; message: string }[];
    }>("/api/v1/papers/ingest/arxiv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, max_results: maxResults }),
    }),

  // Research Intelligence
  analyzePaper: (paperId: string, force = false) =>
    request<{
      paper_id: string;
      title: string;
      model_used: string;
      analysis: PaperAnalysis;
    }>(`/api/v1/intelligence/analyze/${paperId}?force=${force}`, { method: "POST" }),

  comparePapers: (paperIds: string[], focus?: string) =>
    request<{
      paper_titles: Record<string, string>;
      comparison_table: { property: string; values: Record<string, string> }[];
      experimental_caveats: string;
      synthesis: string;
      model_used: string;
    }>("/api/v1/intelligence/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper_ids: paperIds, focus: focus || null }),
    }),

  explainMath: (paperId: string, formula?: string, focus?: string) =>
    request<{
      paper_id: string;
      paper_title: string;
      formulas_extracted: string[];
      explanation: string;
      model_used: string;
    }>("/api/v1/intelligence/math-explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        paper_id: paperId,
        formula: formula || null,
        focus: focus || null,
      }),
    }),

  getArchitecture: (paperId: string) =>
    request<{
      paper_id: string;
      paper_title: string;
      mermaid_diagram: string;
      components: string[];
      summary: string;
      model_used: string;
    }>(`/api/v1/intelligence/architecture/${paperId}`),

  // Literature & Discovery
  generateLitReview: (topic: string, topK = 10, paperIds?: string[] | null) =>
    request<{
      topic: string;
      papers_included: number;
      sections: Record<string, string>;
      citations: {
        citation_index: number;
        paper_id: string;
        title: string;
        year?: number | null;
        section_path: string;
      }[];
      model_used: string;
    }>("/api/v1/discovery/literature-review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, top_k: topK, paper_ids: paperIds || null }),
    }),

  getTimeline: (topic?: string) =>
    request<{
      total: number;
      entries: {
        paper_id: string;
        title: string;
        year?: number | null;
        authors: string[];
        contributions: string;
      }[];
    }>(`/api/v1/discovery/timeline${topic ? `?topic=${encodeURIComponent(topic)}` : ""}`),

  getTrends: () =>
    request<{
      papers_analyzed: number;
      top_architectures: { name: string; count: number }[];
      top_datasets: { name: string; count: number }[];
      top_metrics: { name: string; count: number }[];
      emerging_summary: string;
    }>("/api/v1/discovery/trends"),

  identifyGaps: (topic?: string) =>
    request<{
      papers_analyzed: number;
      recurring_challenges: string[];
      gaps: {
        gap_title: string;
        description: string;
        supporting_papers: string[];
        proposed_direction: string;
      }[];
      disclaimer: string;
    }>("/api/v1/discovery/gaps", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: topic || null }),
    }),

  evaluateRetrieval: (
    queries: { query: string; relevant_keywords: string[] }[],
    k = 5
  ) =>
    request<{ k: number; num_queries: number; experiments: ExperimentMetrics[] }>(
      "/api/v1/rag/evaluate",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ k, queries }),
      }
    ),

  // Agentic Research Assistant
  agentCapabilities: () =>
    request<{
      agents: { name: string; role: string; description: string }[];
      checkpoints: string[];
    }>("/api/v1/agents/capabilities"),

  runAgentWorkflow: (payload: {
    goal: string;
    paper_ids?: string[] | null;
    auto_approve?: boolean;
    include_math?: boolean;
    include_code?: boolean;
    include_gaps?: boolean;
  }) =>
    request<AgentRunResponse>("/api/v1/agents/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  resumeAgentWorkflow: (payload: {
    thread_id: string;
    approved: boolean;
    feedback?: string | null;
    selected_paper_ids?: string[] | null;
    edited_outline?: string[] | null;
    selected_gaps?: string[] | null;
  }) =>
    request<AgentRunResponse>("/api/v1/agents/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
