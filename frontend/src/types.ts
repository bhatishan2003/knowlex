export type RetrievalMode = "hybrid" | "hybrid_rerank" | "advanced" | "vector" | "bm25";

export interface Citation {
  citation_index: number;
  paper_id: string;
  paper_title: string;
  authors: string[];
  year?: number | null;
  section_heading: string;
  section_path: string;
  page_start?: number | null;
  page_end?: number | null;
  score: number;
  excerpt: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  modelUsed?: string;
  retrievalMode?: string;
  subQueries?: string[];
  hydeUsed?: boolean;
  contextStats?: Record<string, number>;
  citations?: Citation[];
  error?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface PaperSummary {
  id: string;
  paper_id: string;
  title: string;
  authors: string[];
  year?: number | null;
  status: string;
  page_count?: number | null;
  created_at: string;
}

export interface SectionNode {
  id: string;
  heading: string;
  level: number;
  section_number?: string | null;
  order_index: number;
  page_start?: number | null;
  page_end?: number | null;
  content?: string | null;
  content_type: string;
  children: SectionNode[];
}

export interface PaperAnalysis {
  research_problem: string;
  motivation: string;
  research_gap: string;
  contributions: string;
  methodology: string;
  architecture: string;
  training_objective: string;
  dataset: string;
  evaluation: string;
  results: string;
  limitations: string;
  future_work: string;
}

export interface ExperimentMetrics {
  experiment: string;
  configuration: string;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  avg_latency_ms: number;
}

// Agentic Research Assistant
export type CheckpointType =
  | "approve_papers"
  | "approve_outline"
  | "review_gaps"
  | "approve_code";

export interface CandidatePaper {
  paper_id: string;
  title: string;
  year?: number | null;
  authors: string[];
  relevance_score: number;
  rationale: string;
}

export interface AgentStepTrace {
  agent: string;
  action: string;
  status: "completed" | "skipped" | "awaiting_approval" | "failed";
  summary: string;
  details: Record<string, unknown>;
}

export interface CheckpointPayload {
  checkpoint_type: CheckpointType;
  title: string;
  instructions: string;
  candidate_papers: CandidatePaper[];
  outline: string[];
  research_gaps: Record<string, unknown>[];
  code_snippet: string;
}

export interface CitationCheckItem {
  claim: string;
  cited_paper_id?: string | null;
  verified: boolean;
  evidence_snippet: string;
  confidence: number;
}

export interface AgentRunResponse {
  thread_id: string;
  goal: string;
  status: "awaiting_approval" | "completed" | "cancelled" | "failed";
  model_used: string;
  plan: string[];
  selected_paper_ids: string[];
  outline: string[];
  checkpoint?: CheckpointPayload | null;
  trace: AgentStepTrace[];
  research_gaps: Record<string, unknown>[];
  code_reproduction: string;
  code_execution_output: string;
  citations: CitationCheckItem[];
  final_report: string;
}
