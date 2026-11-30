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
