// Shapes returned by the FastAPI backend (see src/jobmatch/api/*.py).

export type Job = {
  id: number;
  title: string;
  company: string | null;
  location: string | null;
  remote_type: string | null;
  seniority: string | null;
  employment_type: string | null;
  salary_min: number | null;
  salary_max: number | null;
  currency: string | null;
  posted_at: string | null;
  url: string;
  source: string;
  attribution: string | null;
  status?: string;
};

export type Explanation = {
  matched_skills: string[];
  missing_skills: string[];
  required_skill_count: number;
  reasons: string[];
  concerns: string[];
  found_by: string[];
};

export type RecommendedJob = Job & { score: number; explanation: Explanation };

export type Recommendations = {
  mode: "cold_start" | "baseline" | "personalised";
  interactions_used: Record<string, number>;
  results: RecommendedJob[];
};

export type SearchResponse = {
  query: string;
  search_text: string;
  parsed_by: string;
  mode: string;
  results: (Job & { snippet: string })[];
};

export type SkillEntry = { name: string; level: string | null; years: number | null };

export type Profile = {
  headline: string;
  current_title: string | null;
  past_titles: string[];
  target_titles: string[];
  seniority: string | null;
  years_experience: number | null;
  skills: SkillEntry[];
  education: { degree: string | null; field: string | null; institution: string | null }[];
  locations: string[];
  remote_preference: string | null;
  salary_floor: number | null;
  salary_currency: string | null;
};

export type Memory = { id: number; kind: "preference" | "fact"; content: string };

export type TraceStep = {
  tool: string;
  arguments: unknown;
  status: "ok" | "error" | "invalid" | "blocked" | "over_budget";
  result: unknown;
  latency_ms: number;
};

export type AgentReply = {
  session_id: number;
  message: string;
  job_ids: number[];
  trace: TraceStep[];
  stopped: string;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
};
