/** The wire contract. Mirrors `answer_payload` in src/mnemiq/server/serialize.py. */

export const MODES = ["instant", "thinking", "deep"] as const;
export type Mode = (typeof MODES)[number];
export const DEFAULT_MODE: Mode = "thinking";

/**
 * Why there is no answer, categorised by what the caller should do next.
 * Mirrors `DeferralReason` in src/mnemiq/contract/seams.py.
 *
 * Four are deliberately in this list and are NOT deferrals: `execution_failed`,
 * `source_unavailable`, `model_unavailable` and `verifier_unavailable` ride with
 * `failed: true` and `deferred: false`, and the UI must keep them apart. Each names a
 * different thing that broke -- the source refusing every attempt, the source not answering,
 * the model provider, the verifier -- so the card has to say which; "Source failed" over a
 * verifier outage is a false statement.
 */
export type DeferralReason =
  | "authorization"
  | "policy_unavailable"
  | "no_tables"
  | "unanswerable"
  | "undefined_term"
  | "invalid_query"
  | "verification"
  | "disagreement"
  | "execution_failed"
  | "source_unavailable"
  | "model_unavailable"
  | "verifier_unavailable"
  | "ungovernable"
  | "question_too_long";

/** Postgres numerics arrive as strings; nulls stay null rather than becoming "". */
export type Cell = string | number | boolean | null;

export type ResultPreview = {
  columns: string[];
  rows: Cell[][];
  /** Rows the query returned, not the shortened length of `rows`; a floor, not the total, when `capped`. */
  row_count: number;
  truncated: boolean;
  /** The engine's row limit cut the query off: there may be more rows than `row_count` (M118).
   * Optional, so a server from before the field reads as not capped. */
  capped?: boolean;
};

/** One prior turn, echoed back so a follow-up can resolve against it. */
export type HistoryTurn = {
  question: string;
  sql: string;
  tables_used: string[];
  columns: string[];
  rows: Cell[][];
  /** The authorization boundary the engine answered under; it re-checks this. */
  grant_fingerprint: string;
  /** Every governed metric the turn's SQL may depend on, and the snapshot that produced it: the engine replays a
   *  turn naming a metric only while its snapshot still vouches for it, and one that does not say at all (an answer
   *  from before answers said) not at all. */
  metrics?: string[];
  snapshot_version: string | null;
};

/** One object a row or column policy narrowed. Mirrors `Narrowing` in src/mnemiq/sql/rls.py, whose
 *  field comments are the contract; `columns` in particular is not "your answer lost a column". */
export type Narrowed = { object: string; rows: boolean; columns: boolean };

/**
 * The verified rows, sent before the prose (`mnemiq.result`): what the answer will say about them, from the same
 * trace and preview, so the two cannot differ. `notes` are the governed sentences the answer appends after its prose
 * (an empty result, a row filter, unresolved lineage, the row limit), shown with the table until the answer lands.
 */
export type ResultPayload = {
  sql: string | null;
  tables_used: string[] | null;
  narrowed?: Narrowed[] | null;
  preview: ResultPreview | null;
  notes: string[];
  rows_ms: number | null;
};

export type MetricUse = { id: string; provenance: "certified" | "imported" };

export type AnswerPayload = {
  answer: string;
  deferred: boolean;
  failed: boolean;
  reason_code: DeferralReason | null;
  mode: string | null;
  cached: boolean;
  agreement: number | null;
  judge_engaged: boolean | null;
  judge_override: boolean | null;
  /** Whether the engaged judge FELL BACK to the majority vote instead of picking. The selector
   *  fails closed on an outage, an unreadable reply or a pick outside the clusters, and the
   *  fallback returns the same index a judge agreeing with the majority returns -- so without
   *  this, `judge_engaged` alone claims a judgement that may never have happened. `null` means
   *  the engine did not report it, which is not evidence of a fallback. */
  judge_fell_back: boolean | null;
  candidates_executed: number | null;
  /** What the mode spent: outer attempts (the database rejected the SQL) and whether the
   *  corrector's surgical pass carried it (the decider rejected it). Two different judges. */
  attempts: number | null;
  corrected: boolean | null;
  /** The statement as asked (M51), before a row or column policy rewrote it; the executed one
   *  stays in the audit trace. */
  sql: string | null;
  tables_used: string[] | null;
  /** What a policy narrowed, per object: `null` is "not evaluated", `[]` the claim that nothing
   *  was. Optional, so an engine from before the field reads as not reported. */
  narrowed?: Narrowed[] | null;
  enrichment_version: string | null;
  timing: Record<string, number> | null;
  preview: ResultPreview | null;
  grant_fingerprint?: string;
  /** The rows stand and the sentence for them failed; optional, so an older engine reads as not reported. */
  prose_failed?: boolean;
  /** The governed metrics the answer was computed from by their own definitions, each certified or imported; empty
   *  when the writer wrote the SQL. Optional, so an older engine reads as none. */
  metrics?: MetricUse[];
  /** Why a question with a metric in reach took the writer's path; null when it did not. */
  metric_fallback?: string | null;
  /** The snapshot the answer came from, which a follow-up's history echoes. Optional, so an older engine reads as
   *  not reported. */
  snapshot_version?: string | null;
  /** Every metric the answer's SQL may depend on: those it was computed from, and those its prompt or history
   *  carried (a writer can copy any of them). Optional: an older engine's answer does not say. */
  metric_dependencies?: string[];
};

/**
 * One phase of an answer. `id` is what a finish is matched to its start by -- matching
 * on name would break as soon as two steps of the same name overlap.
 */
export type Step = {
  id: string;
  name: string;
  status: "running" | "done" | "failed";
  ms?: number;
  /** plan: which repair attempt. candidate: which of N. `of` is the total for either. */
  attempt?: number;
  index?: number;
  of?: number;
};

/** The AG-UI frames /v1/chat emits. Unlisted types are ignored, not errors. */
export type AguiEvent =
  | { type: "RUN_STARTED"; runId: string }
  // Stage-specific extras (attempt/index/of) ride along untyped and are read
  // defensively, so a new field on the engine side cannot break an older client.
  | { type: "STEP_STARTED"; stepName: string; stepId: string }
  | { type: "STEP_FINISHED"; stepName: string; stepId: string; durationMs?: number;
      ok?: boolean }
  | { type: "TEXT_MESSAGE_START"; messageId: string; role: string }
  | { type: "TEXT_MESSAGE_CONTENT"; messageId: string; delta: string }
  | { type: "TEXT_MESSAGE_END"; messageId: string }
  | { type: "CUSTOM"; name: string; value: unknown }
  | { type: "RUN_FINISHED"; runId: string }
  // `code` is AG-UI's optional error code. The engine sends none; the workbench sets
  // "unavailable" on a run the service failed before it started (transport.ts).
  | { type: "RUN_ERROR"; message: string; runId?: string; code?: string }
  | { type: string & Record<never, never> };

export type SchemaTable = { object_id: string; card: string };

/**
 * Who the engine says is asking (`GET /v1/whoami`): all a namespace or an identity check is keyed by.
 * `verified` is true when the identity came from a verified token, false for the deployment's one
 * configured identity.
 */
export type Identity = { principal_id: string; tenant_id: string | null; verified: boolean };
/** The engine's whoami: the identity, and where Sign out ends at the identity provider, if anywhere. */
export type Whoami = Identity & { end_session_url: string | null };
