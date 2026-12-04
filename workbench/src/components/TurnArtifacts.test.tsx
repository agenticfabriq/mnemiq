import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Turn } from "../lib/store";
import { TurnArtifacts } from "./TurnArtifacts";

const rows = {
  sql: "SELECT name FROM claim",
  tables_used: ["claim"],
  narrowed: [],
  preview: { columns: ["name"], rows: [["only-row-value"]], row_count: 1, truncated: false },
  notes: ["These results stop at the 1,000-row limit, so there may be more."],
  rows_ms: 9000,
};

const show = (turn: Partial<Turn>) => {
  const data: Turn = { id: "a", role: "assistant", text: "", status: "running", ...turn };
  // Only `data` is read; the rest of assistant-ui's part props do not matter here.
  const props = { data } as unknown as Parameters<typeof TurnArtifacts>[0];
  return render(<TurnArtifacts {...props} />);
};

describe("TurnArtifacts", () => {
  it("shows the verified rows and their notes while the sentence is written", () => {
    show({ result: rows });
    expect(screen.getByText("only-row-value")).toBeInTheDocument();
    expect(screen.getByText(rows.notes[0]!)).toBeInTheDocument();
    expect(screen.getByText(/Writing the answer/)).toBeInTheDocument();
  });

  it("says the engine is still serving when a run fails on the engine", () => {
    show({ status: "error", error: "the run failed" });
    expect(screen.getByText(/The engine is still serving/)).toBeInTheDocument();
  });

  it("says a cut connection is one, rather than that the engine is still serving", () => {
    show({ status: "error", error: "The connection ended before the answer was complete; ask again.",
      errorCode: "connection-ended" });
    expect(screen.getByText(/The connection was cut/)).toBeInTheDocument();
    expect(screen.queryByText(/still serving/)).not.toBeInTheDocument();
  });

  it("says a service problem is one, rather than that the engine is still serving", () => {
    // A 503 or a request that never got an answer: the engine is exactly what is not serving.
    show({ status: "error", error: "The service is unavailable.", errorCode: "unavailable" });
    expect(screen.getByText(/service problem/)).toBeInTheDocument();
    expect(screen.queryByText(/still serving/)).not.toBeInTheDocument();
  });

  it("says a refusal is not one to ask again, rather than that the engine is still serving", () => {
    // A 403: this sign-in may not ask, so asking again changes nothing.
    show({ status: "error", error: "This sign-in is not permitted here.", errorCode: "not-permitted" });
    expect(screen.getByText(/asking again will not help/)).toBeInTheDocument();
    expect(screen.queryByText(/still serving/)).not.toBeInTheDocument();
  });

  it("shows only progress before the rows arrive", () => {
    show({});
    expect(screen.queryByText("only-row-value")).not.toBeInTheDocument();
    expect(screen.getByText(/Working/)).toBeInTheDocument();
  });

  it("says which governed metric an answer was computed from, and whether it is certified", () => {
    const answer = {
      answer: "S1 had a 20% defect rate.", deferred: false, failed: false, reason_code: null, sql: "SELECT 1",
      mode: "instant", cached: false, agreement: null, judge_engaged: null, judge_override: null, judge_fell_back: null, candidates_executed: null, attempts: 1, corrected: false, enrichment_version: null, timing: null,
      preview: null, tables_used: ["inspection"],
      metrics: [{ id: "defect_rate", provenance: "certified" }, { id: "defective_count", provenance: "imported" }],
      metric_fallback: null,
    } as unknown as Turn["answer"];
    show({ status: "complete", answer });
    expect(screen.getByText("Computed from the metric defect_rate (certified).")).toBeInTheDocument();
    expect(screen.getByText("Computed from the metric defective_count (imported).")).toBeInTheDocument();
  });

  it("says nothing of metrics when the writer answered", () => {
    const answer = {
      answer: "7.", deferred: false, failed: false, reason_code: null, sql: "SELECT 1", preview: null,
      mode: "instant", cached: false, agreement: null, judge_engaged: null, judge_override: null, judge_fell_back: null, candidates_executed: null, attempts: 1, corrected: false, enrichment_version: null, timing: null,
      tables_used: ["inspection"], metrics: [], metric_fallback: "none_fits",
    } as unknown as Turn["answer"];
    show({ status: "complete", answer });
    expect(screen.queryByText(/Computed from the metric/)).not.toBeInTheDocument();
  });
});
