import { describe, expect, it } from "vitest";

import { SCALAR_ANSWER, TABLE_ANSWER, DEFERRAL } from "../test/fixtures";
import { historyFrom } from "./history";
import { userTurn, type Turn } from "./store";
import type { AnswerPayload } from "./types";

const answered = (text: string, answer: AnswerPayload): Turn => ({
  id: `a-${text}`,
  role: "assistant",
  text,
  answer,
  status: "complete",
});

// A current engine's answer: stamped with its boundary, and saying which metrics it depends on (none here).
const stamped = (answer: AnswerPayload, fp = "fp-analyst"): AnswerPayload => ({
  ...answer,
  grant_fingerprint: fp,
  metric_dependencies: answer.metric_dependencies ?? [],
});

describe("historyFrom", () => {
  it("pairs each answer with the question it replied to", () => {
    const turns = [
      userTurn("which region has the most?"),
      answered("The west region.", stamped(TABLE_ANSWER)),
    ];

    const history = historyFrom(turns);

    expect(history).toHaveLength(1);
    expect(history[0]!.question).toBe("which region has the most?");
    expect(history[0]!.sql).toBe(TABLE_ANSWER.sql);
  });

  it("carries the result rows, which is what a pronoun resolves against", () => {
    const turns = [userTurn("q"), answered("a", stamped(TABLE_ANSWER))];

    const history = historyFrom(turns);

    expect(history[0]!.columns).toEqual(TABLE_ANSWER.preview!.columns);
    expect(history[0]!.rows.length).toBeGreaterThan(0);
  });

  it("carries the metrics an answer came from and the snapshot that produced it, so the engine can vouch for it", () => {
    const metricAnswer: AnswerPayload = {
      ...stamped(SCALAR_ANSWER),
      metrics: [{ id: "claim_count", provenance: "certified" }],
      metric_dependencies: ["claim_count"],
      snapshot_version: "v-7",
    };
    const turns = [userTurn("q"), answered("a", metricAnswer)];

    expect(historyFrom(turns)[0]!.metrics).toEqual(["claim_count"]);
    expect(historyFrom(turns)[0]!.snapshot_version).toBe("v-7");
  });

  it("carries every metric a writer's follow-up depended on, though it credits none", () => {
    const followUp: AnswerPayload = {
      ...stamped(SCALAR_ANSWER),
      metrics: [],
      metric_dependencies: ["defect_rate"],
      snapshot_version: "v-7",
    };
    const turns = [userTurn("and by week?"), answered("a", followUp)];

    expect(historyFrom(turns)[0]!.metrics).toEqual(["defect_rate"]);
  });

  it("names no metric for an answer that depends on none", () => {
    const turns = [userTurn("q"), answered("a", { ...stamped(SCALAR_ANSWER), metric_dependencies: [] })];

    expect(historyFrom(turns)[0]!.metrics).toEqual([]);
  });

  it("leaves out an answer kept before answers said what they depend on, which may have copied a formula", () => {
    const older: AnswerPayload = { ...SCALAR_ANSWER, grant_fingerprint: "fp-analyst", metrics: [] };
    const turns = [userTurn("q"), answered("a", older)];

    expect(historyFrom(turns)).toEqual([]);
  });

  it("keeps a turn it may send ahead of older answers that would have taken its place", () => {
    const older: AnswerPayload = { ...TABLE_ANSWER, grant_fingerprint: "fp-analyst" };
    const turns = [
      userTurn("which region has the most?"),
      answered("The west region.", stamped(TABLE_ANSWER)),
      userTurn("o1"),
      answered("1", older),
      userTurn("o2"),
      answered("2", older),
      userTurn("o3"),
      answered("3", older),
    ];

    const history = historyFrom(turns);

    expect(history.map((turn) => turn.question)).toEqual(["which region has the most?"]);
    expect(history.every((turn) => Array.isArray(turn.metrics))).toBe(true);
  });

  it("echoes the boundary the engine stamped, so the engine can re-check it", () => {
    const turns = [userTurn("q"), answered("a", stamped(SCALAR_ANSWER, "fp-claims-lead"))];

    expect(historyFrom(turns)[0]!.grant_fingerprint).toBe("fp-claims-lead");
  });

  it("leaves out a deferral: it has no result to resolve against", () => {
    const turns = [userTurn("q"), answered("declined", stamped(DEFERRAL))];

    expect(historyFrom(turns)).toEqual([]);
  });

  it("leaves out a failure for the same reason", () => {
    const failed = stamped({ ...SCALAR_ANSWER, failed: true });
    expect(historyFrom([userTurn("q"), answered("outage", failed)])).toEqual([]);
  });

  it("leaves out a turn still running", () => {
    const running: Turn = { id: "a", role: "assistant", text: "", status: "running" };
    expect(historyFrom([userTurn("q"), running])).toEqual([]);
  });

  it("keeps only the last few turns, newest last", () => {
    const turns: Turn[] = [];
    for (let i = 0; i < 6; i++) {
      turns.push(userTurn(`q${i}`), answered(`a${i}`, stamped(SCALAR_ANSWER)));
    }

    const history = historyFrom(turns);

    expect(history).toHaveLength(3);
    expect(history[2]!.question).toBe("q5");
  });

  it("bounds the rows it sends", () => {
    const big: AnswerPayload = stamped({
      ...TABLE_ANSWER,
      preview: {
        columns: ["n"],
        rows: Array.from({ length: 40 }, (_, i) => [i]),
        row_count: 40,
        truncated: false,
      },
    });

    expect(historyFrom([userTurn("q"), answered("a", big)])[0]!.rows).toHaveLength(5);
  });

  it("is empty for a fresh thread", () => {
    expect(historyFrom([])).toEqual([]);
  });
});
