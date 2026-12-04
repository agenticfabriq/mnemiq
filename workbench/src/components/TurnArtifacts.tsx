/**
 * Everything the engine returned alongside the prose, rendered from the
 * `mnemiq.turn` data part.
 *
 * A deferral carries its own text inside the card, so the prose part is dropped
 * upstream in `convertMessage` -- the reason is stated once, in the place that
 * explains what to do about it.
 */

import { useEffect, useState } from "react";
import type { DataMessagePartProps } from "@assistant-ui/react";

import { CONNECTION_ENDED_CODE, type Turn } from "../lib/store";
import type { MetricUse, ResultPayload, Step } from "../lib/types";
import { duration } from "../lib/verdict";
import { Steps } from "./Steps";
import { Badges } from "./Badges";
import { DeferralCard } from "./DeferralCard";
import { ResultView } from "./ResultView";
import { RunDetails } from "./RunDetails";
import { SqlBlock } from "./SqlBlock";

/**
 * The engine answers in one shot -- there are no tokens to stream -- so progress is
 * the phases it reports plus how long it has been going. Deep mode runs for minutes;
 * a bare spinner would say nothing about that.
 */
function Working({ steps, label = "Working…" }: { steps: Step[]; label?: string }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = globalThis.setInterval(() => setElapsed(Date.now() - started), 250);
    return () => globalThis.clearInterval(timer);
  }, []);

  return (
    <div className="flex flex-col gap-1.5">
      <Steps steps={steps} live />
      <p className="meta tabular">{label} {duration(elapsed)}</p>
    </div>
  );
}

/**
 * The verified rows, ahead of the sentence. The notes are the governed ones the answer will append after its prose,
 * shown here so a reader of the table alone still reads what was withheld or cut. Once the answer lands it carries
 * them in its text, and this view gives way to the answer's.
 */
function EarlyRows({ result, steps }: { result: ResultPayload; steps: Step[] }) {
  return (
    <div className="flex flex-col gap-2.5">
      {result.sql && <SqlBlock sql={result.sql} narrowed={result.narrowed} />}
      {result.preview && <ResultView preview={result.preview} />}
      {result.notes.length > 0 && (
        <div className="flex flex-col gap-1 text-[12px]">
          {result.notes.map((note) => <p key={note}>{note}</p>)}
        </div>
      )}
      <Working steps={steps} label="Writing the answer…" />
    </div>
  );
}

export function TurnArtifacts({ data }: DataMessagePartProps<Turn>) {
  const turn = data;

  if (turn.status === "error") {
    return (
      <section className="border-l-2 border-crimson/45 bg-crimson-wash px-3.5 py-3">
        <h3 className="text-[13px] font-medium text-crimson">The run did not finish</h3>
        <p className="mt-1.5 text-[12px]">{turn.error}</p>
        <p className="label mt-2.5 normal-case tracking-normal text-[11px]">
          {/* A 503, or a request that never got an answer: the engine is exactly what is not
              serving, and the question was never the problem. */}
          {turn.errorCode === "unavailable"
            ? "→ A service problem, not the question. Ask again shortly."
            : turn.errorCode === CONNECTION_ENDED_CODE
              ? "→ The connection was cut, not the question refused."
              : turn.errorCode === "not-permitted"
              ? "→ This sign-in is not permitted here; asking again will not help."
              : "→ The engine is still serving. Ask again."}
        </p>
      </section>
    );
  }

  const answer = turn.answer;
  const steps = turn.steps ?? [];
  if (!answer) {
    if (turn.status !== "running") return null;
    return turn.result ? <EarlyRows result={turn.result} steps={steps} /> : <Working steps={steps} />;
  }

  const refused = answer.deferred || answer.failed;

  return (
    <div className="flex flex-col gap-2.5">
      {refused && <DeferralCard answer={answer} />}
      {answer.sql && <SqlBlock sql={answer.sql} narrowed={answer.narrowed} />}
      {(answer.metrics ?? []).map((use: MetricUse) => (
        <p key={use.id} className="label normal-case tracking-normal text-[11px]">
          Computed from the metric {use.id} ({use.provenance}).
        </p>
      ))}
      {answer.preview && <ResultView preview={answer.preview} />}
      <Badges answer={answer} />
      <RunDetails answer={answer} steps={steps} />
    </div>
  );
}
