import React from "react";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { Message } from "./conversation";
import { KeptAnswer } from "./views/Messages";

describe("a kept answer", () => {
  afterEach(cleanup);

  it("says which governed metric it was computed from, when the conversation is reopened", () => {
    const message = {
      index: 1, role: "mnemiq", kind: "answer", text: "S1 had 20%.",
      answer: { sentence: "S1 had 20%.", sql: "SELECT 1", grant_fingerprint: "g", tables_used: ["inspection"],
        metrics: [{ id: "defective_count", provenance: "imported" }] },
    } as unknown as Message;
    render(<KeptAnswer api={{} as never} message={message} conversationId={null} muted={{}} />);
    expect(screen.getByText("Computed from the metric defective_count (imported).")).toBeTruthy();
  });
});
