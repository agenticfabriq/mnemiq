// The panel's Reload across a page load as Superset makes one: every module evaluated afresh, the extension's entry run
// by Superset's loader with the reloaded page's URL (the extension's activation), then Superset rewriting that URL as
// the dashboard settles, which drops its fragment, and only then the panel's readiness answering, or the person
// opening the panel at all.
import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const BASE = "/extensions/agenticfabriq/mnemiq/v1";
const KEPT = "1a2b3c4d-0000-4000-8000-000000000002";
const NOT_A_BUILDER = "Superset refused this user's queries. Building with mnemiq needs Superset's Alpha and sql_lab roles.";

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const ready = () => json(200, { tables: [], starters: ["How many claims are open?"] });

/** mnemiq behind the forwarder, keeping one conversation of this person's; its readiness (`GET v1/schema`) answered by
 * `schema` once `hold` resolves. Every call recorded as `<method> <path>`. */
function mnemiq(schema: () => Response, hold: Promise<void> = Promise.resolve()): string[] {
  const calls: string[] = [];
  const conversation = { id: KEPT, title: "q one", created_at: "2026-12-03T10:00:00",
    updated_at: "2026-12-03T10:00:00", messages: [{ index: 0, role: "person", kind: "ask", text: "q one" }] };
  vi.stubGlobal("fetch", vi.fn<typeof fetch>(async (input, init) => {
    const url = String(input);
    const path = (url.startsWith(BASE) ? url.slice(BASE.length) : url).split("?")[0];
    calls.push(`${init?.method ?? "GET"} ${path}`);
    if (path === "/schema") {
      await hold;
      return schema();
    }
    if (path === "/superset/builds") return json(200, { builds: [] });
    if (path === "/superset/conversations") return json(200, { conversations: [{ id: KEPT, title: "q one",
      updated_at: "2026-12-03T10:00:00.000000+00:00" }], next: null });
    if (path === `/superset/conversations/${KEPT}`) return json(200, { conversation });
    return json(404, {});
  }));
  return calls;
}

function held() {
  let release = () => {};
  const hold = new Promise<void>((done) => { release = done; });
  return { hold, release };
}

/** A page load at `url`: the page's memory gone, then the entry run as Superset's loader runs it. Answers the panel it
 * registered, for the test to open, and the reloaded page's store. */
async function load(url: string) {
  cleanup();
  vi.resetModules();
  history.replaceState(null, "", url);
  const { host } = await import("./test/core");
  host.reset();
  await import("./index");
  const { getSnapshot } = await import("./store");
  return { Panel: host.registered[0].panel, getSnapshot };
}

/** Superset settling a dashboard it loaded: the URL rewritten with its filter state's key, the fragment dropped. */
const supersetRewrites = () =>
  history.replaceState(history.state, "", `${window.location.pathname}?native_filters_key=abc`);

const conversationReads = (calls: string[]) => calls.filter((c) => c.startsWith("GET /superset/conversations/"));

beforeEach(() => history.replaceState(null, "", "/superset/welcome/"));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the panel's Reload across a page load", () => {
  it("reopens its conversation when readiness answers after Superset rewrote the URL, and only once", async () => {
    const { hold, release } = held();
    const calls = mnemiq(ready, hold);
    const page = await load(`/dashboard/7/#mnemiq-conversation=${KEPT}`);
    // Cleared by the extension as it activates, before Superset touches the URL.
    expect(window.location.hash).toBe("");
    // Open at the reload: Superset mounts the panel on the reloaded page, and its readiness is slow to answer.
    render(<page.Panel />);
    await waitFor(() => expect(calls).toContain("GET /schema"));
    supersetRewrites();
    expect(window.location.hash).toBe("");
    expect(conversationReads(calls)).toEqual([]);
    release();
    await screen.findByText("q one");
    expect(page.getSnapshot().conversationId).toBe(KEPT);
    expect(conversationReads(calls)).toEqual([`GET /superset/conversations/${KEPT}`]);
    expect(window.location.hash).toBe("");
    // Given once: the panel closed and opened again on this page asks for it no more.
    cleanup();
    render(<page.Panel />);
    await screen.findByRole("textbox", { name: "Message mnemiq" });
    expect(conversationReads(calls)).toHaveLength(1);
    // Read once: a reload of the browser's own, at the URL as it now is, starts the panel empty.
    const again = await load(`${window.location.pathname}${window.location.search}`);
    render(<again.Panel />);
    await screen.findByRole("textbox", { name: "Message mnemiq" });
    expect(again.getSnapshot().conversationId).toBeNull();
    expect(screen.queryByText("q one")).toBeNull();
    expect(conversationReads(calls)).toHaveLength(1);
  });

  it("reopens its conversation when the panel, closed at the reload, is opened after Superset's rewrite", async () => {
    const calls = mnemiq(ready);
    const page = await load(`/dashboard/7/#mnemiq-conversation=${KEPT}`);
    expect(window.location.hash).toBe("");
    supersetRewrites();
    expect(window.location.hash).toBe("");
    expect(conversationReads(calls)).toEqual([]);
    render(<page.Panel />);
    await screen.findByText("q one");
    expect(page.getSnapshot().conversationId).toBe(KEPT);
  });

  it("reopens its conversation once under StrictMode, and a later opening leaves one started since alone", async () => {
    const calls = mnemiq(ready);
    const page = await load(`/dashboard/7/#mnemiq-conversation=${KEPT}`);
    supersetRewrites();
    // StrictMode renders twice and runs each effect twice on mount, as React's development build does.
    render(<React.StrictMode><page.Panel /></React.StrictMode>);
    await screen.findByText("q one");
    await waitFor(() => expect(page.getSnapshot().sending).toBe(false));
    expect(page.getSnapshot().conversationId).toBe(KEPT);
    expect(conversationReads(calls)).toEqual([`GET /superset/conversations/${KEPT}`]);
    // The person starts a new conversation, closes the panel and opens it again: a second ready panel on this page.
    fireEvent.click(screen.getByRole("button", { name: "New" }));
    await waitFor(() => expect(page.getSnapshot().conversationId).toBeNull());
    cleanup();
    render(<React.StrictMode><page.Panel /></React.StrictMode>);
    await screen.findByRole("textbox", { name: "Message mnemiq" });
    await waitFor(() => expect(page.getSnapshot().sending).toBe(false));
    expect(page.getSnapshot().conversationId).toBeNull();
    expect(screen.queryByText("q one")).toBeNull();
    expect(conversationReads(calls)).toHaveLength(1);
  });

  it("reads no conversation for a person who is not ready on this load, and still clears the fragment", async () => {
    const calls = mnemiq(() => json(403, { detail: NOT_A_BUILDER }));
    const page = await load(`/dashboard/7/#mnemiq-conversation=${KEPT}`);
    render(<page.Panel />);
    expect((await screen.findByRole("alert")).textContent).toBe(NOT_A_BUILDER);
    expect(conversationReads(calls)).toEqual([]);
    expect(page.getSnapshot().conversationId).toBeNull();
    expect(window.location.hash).toBe("");
  });
});
