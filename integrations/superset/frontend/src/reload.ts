// The panel's "Reload to see the changes": the page reloaded so Superset draws what a build or a change wrote, and
// the conversation on screen reopened after it. Its id rides in the URL's fragment, which the browser never sends to
// a server. Superset rewrites the URL of a page it loads and drops the fragment (a dashboard's, with its filter
// state's key, as it settles), which can come before the panel's readiness answers, and before a closed panel is
// opened at all. So the fragment is read, and cleared, once, when the extension activates, the earliest it runs
// (`holdReloaded`, which the entry runs as Superset's loader evaluates it), and the id is held in the page's memory
// for the first panel that is ready on this page to reopen (`takeReloaded`). Nothing orders the activation before
// Superset's rewrite: should the rewrite come first, the fragment is gone and the panel opens with no conversation.
// Nothing reaches browser storage, and a reload of the browser's own starts empty, as it always has.

const KEY = "mnemiq-conversation";
// mnemiq's conversation ids are UUIDs (Postgres's `uuid`); anything else in the fragment is no conversation to open.
const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** The page's own reload, held apart so a test can stand in for it (jsdom does not navigate). */
export const page = { reload: (): void => window.location.reload() };

/** Reloads the page, carrying `conversationId`, the conversation on screen if there is one, for the panel to reopen. */
export function reloadKeeping(conversationId: string | null): void {
  if (conversationId !== null && ID.test(conversationId)) {
    const { pathname, search } = window.location;
    history.replaceState(history.state, "", `${pathname}${search}#${KEY}=${encodeURIComponent(conversationId)}`);
  }
  page.reload();
}

// The conversation this page's load carried, until a ready panel takes it.
let held: string | null = null;

/** At the extension's activation: holds the conversation a panel Reload carried in the URL's fragment. The fragment is
 * cleared whether or not it names one; any other fragment is left as it is. */
export function holdReloaded(): void {
  held = readFragment();
}

/** The conversation this page's load carried, given once: to the first panel that is ready on this page. */
export function takeReloaded(): string | null {
  const id = held;
  held = null;
  return id;
}

function readFragment(): string | null {
  const { hash, pathname, search } = window.location;
  const prefix = `#${KEY}=`;
  if (!hash.startsWith(prefix)) return null;
  history.replaceState(history.state, "", `${pathname}${search}`);
  let id: string;
  try {
    id = decodeURIComponent(hash.slice(prefix.length));
  } catch {
    return null;
  }
  return ID.test(id) ? id : null;
}
