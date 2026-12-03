// The panel's entry, which Superset's loader runs once when it loads the container (`ExtensionsLoader.loadModule`:
// `container.get("./index")`, then the factory): the extension's activation. It holds the conversation a panel Reload
// carried in the URL, the earliest the extension runs, since Superset drops the fragment as a dashboard settles
// (`reload.ts`), then registers mnemiq as the page's chat. rc2 mounts the trigger only for a signed-in user
// (`ExtensionsStartup`, `AppContent`).
import { chat } from "@apache-superset/core";
import { Panel } from "./Panel";
import { holdReloaded } from "./reload";
import { Trigger } from "./Trigger";

holdReloaded();
chat.registerChat(
  { id: "agenticfabriq.mnemiq", name: "mnemiq", description: "Ask about your data and build dashboards" },
  Trigger,
  Panel,
);
