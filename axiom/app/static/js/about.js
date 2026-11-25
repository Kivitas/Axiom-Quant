import { getJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, provenanceBlock } from "./ui.js";

export async function render(root) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "About / Provenance"), el("p", null, "AXIOM by kivitas"))));
  const policy = el("section", { class: "card" },
    el("h2", null, "Data policy"),
    el("ul", null,
      el("li", null, "No bundled, demo or placeholder data. Data comes only from a provider API (your own key) or a file you upload."),
      el("li", null, "Failures are shown verbatim. There is no silent fallback to another source or a cached stand-in."),
      el("li", null, "Missing values stay missing. Every transformation is listed in the dataset provenance."),
      el("li", null, "Model outputs are results, not data. Each lists the dataset hashes and code version it came from."),
      el("li", null, "Simulations are separate, always watermarked, and never presented as market data."),
      el("li", null, "API keys are sent once to the local server, held in its memory only, and are never stored in the browser.")));
  root.append(policy);
  const ver = el("p", { class: "mono" }, "...");
  root.append(el("section", { class: "card" }, el("h2", null, "Server"), ver));
  try {
    const h = await getJSON("/api/health");
    ver.textContent = "status: " + (h.ok ? "ok" : "not ok") + " | version: " + h.version + (h.app ? " | " + h.app + " by " + (h.developer || "kivitas") : "");
  } catch (e) {
    clear(ver);
    ver.append(errorBox(e));
  }
  const sec = el("section", { class: "card", "data-testid": "all-provenance" }, el("h2", null, "Provenance of loaded datasets"));
  if (!store.datasets.length) sec.append(el("p", { class: "muted" }, "No datasets loaded."));
  for (const d of store.datasets) {
    sec.append(el("h3", { style: "margin-top:12px" }, d.label), provenanceBlock(d.provenance, { open: false }));
  }
  root.append(sec);
}
