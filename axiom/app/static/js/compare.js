// Compare / overlay up to 5 datasets: percent change rebased to 100, ratio (A/B) and OLS-beta spread (A - beta*B).
// All numbers come from POST /api/compare (computed from the datasets you pick); nothing is drawn without them.
import { sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provenanceBlock } from "./ui.js";
import { datasetInfo, pickPriceColumn } from "./columns.js";
import { renderResult } from "./results.js";

const MAX = 5;

export async function render(root) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Compare"),
    el("p", null, "Overlay up to five of your datasets as percent change (rebased to 100), then see the ratio and the OLS-beta spread of the first against the others."))));
  if (!store.datasets.length) { root.append(emptyState(() => {})); return; }
  if (store.datasets.length < 2) {
    root.append(el("div", { class: "notice", "data-testid": "compare-need-two" }, "Comparing needs at least two datasets. Connect another provider series or upload another file."),
      el("p", null, el("a", { class: "btn", href: "#/data" }, "Go to Data")));
    return;
  }
  const out = el("div", { "data-testid": "compare-output", style: "margin-top:16px" });
  const rows = el("div", { class: "cmp-rows", "data-testid": "compare-rows" });
  const picks = [];
  const wantDs = new URLSearchParams(location.hash.split("?")[1] || "").get("ds") || store.activeDatasetId || "";
  const ordered = wantDs
    ? [...store.datasets.filter((x) => x.id === wantDs), ...store.datasets.filter((x) => x.id !== wantDs)]
    : store.datasets;
  for (const [k, d] of ordered.entries()) {
    const id = uid("cmpd");
    const cb = el("input", { type: "checkbox", id, value: d.id, "data-testid": "compare-pick", checked: k < 2 });
    const colId = uid("cmpc");
    const col = el("select", { id: colId, "aria-label": "Column for " + d.label, "data-testid": "compare-col" });
    datasetInfo(d.id).then(({ numeric }) => {
      const pre = pickPriceColumn(numeric);
      col.replaceChildren(...(pre ? [] : [el("option", { value: "" }, numeric.length ? "Choose column..." : "No numeric column")]),
        ...numeric.map((c) => el("option", { value: c, selected: c === pre }, c)));
      sync();
    }).catch(() => {});
    picks.push({ d, cb, col });
    rows.append(el("div", { class: "cmp-row" }, el("label", { class: "chk", for: id }, cb, el("span", null, d.label, " ", el("span", { class: "muted mono" }, d.id))), col));
  }
  const err = el("div", { "aria-live": "polite" });
  const run = el("button", { class: "btn primary", type: "submit", "data-testid": "compare-run" }, "Compare");
  function sync() {
    const n = picks.filter((p) => p.cb.checked).length;
    const unset = picks.some((p) => p.cb.checked && !p.col.value);
    run.disabled = n < 2 || unset;
    for (const p of picks) p.cb.disabled = !p.cb.checked && n >= MAX;
  }
  rows.addEventListener("change", sync);
  sync();
  const form = el("form", { onsubmit: async (e) => {
    e.preventDefault();
    clear(out);
    clear(err);
    const chosen = picks.filter((p) => p.cb.checked).map((p) => ({ dataset_id: p.d.id, column: p.col.value || undefined }));
    run.disabled = true;
    out.append(el("div", { class: "notice" }, "Comparing..."));
    try {
      const r = await sendJSON("/api/compare", "POST", { datasets: chosen });
      clear(out);
      renderResult(out, r.result, {});
      out.append(provenanceBlock(r.provenance));
    } catch (er) {
      clear(out);
      out.append(errorBox(er));
    } finally {
      sync();
    }
  } },
  el("p", { class: "muted" }, "Pick 2 to 5 datasets (and the column to compare; the first one is A). Rows are matched on exact timestamps; nothing is interpolated."),
  rows, err, el("div", { class: "row", style: "margin-top:12px" }, run));
  root.append(el("section", { class: "card", "aria-label": "Compare settings" }, form), out);
}
