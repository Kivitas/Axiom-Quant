// Compare / overlay up to 5 datasets: percent change rebased to 100, ratio (A/B) and OLS-beta spread (A - beta*B).
// All numbers come from POST /api/compare (computed from the datasets you pick); nothing is drawn without them.
import { sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provenanceBlock, dsLabel, focusResult } from "./ui.js";
import { saveControl } from "./save.js";
import { datasetInfo, pickPriceColumn, adjNote } from "./columns.js";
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
  const infos = await Promise.all(ordered.map((d) => datasetInfo(d.id).catch(() => ({ numeric: [] }))));
  let preset = 0;
  for (const [k, d] of ordered.entries()) {
    const { numeric } = infos[k];
    const usable = numeric.length > 0;
    const id = uid("cmpd");
    const cb = el("input", { type: "checkbox", id, value: d.id, "data-testid": "compare-pick", checked: usable && preset++ < 2, disabled: !usable });
    const colId = uid("cmpc");
    const col = el("select", { id: colId, "aria-label": "Column for " + d.label, "data-testid": "compare-col" });
    const pre = pickPriceColumn(numeric);
    col.append(...(pre ? [] : [el("option", { value: "" }, usable ? "Choose column..." : "No numeric column")]),
      ...numeric.map((c) => el("option", { value: c, selected: c === pre }, c)));
    col.disabled = !usable;
    picks.push({ d, cb, col, numeric, usable });
    rows.append(el("div", { class: "cmp-row" }, el("label", { class: "chk", for: id }, cb, el("span", null, dsLabel(d), usable ? null : el("span", { class: "muted" }, " - cannot be compared: no numeric column"))), col));
  }
  const err = el("div", { "aria-live": "polite" });
  const run = el("button", { class: "btn primary", type: "submit", "data-testid": "compare-run" }, "Compare");
  const why = el("p", { class: "why", "data-testid": "compare-why" });
  const adj = el("p", { class: "hint muted", "data-testid": "adj-note" });
  function sync() {
    const n = picks.filter((p) => p.cb.checked).length;
    const unset = picks.some((p) => p.cb.checked && !p.col.value);
    run.disabled = n < 2 || unset;
    why.textContent = picks.filter((p) => p.usable).length < 2 ? "Fewer than two datasets have a numeric column."
      : n < 2 ? "Tick at least two datasets." : unset ? "Choose a column for every ticked dataset." : "";
    adj.textContent = picks.filter((p) => p.cb.checked).map((p) => adjNote(p.numeric, p.col.value) && p.d.label + ": " + adjNote(p.numeric, p.col.value)).filter(Boolean).join(" ");
    for (const p of picks) p.cb.disabled = !p.usable || (!p.cb.checked && n >= MAX);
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
      out.prepend(el("h2", null, "Comparison result"), saveControl({ kind: "analysis", name: "compare", request: { analysis: "compare", datasets: chosen }, response: r }));
      focusResult(out.querySelector("h2"), run);
    } catch (er) {
      clear(out);
      out.append(errorBox(er));
    } finally {
      sync();
    }
  } },
  el("p", { class: "muted" }, "Pick 2 to 5 datasets (and the column to compare; the first one is A). Rows are matched on exact timestamps; nothing is interpolated."),
  rows, adj, err, el("div", { class: "row", style: "margin-top:12px" }, run, why));
  root.append(el("section", { class: "card", "aria-label": "Compare settings" }, form), out);
}
