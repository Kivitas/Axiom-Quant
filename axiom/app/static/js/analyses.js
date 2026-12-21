import { getJSON, sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provenanceBlock } from "./ui.js";
import { paramFields, datasetColumns, datasetSelect } from "./forms.js";
import { renderResult } from "./results.js";
import { saveControl } from "./save.js";

export async function render(root) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Analyses"),
    el("p", null, "Models run only on datasets you loaded. Every result lists the dataset hashes, code version and parameters."))));
  if (!store.datasets.length) {
    root.append(emptyState(() => {}));
    return;
  }
  let analyses;
  try {
    analyses = await getJSON("/api/analyses");
  } catch (e) {
    root.append(errorBox(e));
    return;
  }
  if (!analyses.length) {
    root.append(el("div", { class: "notice" }, "The server lists no analyses."));
    return;
  }
  const out = el("div", { "data-testid": "analysis-output", style: "margin-top:16px" });
  const formHost = el("div");
  const wantA = new URLSearchParams(location.hash.split("?")[1] || "").get("a");
  const anSel = el("select", { id: "analysis-select" }, analyses.map((a) => el("option", { value: a.id, selected: a.id === wantA }, a.title)));
  const desc = el("p", { class: "muted" });
  const card = el("section", { class: "card", "aria-label": "Run an analysis" },
    field("Analysis", anSel, "analysis-select"), desc, formHost);
  root.append(card, out);

  async function build() {
    clear(formHost);
    clear(out);
    const a = analyses.find((x) => x.id === anSel.value);
    desc.textContent = a.description || "";
    const dsId = uid("ds");
    const dsSel = datasetSelect(store.datasets, dsId);
    const inputsHost = el("div", { class: "row", style: "align-items:flex-start" });
    const pf = paramFields(a.params);
    const runBtn = el("button", { class: "btn primary", type: "submit", "data-testid": "run" }, "Run");
    const note = el("div");
    const colSelects = [];

    let colReq = 0;
    async function loadCols() {
      const mine = ++colReq;
      clear(inputsHost);
      colSelects.length = 0;
      let cols;
      try {
        cols = await datasetColumns(dsSel.value);
      } catch (e) {
        if (mine !== colReq) return;
        inputsHost.append(errorBox(e));
        return;
      }
      if (mine !== colReq) return;
      const ds = store.datasets.find((d) => d.id === dsSel.value);
      for (const inp of a.inputs || []) {
        const id = uid("col");
        const panel = inp.kind === "panel";
        const sel = el("select", { id, multiple: panel, size: panel ? Math.min(6, cols.length) : null }, cols.map((c, i) => el("option", { value: c, selected: panel ? i === 0 : null }, c)));
        colSelects.push({ inp, sel, panel });
        const lbl = (panel ? "Columns" : "Column") + " for " + inp.name + (inp.min_rows ? " (needs at least " + inp.min_rows + " rows)" : "");
        inputsHost.append(field(lbl, sel, id));
        if (inp.min_rows && ds && ds.rows < inp.min_rows) inputsHost.append(el("div", { class: "notice" }, "This dataset has " + ds.rows + " rows; the analysis needs " + inp.min_rows + "."));
      }
    }
    dsSel.addEventListener("change", loadCols);
    await loadCols();
    const form = el("form", { onsubmit: async (e) => {
      e.preventDefault();
      clear(out);
      runBtn.disabled = true;
      const body = { dataset_id: dsSel.value, params: pf.values() };
      for (const { inp, sel, panel } of colSelects) {
        const vals = [...sel.selectedOptions].map((o) => o.value);
        if (colSelects.length === 1) body[panel ? "columns" : "column"] = panel ? vals : vals[0];
        else (body.inputs = body.inputs || {})[inp.name] = panel ? vals : vals[0];
      }
      out.append(el("div", { class: "notice" }, "Running..."));
      try {
        const r = await sendJSON("/api/analyses/" + encodeURIComponent(a.id) + "/run", "POST", body);
        clear(out);
        out.append(el("h2", null, a.title + ": result"), saveControl({ kind: "analysis", request: { analysis: a.id, ...body }, response: r }));
        renderResult(out, r.result);
        out.append(provenanceBlock(r.provenance));
      } catch (err) {
        clear(out);
        out.append(errorBox(err));
      } finally {
        runBtn.disabled = false;
      }
    } },
      el("div", { class: "row", style: "margin-top:8px" }, field("Dataset", dsSel, dsId)),
      inputsHost,
      pf.nodes.length ? el("div", { class: "row", style: "margin-top:8px" }, pf.nodes) : null,
      el("div", { class: "row", style: "margin-top:12px" }, runBtn), note);
    formHost.append(form);
  }
  anSel.addEventListener("change", build);
  await build();
}
