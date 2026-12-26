import { getJSON, sendJSON } from "./api.js";
import { store, setActiveDataset } from "./store.js";
import { el, clear, errorBox, errorHint, emptyState, field, uid, provenanceBlock, focusResult, sectionIndex } from "./ui.js";
import { paramFields, datasetSelect } from "./forms.js";
import { datasetInfo, pickPriceColumn, panelDefault, chainMapping, adjNote, whyNot, shapeOf } from "./columns.js";
import { categoriesOf, categoryOf, niceName, SLOW, paramLabel } from "./meta.js";
import { renderResult, resultWarnings } from "./results.js";
import { saveControl } from "./save.js";
import { runWithProgress } from "./run.js";

// Parameters that name a column of the selection; they are offered as pickers instead of free text.
const COLUMN_PARAMS = new Set(["benchmark", "y", "x", "series_a", "series_b", "col_a", "col_b", "target"]);
const needsChoice = (id, name, n) =>
  (id === "rolling_beta" && name === "benchmark") || (n > 2 && ["y", "x", "series_a", "series_b", "col_a", "col_b"].includes(name));

export async function render(root) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Analyses"),
    el("p", null, "Models run only on datasets you loaded. Every result lists the dataset hashes, code version and parameters."))));
  if (!store.datasets.length) {
    root.append(emptyState());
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
  const qp = new URLSearchParams(location.hash.split("?")[1] || "");
  const wantDs = qp.get("ds") || store.activeDatasetId;
  const wantBundle = qp.get("bundle") === "1";
  let current = analyses.find((a) => a.id === qp.get("a")) || analyses[0];

  // ---- one dataset context for the whole page
  const dsId = uid("ds");
  const dsSel = datasetSelect(store.datasets, dsId);
  dsSel.dataset.testid = "analysis-dataset";
  dsSel.value = store.datasets.some((d) => d.id === wantDs) ? wantDs : store.datasets[store.datasets.length - 1].id;
  setActiveDataset(dsSel.value);
  const bundlePreset = el("select", { id: "bundle-preset" }, ["full_stock", "quick", "risk_focus"].map((p) => el("option", { value: p }, niceName(p))));
  const bundleBtn = el("button", { class: "btn", type: "button", "data-testid": "run-bundle" }, "Full Stock Analysis (Tearsheet)");
  const context = el("section", { class: "card context-bar", "aria-label": "Dataset and tearsheet" },
    field("Dataset", dsSel, dsId), field("Tearsheet preset", bundlePreset, "bundle-preset"), bundleBtn);

  const out = el("div", { "data-testid": "analysis-output", class: "output" });
  const formHost = el("div");

  // ---- catalogue: a grouped native listbox (keyboard and screen-reader support built in); a dropdown on small screens
  const searchIn = el("input", { id: "analysis-search", type: "search", placeholder: "Filter " + analyses.length + " analyses", "data-testid": "analysis-search", autocomplete: "off", "aria-label": "Filter analyses" });
  const narrow = matchMedia("(max-width: 860px)").matches;
  const anSel = el("select", { id: "analysis-select", class: "catalogue-list", "data-testid": "catalogue", size: narrow ? null : "30", "aria-label": "Analysis" });
  const found = el("p", { class: "hint muted", role: "status", "data-testid": "catalogue-status" });
  const onlyFit = el("input", { type: "checkbox", id: "only-fit", "data-testid": "only-runnable" });
  const categories = categoriesOf(analyses);
  let unfit = new Map(); // analysis id -> why the chosen dataset cannot be used for it; empty until its columns are known
  let unfitFor = null;
  function paintCatalogue() {
    const q = searchIn.value.trim().toLowerCase();
    const hits = analyses.filter((a) => (!q || (a.title + " " + a.id + " " + (a.description || "")).toLowerCase().includes(q)) && !(onlyFit.checked && unfit.has(a.id)));
    anSel.replaceChildren();
    for (const cat of categories) {
      const rows = hits.filter((a) => categoryOf(a) === cat);
      if (!rows.length) continue;
      anSel.append(el("optgroup", { label: cat + " (" + rows.length + ")" }, rows.map((a) => {
        const no = unfit.get(a.id);
        return el("option", { value: a.id, class: no ? "unfit" : null, title: (no ? "Cannot run on this dataset: " + no.text + " " : "") + (a.description || a.title) },
          (no ? "\u2715 " : "") + a.title + (no ? " (" + no.short + ")" : ""));
      })));
    }
    anSel.value = hits.includes(current) ? current.id : "";
    const blocked = hits.filter((a) => unfit.has(a.id)).length;
    found.textContent = !hits.length ? "No matching analyses." : [q ? hits.length + " match(es)." : "",
      blocked ? blocked + " of " + hits.length + " cannot run on this dataset (marked \u2715)." : ""].filter(Boolean).join(" ");
    if ((q || onlyFit.checked) && hits.length && !hits.includes(current)) pick(hits[0].id);
  }
  function pick(id) {
    current = analyses.find((a) => a.id === id) || current;
    anSel.value = current.id;
    build();
  }
  anSel.addEventListener("change", () => pick(anSel.value));
  searchIn.addEventListener("input", paintCatalogue);
  onlyFit.addEventListener("change", paintCatalogue);
  paintCatalogue();

  root.append(context, el("div", { class: "split" },
    el("aside", { class: "card catalogue", "aria-label": "Analysis catalogue" }, searchIn,
      el("label", { class: "chk", for: "only-fit" }, onlyFit, "Only what this dataset can run"), found, anSel),
    el("div", { class: "workspace" }, el("section", { class: "card", "aria-label": "Run an analysis" }, formHost), out)));

  async function runBundle() {
    const dsVal = dsSel.value;
    setActiveDataset(dsVal);
    try {
      const r = await runWithProgress(out, bundleBtn, "tearsheet (" + niceName(bundlePreset.value) + ")", "Runs several analyses in sequence.",
        (signal, job) => sendJSON("/api/research/bundle", "POST", { dataset_id: dsVal, preset: bundlePreset.value }, signal, job));
      clear(out);
      const sum = r.summary || {};
      out.append(
        el("h2", null, "Research Tearsheet: " + r.label + " (" + r.column + ")"),
        el("p", { class: "muted" }, "Preset: " + r.preset + " | ok: " + sum.ok + ", skipped: " + sum.skipped + ", errors: " + sum.error),
        saveControl({ kind: "research_bundle", request: { dataset_id: dsVal, preset: bundlePreset.value }, response: r }),
      );
      const jump = [];
      const heading = out.querySelector("h2");
      for (const s of r.sections || []) {
        const det = el("details", { class: "card section", open: s.status === "ok" }, el("summary", null, s.title + " [" + s.status + "]"));
        if (s.status === "ok") renderResult(det, s.result);
        else det.append(el("p", { class: "muted" }, s.reason || s.status));
        out.append(det);
        const n = s.status === "ok" ? resultWarnings(s.result).items.length : 0;
        jump.push([s.title + (n ? " (" + n + (n === 1 ? " warning)" : " warnings)") : ""), det]);
      }
      const nav = sectionIndex(jump);
      if (nav && jump.length) jump[0][1].before(nav);
      out.append(provenanceBlock(r.provenance));
      focusResult(heading, bundleBtn);
    } catch (err) {
      clear(out);
      out.append(errorBox(err), errorHint(err) || "");
    }
  }
  bundleBtn.addEventListener("click", runBundle);

  let buildSeq = 0;
  async function build() {
    const mine = ++buildSeq;
    const a = current;
    clear(out); // never leave a previous analysis' result under a new form
    clear(formHost);
    const ds = store.datasets.find((d) => d.id === dsSel.value);
    setActiveDataset(ds.id);
    let info;
    try {
      info = await datasetInfo(ds.id);
    } catch (e) {
      if (mine === buildSeq) formHost.append(errorBox(e), errorHint(e) || "");
      return;
    }
    if (mine !== buildSeq) return;
    if (unfitFor !== ds.id) { // redrawn only for another dataset: redrawing on every choice would scroll the list under the cursor
      unfitFor = ds.id;
      unfit = new Map(analyses.map((x) => [x.id, whyNot(x, info, ds.rows)]).filter(([, v]) => v));
      paintCatalogue();
      if (mine !== buildSeq) return; // the filter moved on to another analysis
    }
    const shape = shapeOf(a);
    const chain = shape === "chain";
    const inp = (a.inputs || [])[0] || { kind: "series" };
    const panel = inp.kind === "panel";

    // ---- column inputs
    const inputs = el("div", { class: "inputs" });
    let selectedCols = () => [];
    const fixedBlock = unfit.has(a.id) ? unfit.get(a.id).text : "";
    let colSel = null;
    let mapping = null;
    if (chain) {
      const c = chainMapping(info.all);
      mapping = c.map;
      inputs.append(el("div", { class: "notice", "data-testid": "chain-mapping" }, el("strong", null, "Columns read from the file (by name): "),
        Object.entries(mapping).filter(([, v]) => v).map(([k, v]) => k + " = " + v).join(", ") || "none recognised"));
    } else if (panel) {
      const def = panelDefault(a.id, info.numeric, shape);
      const boxes = info.numeric.map((c) => el("input", { type: "checkbox", value: c, checked: def.selected.includes(c) }));
      const count = el("span", { class: "muted mono", "data-testid": "col-count" });
      const set = (on) => { boxes.forEach((b) => { b.checked = on; }); boxes[0]?.dispatchEvent(new Event("change", { bubbles: true })); };
      selectedCols = () => boxes.filter((b) => b.checked).map((b) => b.value);
      const fs = el("fieldset", { class: "checklist", "data-testid": "column-list" }, el("legend", null, "Columns (numeric only)"),
        boxes.map((b) => el("label", { class: "chk" }, b, b.value)),
        el("div", { class: "row checklist-tools" }, count, el("button", { type: "button", class: "btn small", onclick: () => set(true) }, "All"),
          el("button", { type: "button", class: "btn small", onclick: () => set(false) }, "None")));
      fs.addEventListener("change", () => { count.textContent = selectedCols().length + " of " + boxes.length + " selected"; });
      count.textContent = selectedCols().length + " of " + boxes.length + " selected";
      inputs.append(fs);
      if (def.hint) inputs.append(el("p", { class: "hint muted", "data-testid": "col-hint" }, def.hint));
    } else {
      const id = uid("col");
      const pre = pickPriceColumn(info.numeric);
      colSel = el("select", { id, "data-testid": "analysis-column" },
        pre ? null : el("option", { value: "" }, "Choose a column..."),
        info.numeric.map((c) => el("option", { value: c, selected: c === pre }, c)));
      selectedCols = () => (colSel.value ? [colSel.value] : []);
      inputs.append(field("Column", colSel, id));
      if (!pre && info.numeric.length) inputs.append(el("p", { class: "hint muted" }, "No column is clearly the price series, so none is preselected."));
      const adj = el("p", { class: "hint muted", "data-testid": "adj-note" }, adjNote(info.numeric, pre));
      colSel.addEventListener("change", () => { adj.textContent = adjNote(info.numeric, colSel.value); });
      inputs.append(adj);
    }

    // ---- parameters
    const specs = (a.params || []).map((p) => {
      if (a.id === "rb_trade_mc" && p.name === "source" && (a.params.find((x) => x.name === "rule") || {}).default === "none")
        return { ...p, default: "returns_as_trades" }; // the only source that works without a rule
      return p;
    });
    const pf = paramFields(specs, { cols: panel && !chain ? info.numeric : [] });
    const colParams = [];
    for (const p of specs) {
      if (!panel || chain || !(COLUMN_PARAMS.has(p.name) || p.name === "factor_columns")) continue;
      const c = pf.control(p.name);
      if (p.name === "factor_columns") {
        const hidden = c.input;
        const boxes = info.numeric.map((n) => el("input", { type: "checkbox", value: n }));
        const fs = el("fieldset", { class: "checklist" }, el("legend", null, "Factor columns"), boxes.map((b) => el("label", { class: "chk" }, b, b.value)));
        fs.addEventListener("change", () => {
          const v = boxes.filter((b) => b.checked).map((b) => b.value);
          hidden.value = v.length ? JSON.stringify(v) : "";
        });
        hidden.type = "hidden";
        c.node.querySelector("label").remove();
        c.node.prepend(fs);
      } else {
        const sel = el("select", { id: c.input.id, "data-param": p.name });
        c.input.replaceWith(sel);
        c.input = sel;
        colParams.push({ p, sel });
      }
    }
    // values() reads the live control, so hand it the replacement pickers
    const values = () => {
      const v = pf.values();
      for (const { p, sel } of colParams) v[p.name] = sel.value;
      return v;
    };
    function syncColumnParams() {
      const cols = selectedCols();
      for (const { p, sel } of colParams) {
        const prev = sel.value;
        const required = needsChoice(a.id, p.name, cols.length);
        sel.replaceChildren(el("option", { value: "" }, required ? "Choose..." : "(automatic)"), ...cols.map((c) => el("option", { value: c }, c)));
        sel.value = cols.includes(prev) ? prev : "";
      }
    }
    if (a.id === "rb_trade_mc") {
      const rule = pf.control("rule"), source = pf.control("source");
      if (rule && source) rule.input.addEventListener("change", () => { source.input.value = rule.input.value === "none" ? "returns_as_trades" : "rule_trades"; });
    }

    const why = el("p", { class: "why", id: uid("why"), "data-testid": "run-why" });
    const runBtn = el("button", { class: "btn primary", type: "submit", "data-testid": "run", "aria-describedby": why.id }, "Run");
    function blocker() {
      if (fixedBlock) return fixedBlock;
      const cols = selectedCols();
      if (!chain && !panel && !cols.length) return "Choose a column.";
      if (!chain && panel && cols.length < 2) return "Select at least two columns.";
      const v = values();
      for (const { p } of colParams) if (needsChoice(a.id, p.name, cols.length) && !v[p.name]) return "Choose: " + paramLabel(p) + ".";
      if (a.id === "pf_factor" && !v.factor_columns) return "Tick the factor columns.";
      if (a.id === "st_scenario" && !String(v.shocks || "").trim()) return "Type at least one shock.";
      if (chain) {
        if (mapping.expiry && !mapping.tau && !mapping.dte && !mapping.valuation_date && !v.valuation_date) return "Enter the valuation date (YYYY-MM-DD).";
        if (!mapping.underlying && !v.spot) return "Enter the spot price (the file has no underlying column).";
      }
      return "";
    }
    let busy = false;
    function refreshState() {
      const b = blocker();
      why.textContent = b;
      if (!busy) runBtn.disabled = !!b;
    }

    const form = el("form", { novalidate: true, onsubmit: async (e) => {
      e.preventDefault();
      if (blocker()) return refreshState();
      const bad = pf.invalid();
      if (bad) { bad.focus(); return; }
      const body = { dataset_id: dsSel.value, params: values() };
      if (!chain) body[panel ? "columns" : "column"] = panel ? selectedCols() : selectedCols()[0];
      busy = true;
      try {
        const r = await runWithProgress(out, runBtn, a.title, SLOW[a.id],
          (signal, job) => sendJSON("/api/analyses/" + encodeURIComponent(a.id) + "/run", "POST", body, signal, job));
        if (mine !== buildSeq) return;
        clear(out);
        const used = chain ? Object.values(mapping).filter(Boolean).join(", ") : [].concat(body.columns || body.column).join(", ");
        out.append(el("h2", null, a.title + ": result"),
          el("p", { class: "muted mono run-meta", "data-testid": "run-meta" },
            "Dataset: " + ds.label + " | " + (chain || panel ? "Columns: " : "Column: ") + used + " | run " + new Date().toLocaleTimeString()),
          saveControl({ kind: "analysis", request: { analysis: a.id, ...body }, response: r }));
        renderResult(out, r.result);
        out.append(provenanceBlock(r.provenance));
        focusResult(out.querySelector("h2"), runBtn);
      } catch (err) {
        if (mine !== buildSeq) return;
        clear(out);
        out.append(errorBox(err), errorHint(err) || "");
      } finally {
        busy = false;
        refreshState();
      }
    } },
      inputs,
      pf.nodes.length ? el("div", { class: "row params" }, pf.nodes) : null,
      el("div", { class: "row run-row" }, runBtn, why));
    const changed = () => {
      syncColumnParams();
      refreshState();
      if (out.querySelector("[data-testid=result]") && !out.querySelector("[data-testid=stale]"))
        out.prepend(el("div", { class: "notice stale", role: "status", "data-testid": "stale" }, "Inputs changed since this result was computed. Press Run to update it."));
    };
    form.addEventListener("input", changed);
    form.addEventListener("change", changed);
    formHost.append(el("h2", null, a.title), el("p", { class: "muted desc" }, a.description || ""),
      inp.min_rows ? el("p", { class: "hint muted" }, "Needs at least " + inp.min_rows + " rows; this dataset has " + ds.rows + ".") : null, form);
    syncColumnParams();
    refreshState();
  }
  dsSel.addEventListener("change", build);
  await build();
  if (wantBundle) await runBundle();
}
