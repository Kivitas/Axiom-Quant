import { getJSON, sendJSON } from "./api.js";
import { store, setActiveDataset } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provenanceBlock } from "./ui.js";
import { paramFields, datasetColumns, datasetSelect } from "./forms.js";
import { renderResult } from "./results.js";
import { saveControl } from "./save.js";

const CAT_RULES = [
  ["All", () => true],
  ["Core", (a) => ["describe", "volatility", "regimes", "var_es", "evt", "forecast", "paper_backtest"].includes(a.id)],
  ["Volatility & Options", (a) => a.id.startsWith("rv_") || a.id.startsWith("chain_") || a.id === "har_rv" || a.id === "dcc_garch"],
  ["Econometrics & Factors", (a) => ["factor_grs_fmb", "pf_factor", "iv_gmm_reg", "macro_recession_rules", "johansen_vecm", "granger", "lead_lag"].includes(a.id)],
  ["Pairs & Cointegration", (a) => ["rolling_beta", "cointegration", "johansen_vecm", "kalman_hedge", "ou_fit", "pairs_spread", "lead_lag", "granger"].includes(a.id)],
  ["Portfolio & Risk", (a) => a.id.startsWith("pf_") || a.id.startsWith("st_") || a.id.startsWith("rb_") || ["coherent_risk_cdar", "cdar_portfolio", "rmt", "portfolio"].includes(a.id)],
  ["Structure", (a) => ["hurst", "variance_ratio", "change_points", "entropy", "tail_diagnostics", "seasonality", "drawdowns", "acf_arch", "corr_network", "microstructure"].includes(a.id)],
];

function pickPreferredCol(cols) {
  const low = cols.map((c) => c.toLowerCase());
  for (const cand of ["close", "adj_close", "value", "price"]) {
    const idx = low.indexOf(cand);
    if (idx >= 0) return cols[idx];
  }
  return cols[0] || "";
}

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
  const qp = new URLSearchParams(location.hash.split("?")[1] || "");
  const wantA = qp.get("a");
  const wantDs = qp.get("ds") || store.activeDatasetId;
  const wantBundle = qp.get("bundle") === "1";

  const out = el("div", { "data-testid": "analysis-output", style: "margin-top:16px" });
  const formHost = el("div");
  const searchIn = el("input", { id: "analysis-search", type: "search", placeholder: "Filter analyses...", "data-testid": "analysis-search", autocomplete: "off" });
  const anSel = el("select", { id: "analysis-select" }, analyses.map((a) => el("option", { value: a.id, selected: a.id === wantA }, a.title)));
  const desc = el("p", { class: "muted" });
  let activeCat = "All";
  const catBar = el("div", { class: "row", style: "gap:4px;margin:8px 0" });

  function filterSelect() {
    const q = searchIn.value.trim().toLowerCase();
    const rule = (CAT_RULES.find(([c]) => c === activeCat) || CAT_RULES[0])[1];
    const filtered = analyses.filter((a) => rule(a) && (!q || (a.title + " " + a.id + " " + (a.description || "")).toLowerCase().includes(q)));
    const prev = anSel.value;
    if (!filtered.length) {
      anSel.replaceChildren(el("option", { value: "", disabled: true, selected: true }, "No matching analyses"));
      clear(formHost);
      desc.textContent = "Try clearing the search box or choosing another category.";
      return;
    }
    anSel.replaceChildren(...filtered.map((a) => el("option", { value: a.id }, a.title)));
    if (filtered.some((a) => a.id === prev)) anSel.value = prev;
    if (anSel.value !== prev || !formHost.children.length) build();
  }

  for (const [catName] of CAT_RULES) {
    const btn = el("button", {
      class: "btn small" + (catName === activeCat ? " primary" : ""), type: "button",
      onclick: () => {
        activeCat = catName;
        [...catBar.children].forEach((b) => b.classList.toggle("primary", b.textContent === activeCat));
        filterSelect();
      },
    }, catName);
    catBar.append(btn);
  }
  searchIn.addEventListener("input", filterSelect);

  const bundleDsId = uid("bds");
  const bundleDsSel = datasetSelect(store.datasets, bundleDsId);
  if (wantDs && store.datasets.some((d) => d.id === wantDs)) bundleDsSel.value = wantDs;
  const bundlePreset = el("select", { id: "bundle-preset" },
    ["full_stock", "quick", "risk_focus"].map((p) => el("option", { value: p }, p)));
  const bundleBtn = el("button", { class: "btn primary", type: "button", "data-testid": "run-bundle" }, "Full Stock Analysis (Tearsheet)");

  async function runBundle() {
    clear(out);
    bundleBtn.disabled = true;
    const dsVal = bundleDsSel.value;
    setActiveDataset(dsVal);
    out.append(el("div", { class: "notice" }, "Running tearsheet bundle (" + bundlePreset.value + ")..."));
    try {
      const r = await sendJSON("/api/research/bundle", "POST", { dataset_id: dsVal, preset: bundlePreset.value });
      clear(out);
      const sum = r.summary || {};
      out.append(
        el("h2", null, "Research Tearsheet: " + r.label + " (" + r.column + ")"),
        el("p", { class: "muted" }, "Preset: " + r.preset + " | ok: " + sum.ok + ", skipped: " + sum.skipped + ", errors: " + sum.error),
        saveControl({ kind: "research_bundle", request: { dataset_id: dsVal, preset: bundlePreset.value }, response: r }),
      );
      for (const s of r.sections || []) {
        const det = el("details", { class: "card", open: s.status === "ok", style: "margin-top:10px" },
          el("summary", { style: "cursor:pointer;font-weight:600" }, s.title + " [" + s.status + "]"));
        if (s.status === "ok") {
          renderResult(det, s.result);
        } else {
          det.append(el("p", { class: "muted" }, s.reason || s.status));
        }
        out.append(det);
      }
      out.append(provenanceBlock(r.provenance));
    } catch (err) {
      clear(out);
      out.append(errorBox(err));
    } finally {
      bundleBtn.disabled = false;
    }
  }
  bundleBtn.addEventListener("click", runBundle);

  const bundleCard = el("section", { class: "card", "aria-label": "Full stock tearsheet" },
    el("div", { class: "row", style: "align-items:flex-end" },
      field("Dataset", bundleDsSel, bundleDsId),
      field("Preset", bundlePreset, "bundle-preset"),
      bundleBtn));

  const card = el("section", { class: "card", "aria-label": "Run an analysis", style: "margin-top:12px" },
    el("div", { class: "row" }, field("Search", searchIn, "analysis-search"), field("Analysis", anSel, "analysis-select")),
    catBar, desc, formHost);
  root.append(bundleCard, card, out);

  async function build() {
    clear(formHost);
    const a = analyses.find((x) => x.id === anSel.value);
    if (!a) return;
    desc.textContent = a.description || "";
    const dsId = uid("ds");
    const dsSel = datasetSelect(store.datasets, dsId);
    const preferDs = (store.activeDatasetId && store.datasets.some((d) => d.id === store.activeDatasetId)) ? store.activeDatasetId : wantDs;
    if (preferDs && store.datasets.some((d) => d.id === preferDs)) dsSel.value = preferDs;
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
      setActiveDataset(dsSel.value);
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
      const preferred = pickPreferredCol(cols);
      for (const inp of a.inputs || []) {
        const id = uid("col");
        const panel = inp.kind === "panel";
        const sel = el("select", { id, multiple: panel, size: panel ? Math.min(6, cols.length) : null },
          cols.map((c, i) => el("option", { value: c, selected: panel ? i === 0 : c === preferred }, c)));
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
  if (wantBundle) await runBundle();
}
