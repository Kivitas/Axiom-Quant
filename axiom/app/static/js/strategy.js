// Strategy tester: rule picker + params + costs + stops, and the result view (price with buy/sell markers, equity vs buy-and-hold,
// drawdown, metrics and trades). Everything shown comes from the /api/simlab/run response.
import { sendJSON } from "./api.js";
import { el, clear, errorBox, errorHint, field, uid, provBadge, provenanceBlock, dsLabel, focusResult } from "./ui.js";
import { renderTable, normSeries, warningBox } from "./results.js";
import { drawLineChart } from "./chart.js";
import { createPriceChart } from "./pchart.js";
import { saveControl } from "./save.js";
import { store } from "./store.js";
import { datasetInfo, pickPriceColumn, adjNote, low, NO_NUMERIC } from "./columns.js";
import { rulesFor, niceName, paramLabel } from "./meta.js";
import { describeParam } from "./forms.js";
import { runWithProgress } from "./run.js";

const SIM_MARK = "SIMULATION - not market data";
const REAL_MARK = "SIMULATED ON REAL DATA - no real orders";
const COSTS = ["initial_cash", "fee_bps", "slippage_bps", "position_fraction"];
const RISK = ["stop_loss_pct", "take_profit_pct", "allow_short"];

function pickOhlc(cols) {
  const m = {};
  for (const k of Object.keys(cols)) m[k.toLowerCase()] = cols[k];
  return m;
}

export function priceSpecFrom(ns) {
  const m = pickOhlc(ns.columns || {});
  if (m.open && m.high && m.low && m.close) return { ohlc: { open: m.open, high: m.high, low: m.low, close: m.close, volume: m.volume || null }, values: null };
  const first = m.close || m.value || Object.values(ns.columns || {})[0] || [];
  return { ohlc: null, values: first };
}

export function renderStrategy(container, result, { watermark = null } = {}) {
  const r = result || {};
  const wrap = el("div", { class: "stack", "data-testid": "strategy-result" });
  container.append(wrap);
  const [warn, text] = warningBox(r);
  if (warn) wrap.append(warn);
  for (const t of text) wrap.append(el("p", null, typeof t === "string" ? t : JSON.stringify(t)));
  const series = (r.series || []).map((x) => ({ raw: x, ns: normSeries(x) }));
  let markers = r.markers || [];
  const isPrice = (x) => /price/i.test(x.ns.title) || /price/i.test(x.raw.panel || "");
  const price = series.find(isPrice);
  const rest = series.filter((x) => x !== price);
  if (price) {
    if (!markers.length && price.raw.markers) markers = price.raw.markers;
    const ps = priceSpecFrom(price.ns);
    const c = createPriceChart(wrap, {
      title: price.ns.title || "Price with trades", dates: price.ns.dates, ...ps, type: ps.ohlc ? "candles" : "line",
      markers, watermark, volume: true,
    });
    c.dataset.role = "strategy-price";
    wrap.append(el("div", { class: "muted legend-note" }, "Triangles up = buy, triangles down = sell (entries and exits at the simulated fill bar)."));
  }
  const metrics = (r.tables || []).filter((t) => /metric/i.test(t.title || t.name || ""));
  const other = (r.tables || []).filter((t) => !metrics.includes(t));
  const trades = other.filter((t) => /trade/i.test(t.title || t.name || ""));
  const extra = other.filter((t) => !trades.includes(t));
  const byTitle = (re) => rest.filter((x) => re.test(x.ns.title));
  const eq = byTitle(/equity/i);
  const dd = byTitle(/drawdown/i);
  const others = rest.filter((x) => !eq.includes(x) && !dd.includes(x));
  for (const x of [...eq, ...dd, ...others]) drawLineChart(wrap, { ...x.ns, watermark });
  for (const t of metrics) wrap.append(el("div", { "data-testid": "metrics-table" }, renderTable(t)));
  for (const t of extra) wrap.append(renderTable(t));
  for (const t of trades) wrap.append(el("div", { "data-testid": "trades-table" }, renderTable(t)));
  return wrap;
}

function selectFrom(id, choices, value) {
  return el("select", { id }, choices.map((c) => el("option", { value: c, selected: c === value }, niceName(c))));
}

export function strategyPanel(out, sim, datasets) {
  const specs = sim.params || [];
  const byName = Object.fromEntries(specs.map((p) => [p.name, p]));
  const ruleSpec = byName.rule;
  const choices = (ruleSpec && (ruleSpec.choices || ruleSpec.options || ruleSpec.enum)) || null;
  const card = el("section", { class: "card", style: "margin-top:12px", "aria-label": "Strategy tester settings", "data-testid": "strategy-form" });

  const dsId = uid("stds");
  const dsSel = el("select", { id: dsId, "data-testid": "strategy-dataset" }, datasets.map((d) => el("option", { value: d.id, selected: d.id === store.activeDatasetId }, dsLabel(d))));
  const dataPanel = el("div", { "data-testid": "data-panel" });
  const colId = uid("stcol");
  const colSel = el("select", { id: colId, "data-testid": "strategy-column" });
  const colNote = el("p", { class: "hint muted", "data-testid": "adj-note" });
  const why = el("p", { class: "why", "data-testid": "strategy-why" });
  let numeric = [];
  let req = 0;
  let ready = false;
  function syncColumn() {
    const col = colSel.value;
    why.textContent = !ready ? "Loading columns..." : col ? "" : numeric.length ? "Choose a price column." : NO_NUMERIC;
    runBtn.disabled = !col;
    colNote.textContent = [adjNote(numeric, col), col && low(col) !== "close" ? "Only the '" + col + "' column is used: signals and fills come from it (no open, high or low)." : ""].filter(Boolean).join(" ");
  }
  function drawPanel() {
    const mine = ++req;
    ready = false;
    clear(dataPanel);
    clear(colSel);
    const d = datasets.find((x) => x.id === dsSel.value);
    const p = d && (Array.isArray(d.provenance) ? d.provenance[0] : d.provenance);
    dataPanel.append(el("h3", null, "Data panel (real series, provenance)"), provBadge(p));
    datasetInfo(dsSel.value).then((info) => {
      if (mine !== req) return;
      numeric = info.numeric;
      const pre = pickPriceColumn(numeric);
      colSel.replaceChildren(...(pre ? [] : [el("option", { value: "" }, "Choose a column...")]),
        ...numeric.map((c) => el("option", { value: c, selected: c === pre }, c)));
      ready = true;
      syncColumn();
    }).catch((e) => { if (mine === req) dataPanel.append(errorBox(e)); });
  }
  dsSel.addEventListener("change", () => { drawPanel(); syncColumn(); });
  colSel.addEventListener("change", syncColumn);

  const ruleId = uid("rule");
  const ruleCtl = choices ? selectFrom(ruleId, choices, ruleSpec.default) : el("input", { id: ruleId, type: "text", value: (ruleSpec && ruleSpec.default) || "" });
  const controls = {};
  function mk(p) {
    const id = uid("sp");
    const t = String(p.type || "").toLowerCase();
    let input;
    if (t.startsWith("bool")) input = el("input", { id, type: "checkbox", checked: !!p.default });
    else if (t === "int" || t === "integer" || t === "float" || t === "number")
      input = el("input", { id, type: "number", value: p.default ?? "", min: p.min, max: p.max, step: t.startsWith("int") ? "1" : "any", placeholder: p.default == null ? "off" : null });
    else input = el("input", { id, type: "text", value: p.default ?? "" });
    controls[p.name] = { p, t, input };
    const node = field(paramLabel(p), input, id);
    node.dataset.param = p.name;
    describeParam(node, input, p);
    return { node, p };
  }
  const costBox = el("div", { class: "row" });
  const riskBox = el("div", { class: "row" });
  const ruleBox = el("div", { class: "row" });
  const ruleNodes = [];
  for (const p of specs) {
    if (p.name === "rule" || p.name === "compare_rules") continue;
    const m = mk(p);
    if (COSTS.includes(p.name)) costBox.append(m.node);
    else if (RISK.includes(p.name)) riskBox.append(m.node);
    else { ruleBox.append(m.node); ruleNodes.push(m); }
  }
  function syncRuleParams() {
    for (const { node, p } of ruleNodes) {
      const rules = rulesFor(p);
      const show = !rules || rules.includes(ruleCtl.value);
      node.hidden = !show;
      controls[p.name].off = !show;
    }
  }
  ruleCtl.addEventListener("change", syncRuleParams);
  syncRuleParams();

  // compare mode
  const cmpToggle = el("input", { type: "checkbox", id: "cmp-toggle", "data-testid": "compare-toggle" });
  const cmpBox = el("fieldset", { class: "cmp-box", hidden: true }, el("legend", null, "Rules to compare"));
  const cmpChecks = (choices || []).map((c) => {
    const id = uid("cmp");
    const cb = el("input", { type: "checkbox", id, value: c, checked: true });
    cmpBox.append(el("label", { for: id, class: "chk" }, cb, niceName(c)));
    return cb;
  });
  cmpBox.append(el("p", { class: "muted", style: "margin:6px 0 0;flex-basis:100%" }, "Trying several rules and keeping the best inflates the odds that it is luck. The result reports how many rules were tried."));
  cmpToggle.addEventListener("change", () => { cmpBox.hidden = !cmpToggle.checked; });

  const seedId = uid("seed");
  const seed = el("input", { id: seedId, type: "number", step: "1", value: "0", required: true });
  const runBtn = el("button", { class: "btn primary", type: "submit", "data-testid": "run-strategy" }, "Run strategy test");
  drawPanel();
  syncColumn();
  const form = el("form", {
    onsubmit: async (e) => {
      e.preventDefault();
      clear(out);
      const params = { rule: ruleCtl.value };
      for (const [name, { p, t, input, off }] of Object.entries(controls)) {
        if (off) continue;
        if (t.startsWith("bool")) params[name] = input.checked;
        else if (t === "int" || t === "integer") { if (input.value !== "") params[name] = parseInt(input.value, 10); }
        else if (t === "float" || t === "number") { if (input.value !== "") params[name] = parseFloat(input.value); }
        else if (input.value !== "") params[name] = input.value;
        void p;
      }
      if (cmpToggle.checked) params.compare_rules = cmpChecks.filter((c) => c.checked).map((c) => c.value);
      const body = { simulator: sim.id, params, seed: parseInt(seed.value, 10) || 0, dataset_id: dsSel.value, column: colSel.value };
      try {
        const r = await runWithProgress(out, runBtn, "strategy test", cmpToggle.checked ? "Comparing several rules takes longer." : "",
          (signal, job) => sendJSON("/api/simlab/run", "POST", body, signal, job));
        clear(out);
        const marks = [r.watermark || SIM_MARK];
        if (!marks.includes(REAL_MARK)) marks.push(REAL_MARK);
        out.append(el("div", { class: "sim-banner static", "data-testid": "result-banner" }, r.banner || REAL_MARK));
        out.append(el("p", { class: "muted mono run-meta", "data-testid": "run-meta" }, "Price column used for signals: " + body.column));
        out.append(saveControl({ kind: "strategy_test", request: body, response: r }));
        renderStrategy(out, r.result, { watermark: marks });
        out.append(provenanceBlock(r.provenance));
        focusResult(out.querySelector("[data-testid=result-banner]"), runBtn);
      } catch (err) {
        clear(out);
        out.append(errorBox(err), errorHint(err) || "");
      }
    },
  },
  el("div", { class: "row" }, field("Dataset", dsSel, dsId), field("Rule", ruleCtl, ruleId), field("Price column", colSel, colId), field("Seed", seed, seedId)),
  dataPanel, colNote,
  el("h3", { class: "grp" }, "Rule parameters"), ruleBox,
  el("h3", { class: "grp" }, "Costs and sizing"), costBox,
  el("h3", { class: "grp" }, "Stops and direction (long/short)"), riskBox,
  choices ? el("div", { class: "row", style: "margin-top:12px" }, el("label", { for: "cmp-toggle", class: "chk" }, cmpToggle, "Compare rules mode"), cmpBox) : null,
  el("div", { class: "row run-row", style: "margin-top:12px" }, runBtn, why));
  card.append(form);
  return card;
}
