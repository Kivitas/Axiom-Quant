import { getJSON, sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provBadge } from "./ui.js";
import { createPriceChart } from "./pchart.js";

// Indicator names and their editable parameter keys (the server computes everything; these are only the request knobs).
const IND = {
  sma: { period: 20 }, ema: { period: 20 }, wma: { period: 20 }, rsi: { period: 14 }, macd: { fast: 12, slow: 26, signal: 9 },
  bollinger: { period: 20, k: 2 }, atr: { period: 14 }, stochastic: { k_period: 14, d_period: 3 }, adx: { period: 14 }, donchian: { period: 20 },
  vwap: {}, obv: {}, rolling_vol: { period: 20 },
};
const TYPES = [["candles", "Candles"], ["ohlc", "OHLC bars"], ["line", "Line"], ["area", "Area"]];
const CHUNK = 2000;

async function loadAll(ds) {
  const dates = [];
  const columns = {};
  let off = 0;
  const total = ds.rows || 0;
  for (;;) {
    const r = await getJSON("/api/datasets/" + encodeURIComponent(ds.id) + "?limit=" + CHUNK + "&offset=" + off);
    const sr = r.series;
    if (!sr.dates.length) break;
    for (const d of sr.dates) dates.push(d);
    for (const k of Object.keys(sr.columns)) (columns[k] = columns[k] || []).push(...sr.columns[k]);
    off += sr.dates.length;
    if (off >= total) break;
  }
  return { dates, columns };
}

function ohlcFrom(columns) {
  const m = {};
  for (const k of Object.keys(columns)) m[k.toLowerCase()] = columns[k];
  if (m.open && m.high && m.low && m.close) return { ohlc: { open: m.open, high: m.high, low: m.low, close: m.close, volume: m.volume || null }, values: null };
  const v = m.close || m.value || columns[Object.keys(columns)[0]] || [];
  return { ohlc: null, values: v, volume: m.volume || null };
}

export async function render(root, ctx) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Chart"),
    el("p", null, "Candles, indicators and panes for a dataset you loaded. Nothing is drawn without data from a provider or your upload."))));
  if (!store.datasets.length) {
    root.append(emptyState(() => {}));
    return;
  }
  const want = new URLSearchParams(location.hash.split("?")[1] || "").get("ds");
  const dsId = uid("chds");
  const dsSel = el("select", { id: dsId, "data-testid": "chart-dataset" },
    store.datasets.map((d) => el("option", { value: d.id, selected: d.id === want }, d.label + " (" + d.id + ")")));
  const typeId = uid("ctype");
  const typeSel = el("select", { id: typeId, "data-testid": "chart-type" }, TYPES.map(([v, l]) => el("option", { value: v }, l)));
  const logBtn = el("button", { class: "btn", type: "button", "aria-pressed": "false", "data-testid": "log-toggle" }, "Log scale");
  const volCb = el("input", { type: "checkbox", id: "vol-cb", checked: true });
  const note = el("div", { class: "muted", "data-testid": "chart-note" });
  const provHost = el("div");
  const chartHost = el("div", { "data-testid": "chart-host" });
  const indSel = el("select", { id: "ind-select", "data-testid": "ind-select" }, Object.keys(IND).map((k) => el("option", { value: k }, k)));
  const indParams = el("div", { class: "row", "data-testid": "ind-params" });
  const addBtn = el("button", { class: "btn primary", type: "button", "data-testid": "ind-add" }, "Add indicator");
  const chips = el("ul", { class: "chips", "data-testid": "ind-list", "aria-label": "Active indicators" });
  const errHost = el("div", { "aria-live": "polite" });

  root.append(el("section", { class: "card", "aria-label": "Chart settings" },
    el("div", { class: "row" }, field("Dataset", dsSel, dsId), field("Chart type", typeSel, typeId),
      el("div", { class: "field", style: "flex:0 0 auto" }, el("label", null, "Scale"), logBtn),
      el("label", { class: "chk", for: "vol-cb", style: "align-self:flex-end;padding-bottom:8px" }, volCb, "Volume")),
    el("div", { class: "row", style: "margin-top:12px;align-items:flex-end" }, field("Indicator", indSel, "ind-select"), indParams, el("div", null, addBtn)),
    chips, note), errHost, provHost, chartHost);

  let data = null;
  let chart = null;
  let active = [];
  let seq = 0;
  let loadTok = 0;

  function drawParams() {
    clear(indParams);
    const def = IND[indSel.value];
    for (const [k, v] of Object.entries(def)) {
      const id = uid("ip");
      indParams.append(field(k, el("input", { id, type: "number", step: "any", value: v, "data-param": k, required: true }), id));
    }
    if (!Object.keys(def).length) indParams.append(el("span", { class: "muted" }, "no parameters"));
  }
  indSel.addEventListener("change", drawParams);
  drawParams();

  function alignTo(x, arr) {
    if (!x || x === data.dates) return arr;
    const idx = new Map(data.dates.map((d, i) => [String(d), i]));
    const out = new Array(data.dates.length).fill(null);
    x.forEach((d, j) => { const i = idx.get(String(d)); if (i !== undefined) out[i] = arr[j]; });
    return out;
  }
  function applyIndicators() {
    const overlays = [];
    const panes = [];
    for (const it of active) {
      for (const sr of it.series) {
        const names = Object.keys(sr.columns || {});
        if (sr.panel === "price") {
          for (const nm of names) overlays.push({ name: names.length > 1 ? sr.title + " " + nm : sr.title, values: alignTo(sr.x || sr.dates, sr.columns[nm]) });
        } else {
          panes.push({ title: sr.title, lines: names.map((nm) => ({ name: names.length > 1 ? nm : sr.title, values: alignTo(sr.x || sr.dates, sr.columns[nm]), kind: /hist/i.test(nm) ? "bars" : "line" })) });
        }
      }
    }
    chart.__chart.update({ overlays, panes });
    clear(chips);
    for (const it of active) {
      const rm = el("button", { class: "btn small", type: "button", "aria-label": "Remove " + it.label, "data-testid": "ind-remove" }, "Remove");
      rm.addEventListener("click", () => {
        active = active.filter((x) => x !== it);
        applyIndicators();
        addBtn.focus();
      });
      chips.append(el("li", { "data-indicator": it.name }, el("span", { class: "mono" }, it.label), rm));
    }
  }

  addBtn.addEventListener("click", async () => {
    if (!chart) return;
    clear(errHost);
    const name = indSel.value;
    const params = {};
    for (const inp of indParams.querySelectorAll("input[data-param]")) {
      if (inp.value === "") { errHost.append(errorBox({ type: "ValidationError", message: "parameter " + inp.dataset.param + " is empty" })); return; }
      params[inp.dataset.param] = parseFloat(inp.value);
    }
    addBtn.disabled = true;
    try {
      const r = await sendJSON("/api/indicators", "POST", { dataset_id: dsSel.value, indicators: [{ name, params }] });
      const label = name + (Object.keys(params).length ? "(" + Object.values(params).join(",") + ")" : "");
      active.push({ id: ++seq, name, params, label, series: r.series || [], provenance: r.provenance });
      applyIndicators();
    } catch (e) {
      errHost.append(errorBox(e));
    } finally {
      addBtn.disabled = false;
    }
  });

  logBtn.addEventListener("click", () => {
    if (!chart) return;
    const on = logBtn.getAttribute("aria-pressed") !== "true";
    logBtn.setAttribute("aria-pressed", String(on));
    chart.__chart.update({ log: on });
    syncNote();
  });
  typeSel.addEventListener("change", () => chart && chart.__chart.update({ type: typeSel.value }));
  volCb.addEventListener("change", () => chart && chart.__chart.update({ volume: volCb.checked }));

  function syncNote() {
    const pos = chart.__chart.positive();
    const wantLog = logBtn.getAttribute("aria-pressed") === "true";
    note.textContent = wantLog && !pos ? "Log scale needs strictly positive prices; this dataset has values at or below zero, so the linear scale is used." : "";
  }

  async function load() {
    const tok = ++loadTok;
    clear(chartHost);
    clear(errHost);
    clear(provHost);
    active = [];
    clear(chips);
    chart = null;
    const ds = store.datasets.find((d) => d.id === dsSel.value);
    chartHost.append(el("div", { class: "notice" }, "Loading dataset..."));
    try {
      data = await loadAll(ds);
    } catch (e) {
      if (tok !== loadTok) return;
      clear(chartHost);
      errHost.append(errorBox(e));
      return;
    }
    if (tok !== loadTok) return;
    clear(chartHost);
    const sp = ohlcFrom(data.columns);
    const hasOhlc = !!sp.ohlc;
    for (const o of typeSel.options) o.disabled = !hasOhlc && (o.value === "candles" || o.value === "ohlc");
    if (!hasOhlc && (typeSel.value === "candles" || typeSel.value === "ohlc")) typeSel.value = "line";
    if (hasOhlc && typeSel.value === "line" && !typeSel.dataset.touched) typeSel.value = "candles";
    for (const o of indSel.options) o.disabled = o.value === "vwap" && !(sp.ohlc && sp.ohlc.volume);
    note.textContent = hasOhlc ? "" : "This dataset has no open/high/low/close columns, so it is drawn as a line.";
    const p = ds && (Array.isArray(ds.provenance) ? ds.provenance[0] : ds.provenance);
    provHost.append(el("div", { class: "row", style: "margin:12px 0" }, el("span", { class: "muted" }, "Source:"), provBadge(p)));
    const intraday = data.dates.some((d) => String(d).length > 10 && !/[T ]00:00(:00)?/.test(String(d).slice(10, 19)));
    chart = createPriceChart(chartHost, {
      title: ds ? ds.label : "", dates: data.dates, ohlc: sp.ohlc, values: sp.values,
      type: typeSel.value, log: logBtn.getAttribute("aria-pressed") === "true", volume: volCb.checked, interval: intraday ? "intraday" : "daily",
    });
    syncNote();
  }
  typeSel.addEventListener("change", () => { typeSel.dataset.touched = "1"; });
  dsSel.addEventListener("change", load);
  await load();
}
