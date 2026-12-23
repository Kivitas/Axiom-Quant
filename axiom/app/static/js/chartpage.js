import { getJSON, sendJSON } from "./api.js";
import { store, setStatus, refresh, setActiveDataset } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, provBadge, dsLabel } from "./ui.js";
import { createPriceChart } from "./pchart.js";
import { attachDrawing } from "./draw.js";
import { startReplayUI } from "./replaypanel.js";
import { saveControl } from "./save.js";
import { pickPriceColumn, adjNote, NO_NUMERIC } from "./columns.js";
import { niceName, labelFor } from "./meta.js";

// Coarser bar sizes offered for resampling (names of rules only; the server refuses anything that would upsample).
const RESAMPLE = ["5m", "15m", "30m", "1h", "4h", "1d", "1w", "1mo"];
const SHA = /^[0-9a-f]{64}$/;

function provOf(ds) {
  return ds && (Array.isArray(ds.provenance) ? ds.provenance[0] : ds.provenance);
}

// Indicator names and their editable parameter keys (the server computes everything; these are only the request knobs).
const IND = {
  sma: { period: 20 }, ema: { period: 20 }, wma: { period: 20 }, rsi: { period: 14 }, macd: { fast: 12, slow: 26, signal: 9 },
  bollinger: { period: 20, k: 2 }, atr: { period: 14 }, stochastic: { k_period: 14, d_period: 3 }, adx: { period: 14 }, donchian: { period: 20 },
  vwap: {}, obv: {}, rolling_vol: { period: 20 },
};
const TYPES = [["candles", "Candles"], ["ohlc", "OHLC bars"], ["line", "Line"], ["area", "Area"]];
const CHUNK = 2000;

export async function loadAll(ds) {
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

export function ohlcFrom(columns) {
  const m = {};
  const numeric = Object.keys(columns).filter((k) => columns[k].some((v) => v !== null) && columns[k].every((v) => v === null || typeof v === "number"));
  for (const k of numeric) m[k.toLowerCase()] = columns[k];
  if (m.open && m.high && m.low && m.close) return { ohlc: { open: m.open, high: m.high, low: m.low, close: m.close, volume: m.volume || null }, values: null, numeric };
  // No close: draw the price-like column, else the first numeric one, and say which. Text columns are never drawn.
  const column = pickPriceColumn(numeric) || numeric[0] || null;
  return { ohlc: null, values: column ? columns[column] : [], volume: m.volume || null, column, numeric };
}

export async function render(root, ctx) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Chart"),
    el("p", null, "Candles, indicators and panes for a dataset you loaded. Nothing is drawn without data from a provider or your upload."))));
  if (!store.datasets.length) {
    root.append(emptyState(() => {}));
    return;
  }
  const want = new URLSearchParams(location.hash.split("?")[1] || "").get("ds") || store.activeDatasetId || "";
  const dsId = uid("chds");
  const dsSel = el("select", { id: dsId, "data-testid": "chart-dataset" },
    store.datasets.map((d) => el("option", { value: d.id, selected: d.id === want }, dsLabel(d))));
  const typeId = uid("ctype");
  const typeSel = el("select", { id: typeId, "data-testid": "chart-type" }, TYPES.map(([v, l]) => el("option", { value: v }, l)));
  const logBtn = el("button", { class: "btn", type: "button", "aria-pressed": "false", "data-testid": "log-toggle" }, "Log scale");
  const volCb = el("input", { type: "checkbox", id: "vol-cb", checked: true });
  const note = el("div", { class: "muted", "data-testid": "chart-note" });
  const provHost = el("div");
  const chartHost = el("div", { "data-testid": "chart-host" });
  const indSel = el("select", { id: "ind-select", "data-testid": "ind-select" }, Object.keys(IND).map((k) => el("option", { value: k }, niceName(k))));
  const indParams = el("div", { class: "row", "data-testid": "ind-params" });
  const addBtn = el("button", { class: "btn primary", type: "button", "data-testid": "ind-add" }, "Add indicator");
  const chips = el("ul", { class: "chips", "data-testid": "ind-list", "aria-label": "Active indicators" });
  const errHost = el("div", { "aria-live": "polite" });
  const replayBtn = el("button", { class: "btn", type: "button", "aria-pressed": "false", "data-testid": "replay-toggle", title: "Step through the bars with future bars hidden and paper trade" }, "Replay");
  const rsId = uid("rsm");
  const rsSel = el("select", { id: rsId, "data-testid": "resample-rule" }, RESAMPLE.map((r) => el("option", { value: r, selected: r === "1w" }, r)));
  const rsBtn = el("button", { class: "btn", type: "button", "data-testid": "resample-go", title: "Aggregate this dataset to coarser bars (creates a derived dataset; never finer bars)" }, "Resample");
  const rsOut = el("div", { "aria-live": "polite" });
  const replayHost = el("div", { "data-testid": "replay-host" });
  const saveHost = el("div", { "data-testid": "chart-save-host" });

  const PRESETS = {
    Trend: [{ name: "sma", params: { period: 20 } }, { name: "ema", params: { period: 50 } }, { name: "sma", params: { period: 200 } }],
    Momentum: [{ name: "rsi", params: { period: 14 } }, { name: "macd", params: { fast: 12, slow: 26, signal: 9 } }],
    Volatility: [{ name: "bollinger", params: { period: 20, k: 2 } }, { name: "rolling_vol", params: { period: 20 } }],
  };
  const presetBtns = [];
  const presetBar = el("div", { class: "row", style: "gap:6px;margin-top:8px;align-items:center", "data-testid": "ind-presets" },
    el("span", { class: "muted", style: "font-size:12px" }, "Presets:"),
    ...Object.entries(PRESETS).map(([label, items]) => {
      const b = el("button", { class: "btn small", type: "button", "data-preset": label.toLowerCase() }, label);
      b.addEventListener("click", () => applyPreset(items));
      presetBtns.push(b);
      return b;
    }));

  const qLinks = el("div", { class: "row", style: "gap:6px;margin-top:8px;align-items:center" });
  function syncQuickLinks() {
    const id = encodeURIComponent(dsSel.value);
    qLinks.replaceChildren(
      el("span", { class: "muted", style: "font-size:12px" }, "Quick actions:"),
      el("a", { class: "btn small", href: "#/analyses?ds=" + id }, "Analyze"),
      el("a", { class: "btn small primary", href: "#/analyses?ds=" + id + "&bundle=1" }, "Full Tearsheet"),
      el("a", { class: "btn small", href: "#/compare?ds=" + id }, "Compare"),
    );
  }
  dsSel.addEventListener("change", syncQuickLinks);
  syncQuickLinks();

  root.append(el("section", { class: "card", "aria-label": "Chart settings" },
    el("div", { class: "row" }, field("Dataset", dsSel, dsId), field("Chart type", typeSel, typeId),
      el("div", { class: "field", style: "flex:0 0 auto" }, el("label", null, "Scale"), logBtn),
      el("label", { class: "chk", for: "vol-cb", style: "align-self:flex-end;padding-bottom:8px" }, volCb, "Volume"),
      el("div", { class: "field", style: "flex:0 0 auto" }, el("label", null, "Mode"), replayBtn)),
    el("div", { class: "row", style: "margin-top:12px;align-items:flex-end" }, field("Indicator", indSel, "ind-select"), indParams, el("div", null, addBtn),
      field("Resample to", rsSel, rsId), el("div", null, rsBtn)),
    presetBar, qLinks, rsOut, chips, note), errHost, provHost, chartHost, saveHost, replayHost);

  let data = null;
  let chart = null;
  let drawCtl = null;
  let replayUI = null;
  const activeChart = () => (replayUI && replayUI.chart && replayUI.chart()) || chart;
  let active = [];
  let seq = 0;
  let loadTok = 0;

  function drawParams() {
    clear(indParams);
    const def = IND[indSel.value];
    for (const [k, v] of Object.entries(def)) {
      const id = uid("ip");
      indParams.append(field(labelFor(k), el("input", { id, type: "number", step: "any", value: v, "data-param": k, required: true }), id));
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
    if (active.some((x) => x.name === name && JSON.stringify(x.params || {}) === JSON.stringify(params))) {
      errHost.append(el("div", { class: "notice", role: "status", "data-testid": "ind-duplicate" }, "That indicator is already on the chart."));
      return;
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

  async function applyPreset(items) {
    if (!chart) return;
    clear(errHost);
    for (const b of presetBtns) b.disabled = true;
    try {
      const r = await sendJSON("/api/indicators", "POST", { dataset_id: dsSel.value, indicators: items });
      const returned = r.series || [];
      items.forEach((it, idx) => {
        const params = it.params || {};
        const sig = it.name + ":" + JSON.stringify(params);
        if (active.some((x) => x.name + ":" + JSON.stringify(x.params || {}) === sig)) return;
        const label = it.name + (Object.keys(params).length ? "(" + Object.values(params).join(",") + ")" : "");
        const sr = returned[idx] ? [returned[idx]] : [];
        active.push({ id: ++seq, name: it.name, params, label, series: sr, provenance: r.provenance });
      });
      applyIndicators();
    } catch (e) {
      errHost.append(errorBox(e));
    } finally {
      const inReplay = replayBtn.getAttribute("aria-pressed") === "true";
      for (const b of presetBtns) b.disabled = inReplay;
    }
  }

  logBtn.addEventListener("click", () => {
    const ch = activeChart();
    if (!ch) return;
    const on = logBtn.getAttribute("aria-pressed") !== "true";
    logBtn.setAttribute("aria-pressed", String(on));
    ch.__chart.update({ log: on });
    syncNote();
  });
  typeSel.addEventListener("change", () => { const ch = activeChart(); if (ch) ch.__chart.update({ type: typeSel.value }); });
  volCb.addEventListener("change", () => { const ch = activeChart(); if (ch) ch.__chart.update({ volume: volCb.checked }); });

  function syncNote() {
    const ch = activeChart();
    if (!ch) return;
    const pos = ch.__chart.positive();
    const wantLog = logBtn.getAttribute("aria-pressed") === "true";
    note.textContent = wantLog && !pos ? "Log scale needs strictly positive prices; this dataset has values at or below zero, so the linear scale is used." : baseNote;
  }

  let baseNote = "";
  // Offer only bar sizes coarser than the data's own (median spacing), matching the server's refusal to upsample.
  const SECONDS = { "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800, "1mo": 28 * 86400 };
  function syncResample() {
    const t = data.dates.map((d) => Date.parse(d)).filter(Number.isFinite);
    const gaps = t.slice(1).map((v, i) => (v - t[i]) / 1000).filter((g) => g > 0).sort((a, b) => a - b);
    const native = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 0;
    for (const o of rsSel.options) o.disabled = !native || SECONDS[o.value] <= native;
    const open = [...rsSel.options].filter((o) => !o.disabled);
    if (open.length && rsSel.selectedOptions[0]?.disabled !== false) rsSel.value = (open.find((o) => o.value === "1w") || open[0]).value;
    rsSel.disabled = !open.length;
    if (!open.length) rsBtn.disabled = true;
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
    note.textContent = hasOhlc ? "" : sp.column
      ? "This dataset has no open/high/low/close columns: column '" + sp.column + "' is drawn as a line."
      : "Nothing plottable: this dataset has no numeric column.";
    const adj = adjNote(sp.numeric, hasOhlc ? "close" : sp.column);
    if (adj) note.textContent = (note.textContent + " " + adj).trim();
    baseNote = note.textContent;
    const nothing = !hasOhlc && !sp.column;
    addBtn.disabled = replayBtn.disabled = rsBtn.disabled = nothing;
    for (const b of presetBtns) b.disabled = nothing;
    syncResample();
    if (nothing) {
      clear(saveHost);
      chartHost.append(el("div", { class: "empty", "data-testid": "chart-empty" }, el("h2", null, "Nothing to plot"), el("p", null, NO_NUMERIC),
        el("p", null, el("a", { href: "#/data" }, "Check the raw table on the Data page"))));
      setStatus({ label: ds ? ds.label : "", last: ds && ds.last_bar, bars: data.dates.length });
      return;
    }
    const p = ds && (Array.isArray(ds.provenance) ? ds.provenance[0] : ds.provenance);
    provHost.append(el("div", { class: "row", style: "margin:12px 0" }, el("span", { class: "muted" }, "Source:"), provBadge(p)));
    const intraday = data.dates.some((d) => String(d).length > 10 && !/[T ]00:00(:00)?/.test(String(d).slice(10, 19)));
    chart = createPriceChart(chartHost, {
      title: ds ? ds.label : "", dates: data.dates, ohlc: sp.ohlc, values: sp.values,
      type: typeSel.value, log: logBtn.getAttribute("aria-pressed") === "true", volume: volCb.checked, interval: intraday ? "intraday" : "daily",
    });
    syncNote();
    const sha = provOf(ds) && provOf(ds).sha256;
    drawCtl = attachDrawing(chart, { sha256: SHA.test(sha || "") ? sha : null });
    if (ds && ds.id) setActiveDataset(ds.id);
    setStatus({ label: ds ? ds.label : "", last: (ds && ds.last_bar) || String(data.dates[data.dates.length - 1] || ""), bars: data.dates.length, dataset: ds && ds.id });
    mountSave(ds);
  }

  // "Save drawings" -> Saved research (kind analysis): a table of the user's own drawings with the dataset's provenance.
  function mountSave(ds) {
    clear(saveHost);
    const req = {};
    const resp = {};
    const box = saveControl({ kind: "analysis", request: req, response: resp });
    box.dataset.testid = "chart-save";
    const saveBtn = box.querySelector("[data-testid=save-btn]");
    if (saveBtn) saveBtn.textContent = "Save chart drawings";
    box.addEventListener("click", () => {
      const anns = drawCtl ? drawCtl.getAnnotations() : [];
      const ch = chart && chart.__chart;
      const rows = anns.map((a, k) => {
        const [p1, p2] = a.points;
        let extra = a.text || "";
        if (a.type === "measure" && p2) {
          const i1 = ch.indexOf(p1.t);
          const i2 = ch.indexOf(p2.t);
          extra = "change " + (p2.p - p1.p) + " (" + (p1.p ? (((p2.p - p1.p) / Math.abs(p1.p)) * 100).toFixed(2) : "n/a") + "%), " + (i1 !== undefined && i2 !== undefined ? Math.abs(i2 - i1) : "?") + " bars";
        }
        return [k + 1, a.type, p1.t, p1.p, p2 ? p2.t : null, p2 ? p2.p : null, extra];
      });
      for (const k of Object.keys(req)) delete req[k];
      for (const k of Object.keys(resp)) delete resp[k];
      Object.assign(req, { dataset_id: ds.id, annotations: anns, view: "chart drawings" });
      Object.assign(resp, { result: {
        tables: [{ title: "Chart drawings (the dates and prices are anchors you placed, not data)", columns: ["#", "type", "anchor 1 time", "anchor 1 price", "anchor 2 time", "anchor 2 price", "note / measure"], rows }],
        series: [], text: ["Drawings are the user's own annotations on the chart of the dataset in the provenance. " + anns.length + " drawing(s)."] } });
    }, true);
    saveHost.append(box);
  }

  // ---- replay mode: future bars hidden, step/play, paper trading; indicators are off (they are computed on the whole dataset) ----
  function setReplayMode(on) {
    replayBtn.setAttribute("aria-pressed", String(on));
    addBtn.disabled = on;
    for (const b of presetBtns) b.disabled = on;
    dsSel.disabled = on;
    rsBtn.disabled = on;
    if (!on) ctx.setLeaveGuard(null);
    if (on) note.textContent = "Replay: bars after the cursor are not loaded. Indicators are off during replay because they are computed on the whole dataset and would reveal future bars.";
  }
  replayBtn.addEventListener("click", async () => {
    if (replayUI) { await replayUI.stop(false); replayUI = null; setReplayMode(false); await load(); return; }
    const ds = store.datasets.find((d) => d.id === dsSel.value);
    loadTok += 1;
    clear(chartHost);
    clear(errHost);
    clear(chips);
    clear(saveHost);
    active = [];
    chart = null;
    drawCtl = null;
    setReplayMode(true);
    replayUI = startReplayUI(replayHost, {
      ds, sha256: (provOf(ds) || {}).sha256, chartHost, ctx, chartType: () => typeSel.value,
      onStatus: async (st) => {
        if (st === "off") { replayUI = null; setReplayMode(false); await load(); } else setStatus(st);
      },
    });
  });

  rsBtn.addEventListener("click", async () => {
    clear(rsOut);
    rsBtn.disabled = true;
    try {
      const r = await sendJSON("/api/resample", "POST", { dataset_id: dsSel.value, rule: rsSel.value });
      await refresh();
      const nid = r.dataset_id;
      const made = store.datasets.find((d) => d.id === nid);
      if (made && ![...dsSel.options].some((o) => o.value === nid)) dsSel.append(el("option", { value: nid }, dsLabel(made)));
      rsOut.append(el("div", { class: "notice", role: "status", "data-testid": "resample-done" }, "Created derived dataset " + nid + " (" + r.rows + " bars). ",
        el("a", { href: "#/chart?ds=" + encodeURIComponent(nid), "data-testid": "resample-open" }, "Open it in Chart")));
    } catch (e) {
      rsOut.append(errorBox(e));
    } finally {
      rsBtn.disabled = false;
    }
  });
  typeSel.addEventListener("change", () => { typeSel.dataset.touched = "1"; });
  dsSel.addEventListener("change", load);
  await load();
  if (new URLSearchParams(location.hash.split("?")[1] || "").get("replay") === "1" && chart) replayBtn.click();
}
