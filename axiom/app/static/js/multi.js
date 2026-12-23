// Multi-chart layout: 1x1, 2x1 or 2x2 grid of chart panes, each with its own dataset. Optional synchronised crosshair and time axis
// (matched by bar date, so panes of different bar sizes stay aligned in time). Panes draw only what /api/datasets returns.
import { store, setStatus } from "./store.js";
import { el, clear, errorBox, emptyState, field, uid, dsLabel } from "./ui.js";
import { datasetInfo, NO_NUMERIC } from "./columns.js";
import { createPriceChart } from "./pchart.js";
import { loadAll, ohlcFrom } from "./chartpage.js";

const LAYOUTS = { "1x1": 1, "2x1": 2, "2x2": 4 };

function lowerBound(dates, label) {
  let lo = 0;
  let hi = dates.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (String(dates[mid]) < label) lo = mid + 1; else hi = mid;
  }
  return lo;
}

export async function render(root, ctx) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Layout"),
    el("p", null, "Several charts at once. Each pane shows one of your datasets; crosshair and time axis can be synchronised."))));
  if (!store.datasets.length) { root.append(emptyState(() => {})); return; }
  const layId = uid("lay");
  const layout = el("select", { id: layId, "data-testid": "layout-select" }, Object.keys(LAYOUTS).map((k) => el("option", { value: k }, k)));
  const syncCross = el("input", { type: "checkbox", id: "sync-cross", "data-testid": "sync-crosshair", checked: true });
  const syncTime = el("input", { type: "checkbox", id: "sync-time", "data-testid": "sync-time" });
  const grid = el("div", { class: "mgrid", "data-testid": "multi-grid" });
  root.append(el("section", { class: "card", "aria-label": "Layout settings" }, el("div", { class: "row" }, field("Layout", layout, layId),
    el("label", { class: "chk", for: "sync-cross", style: "align-self:flex-end;padding-bottom:8px" }, syncCross, "Sync crosshair"),
    el("label", { class: "chk", for: "sync-time", style: "align-self:flex-end;padding-bottom:8px" }, syncTime, "Sync time axis"))), grid);
  let panes = [];
  let tok = 0;
  const choice = []; // remembered dataset per pane slot

  const infos = await Promise.all(store.datasets.map((d) => datasetInfo(d.id).catch(() => null)));
  const plottable = store.datasets.filter((d, i) => !infos[i] || infos[i].numeric.length);
  const usable = plottable.length ? plottable : store.datasets;

  async function build() {
    const mine = ++tok;
    clear(grid);
    panes = [];
    const n = LAYOUTS[layout.value];
    grid.dataset.cols = n === 1 ? "1" : "2";
    grid.dataset.panes = String(n);
    for (let k = 0; k < n; k++) {
      if (!choice[k]) choice[k] = usable[k % usable.length].id;
      const id = uid("mp");
      const sel = el("select", { id, "data-testid": "pane-dataset", "aria-label": "Dataset for pane " + (k + 1) },
        store.datasets.map((d) => el("option", { value: d.id, selected: d.id === choice[k] }, dsLabel(d))));
      const host = el("div", { class: "mpane-chart" });
      const pane = { sel, host, chart: null, data: null, slot: k };
      sel.addEventListener("change", () => { choice[k] = sel.value; loadPane(pane); });
      grid.append(el("section", { class: "mpane", "data-testid": "pane", "aria-label": "Chart pane " + (k + 1) }, el("div", { class: "row" }, field("Pane " + (k + 1), sel, id)), host));
      panes.push(pane);
    }
    await Promise.all(panes.map((p) => loadPane(p, mine)));
  }

  async function loadPane(pane, mine = tok) {
    clear(pane.host);
    pane.chart = null;
    const ds = store.datasets.find((d) => d.id === pane.sel.value);
    pane.host.append(el("div", { class: "notice" }, "Loading..."));
    let data;
    try {
      data = await loadAll(ds);
    } catch (e) {
      if (mine !== tok) return;
      clear(pane.host);
      pane.host.append(errorBox(e));
      return;
    }
    if (mine !== tok) return;
    clear(pane.host);
    pane.data = data;
    const sp = ohlcFrom(data.columns);
    if (!sp.ohlc && !sp.column) {
      pane.host.append(el("div", { class: "empty", "data-testid": "chart-empty" }, NO_NUMERIC));
      return;
    }
    const intraday = data.dates.some((d) => String(d).length > 10 && !/[T ]00:00(:00)?/.test(String(d).slice(10, 19)));
    const chart = createPriceChart(pane.host, { title: ds ? ds.label : "", dates: data.dates, ohlc: sp.ohlc, values: sp.values, type: sp.ohlc ? "candles" : "line", volume: false, interval: intraday ? "intraday" : "daily" });
    pane.chart = chart;
    const api = chart.__chart;
    api.onCursor((i) => {
      if (!syncCross.checked) return;
      const label = i >= 0 ? String(data.dates[i]) : null;
      for (const o of panes) {
        if (o === pane || !o.chart) continue;
        if (label === null) { o.chart.__chart.setCursorIndex(-1); continue; }
        const j = Math.min(o.data.dates.length - 1, lowerBound(o.data.dates, label));
        o.chart.__chart.setCursorIndex(j);
      }
    });
    api.onView(({ a, b }) => {
      if (!syncTime.checked || !data.dates.length) return;
      const t0 = String(data.dates[Math.max(0, Math.min(data.dates.length - 1, Math.floor(a)))]);
      const t1 = String(data.dates[Math.max(0, Math.min(data.dates.length - 1, Math.ceil(b) - 1))]);
      for (const o of panes) {
        if (o === pane || !o.chart || !o.data || !o.data.dates.length) continue;
        const i0 = lowerBound(o.data.dates, t0);
        const i1 = Math.max(i0 + 2, lowerBound(o.data.dates, t1) + 1);
        o.chart.__chart.setView(i0, i1, true);
      }
    });
    setStatus({ label: panes.length + " pane(s)", last: String(data.dates[data.dates.length - 1] || ""), bars: data.dates.length });
  }
  layout.addEventListener("change", build);
  ctx && ctx.onLeave(() => { tok += 1; });
  await build();
}
