// Bar replay + manual paper trading on the chart page. The server reveals bars one cursor step at a time (the client never holds a
// bar beyond the cursor), fills orders at the NEXT bar's open, and scores the session with the 'manual_replay' simulator.
// Everything here is simulated trading on real data - no real orders.
import { getJSON, sendJSON } from "./api.js";
import { el, clear, errorBox, field, uid, fmtNum, provenanceBlock } from "./ui.js";
import { renderStrategy } from "./strategy.js";
import { saveControl } from "./save.js";
import { createPriceChart } from "./pchart.js";
import { attachDrawing } from "./draw.js";

export const SIM_MARK = "SIMULATION - not market data";
export const REAL_MARK = "SIMULATED ON REAL DATA - no real orders";
const SPEEDS = "1 2 5 10 25".split(" ").map(Number); // playback speed choices (UI constants, not data)

function ohlcFrom(cols) {
  const m = {};
  for (const k of Object.keys(cols)) m[k.toLowerCase()] = cols[k];
  if (m.open && m.high && m.low && m.close) return { ohlc: { open: m.open, high: m.high, low: m.low, close: m.close, volume: m.volume || null }, values: null };
  return { ohlc: null, values: m.close || m.value || cols[Object.keys(cols)[0]] || [] };
}

export function startReplayUI(root, { ds, sha256, chartHost, onStatus, chartType, ctx }) {
  const panel = el("section", { class: "card replay", "data-testid": "replay-panel", "aria-label": "Bar replay and paper trading" });
  root.append(panel);
  const banner = el("div", { class: "sim-banner", role: "status", "data-testid": "replay-banner", style: "position:static" }, REAL_MARK,
    el("small", null, "Replay reveals your own bars one at a time. Orders are simulated and fill at the next bar's open. No real orders are ever placed."));
  const body = el("div");
  panel.append(banner, body);

  let sess = null;
  let chart = null;
  let draw = null;
  let bars = null; // revealed bars only: {dates, cols:{open,...}}
  let timer = 0;
  let busy = false;
  let speed = 1;
  let state = null;
  let defaults = {};
  let stopped = false;

  ctx.onLeave(() => stop(true));
  let unsaved = 0; // orders placed since the last save of a score
  ctx.setLeaveGuard(() => (sess && unsaved
    ? "Leave the chart? This replay session, its position and its " + unsaved + " unsaved order(s) will be discarded." : ""));

  async function stop(silent) {
    stopped = true;
    pause();
    const id = sess && sess.replay_id;
    sess = null;
    if (id) { try { await fetch("/api/replay/sessions/" + encodeURIComponent(id), { method: "DELETE" }); } catch (_) {} }
    if (!silent) panel.remove();
  }

  // ------------------------------------------------------------------------------------------------ setup form
  async function setup() {
    clear(body);
    let sims = [];
    try { sims = await getJSON("/api/simlab/simulators"); } catch (e) { body.append(errorBox(e)); return; }
    const sim = sims.find((s) => s.id === "manual_replay");
    if (!sim) { body.append(errorBox({ type: "Unavailable", message: "the server lists no manual_replay simulator" })); return; }
    for (const p of sim.params) defaults[p.name] = p.default;
    const rows = ds.rows || 0;
    const ids = { start: uid("rs"), cash: uid("rc"), fee: uid("rf"), slip: uid("rl") };
    const start = el("input", { id: ids.start, type: "number", min: "1", max: String(Math.max(1, rows - 2)), step: "1", value: String(Math.max(1, Math.min(rows - 2, 30))), required: true, "data-testid": "replay-start" });
    const cash = el("input", { id: ids.cash, type: "number", min: "1", step: "any", value: defaults.initial_cash ?? "", required: true, "data-testid": "replay-cash" });
    const fee = el("input", { id: ids.fee, type: "number", min: "0", step: "any", value: defaults.fee_bps ?? "", required: true, "data-testid": "replay-fee" });
    const slip = el("input", { id: ids.slip, type: "number", min: "0", step: "any", value: defaults.slippage_bps ?? "", required: true, "data-testid": "replay-slip" });
    const short = el("input", { type: "checkbox", id: "rp-short", "data-testid": "replay-short" });
    const go = el("button", { class: "btn primary", type: "submit", "data-testid": "replay-go" }, "Start replay");
    const off = el("button", { class: "btn", type: "button", "data-testid": "replay-close" }, "Cancel");
    const err = el("div", { "aria-live": "polite" });
    off.addEventListener("click", () => { stop(false); onStatus && onStatus("off"); });
    body.append(el("form", { onsubmit: async (e) => {
      e.preventDefault();
      clear(err);
      go.disabled = true;
      try {
        sess = await sendJSON("/api/replay/sessions", "POST", {
          dataset_id: ds.id, start: parseInt(start.value, 10), initial_cash: parseFloat(cash.value), fee_bps: parseFloat(fee.value),
          slippage_bps: parseFloat(slip.value), allow_short: short.checked });
        await begin();
      } catch (er) {
        err.append(errorBox(er));
        go.disabled = false;
      }
    } },
    el("p", { class: "muted" }, "Pick how much history to show: with 100, the replay opens on bar 101. Later bars stay hidden until you step. Costs are typed by you: fee and slippage in basis points of each fill."),
    el("div", { class: "row" }, field("History bars before the first step", start, ids.start), field("Initial cash", cash, ids.cash), field("Fee (bps)", fee, ids.fee), field("Slippage (bps)", slip, ids.slip),
      el("label", { class: "chk", for: "rp-short", style: "align-self:flex-end;padding-bottom:8px" }, short, "Allow short (no margin model)")),
    el("div", { class: "row", style: "margin-top:12px" }, go, off), err));
  }

  // ------------------------------------------------------------------------------------------------ running replay
  const sNode = {};
  const logBody = el("tbody");
  const outHost = el("div", { "data-testid": "replay-score-out", style: "margin-top:16px" });
  const orderErr = el("div", { "aria-live": "polite" });
  const info = el("div", { class: "mono rinfo", "data-testid": "replay-info", "aria-live": "polite" });
  const playBtn = el("button", { class: "btn primary", type: "button", "data-testid": "replay-play", "aria-pressed": "false" }, "Play");
  const stepBtn = el("button", { class: "btn", type: "button", "data-testid": "replay-step", title: "Reveal the next bar ( . )" }, "Step");
  const step10 = el("button", { class: "btn", type: "button", "data-testid": "replay-step10" }, "Step 10");
  const speedSel = el("select", { "data-testid": "replay-speed", "aria-label": "Playback speed" }, SPEEDS.map((v) => el("option", { value: v }, v + "x")));
  const qty = el("input", { type: "number", min: "0", step: "any", value: "1", id: "rp-qty", "data-testid": "replay-qty", "aria-label": "Order quantity in shares" });
  const buyBtn = el("button", { class: "btn buy", type: "button", "data-testid": "replay-buy" }, "Buy");
  const sellBtn = el("button", { class: "btn sell", type: "button", "data-testid": "replay-sell" }, "Sell");
  const closeBtn = el("button", { class: "btn", type: "button", "data-testid": "replay-flat" }, "Close position");
  const scoreBtn = el("button", { class: "btn primary", type: "button", "data-testid": "replay-score" }, "Score this session");
  const exitBtn = el("button", { class: "btn", type: "button", "data-testid": "replay-exit" }, "Exit replay");

  function statNode(key, label) {
    const v = el("div", { class: "mono", "data-stat": key }, "");
    sNode[key] = v;
    return el("div", { class: "stat" }, el("div", { class: "muted stat-l" }, label), v);
  }

  async function begin() {
    stopped = false;
    clear(body);
    bars = { dates: sess.series.dates.slice(), cols: {} };
    for (const [k, v] of Object.entries(sess.series.columns)) bars.cols[k] = v.slice();
    state = sess.state;
    body.append(
      el("div", { class: "row rctl", role: "group", "aria-label": "Replay controls" }, playBtn, stepBtn, step10,
        el("label", { class: "chk", for: "rp-speed" }, "Speed", speedSel), info),
      el("div", { class: "row rtrade", role: "group", "aria-label": "Paper trading" },
        el("label", { class: "chk", for: "rp-qty" }, "Shares", qty), buyBtn, sellBtn, closeBtn, el("div", { class: "spacer" }), scoreBtn, exitBtn),
      orderErr,
      el("div", { class: "stats", "data-testid": "replay-stats" },
        statNode("position", "Position"), statNode("avg", "Avg price"), statNode("cash", "Cash"), statNode("equity", "Equity"),
        statNode("unreal", "Unrealized P&L"), statNode("real", "Realized P&L"), statNode("fees", "Fees paid")),
      el("h3", { class: "grp" }, "Order log"),
      el("div", { class: "tablewrap" }, el("table", { class: "stack-sm", "data-testid": "order-log" },
        el("thead", null, el("tr", null, ["#", "Placed", "Side", "Shares", "Status", "Filled", "Price", "Fee", "Note"].map((h) => el("th", { scope: "col" }, h)))), logBody)),
      outHost);
    speedSel.id = "rp-speed";
    buildChart();
    paint(true);
    renderOrders();
  }

  function buildChart() {
    clear(chartHost);
    const sp = ohlcFrom(bars.cols);
    chart = createPriceChart(chartHost, {
      title: ds.label + " - replay", dates: bars.dates, ohlc: sp.ohlc, values: sp.values, type: sp.ohlc ? (chartType() === "line" || chartType() === "area" ? chartType() : "candles") : "line",
      volume: true, interval: bars.dates.some((d) => String(d).length > 10) ? "intraday" : "daily", watermark: [SIM_MARK, REAL_MARK], markers: [], panes: [],
    });
    chart.dataset.role = "replay-chart";
    draw = attachDrawing(chart, { sha256 });
  }

  function pushBars(nb) {
    for (const d of nb.dates) bars.dates.push(d);
    for (const k of Object.keys(bars.cols)) {
      const add = nb.columns[k] || nb.dates.map(() => null);
      for (const v of add) bars.cols[k].push(v);
    }
  }

  function fmtMoney(v) { return v === null || v === undefined ? "-" : fmtNum(Math.round(v * 100) / 100); }

  function paint(initial) {
    const st = state;
    const sp = ohlcFrom(bars.cols);
    const n = bars.dates.length;
    const eq = new Array(n).fill(null);
    (st.equity_series || []).forEach((v, k) => { const i = st.start + k; if (i < n) eq[i] = v; });
    chart.__chart.update({
      dates: bars.dates, ohlc: sp.ohlc, values: sp.values, markers: st.markers || [],
      panes: [{ title: "Equity (simulated)", lines: [{ name: "equity", values: eq, kind: "line" }] }],
    });
    if (!initial) chart.__chart.follow();
    info.textContent = "Bar " + (st.cursor + 1) + " of " + sess.total_bars + " | " + st.date + (st.finished ? " | end of data" : "");
    onStatus && onStatus({ label: ds.label + " (replay)", last: st.date, bars: bars.dates.length });
    sNode.position.textContent = fmtNum(st.shares) + " sh";
    sNode.avg.textContent = st.avg_price === null ? "-" : fmtNum(st.avg_price);
    sNode.cash.textContent = fmtMoney(st.cash);
    sNode.equity.textContent = fmtMoney(st.equity);
    sNode.unreal.textContent = fmtMoney(st.unrealized_pnl);
    sNode.real.textContent = fmtMoney(st.realized_pnl);
    sNode.fees.textContent = fmtMoney(st.fees_paid);
    panel.dataset.cursor = String(st.cursor);
    panel.dataset.finished = String(!!st.finished);
    for (const b of [stepBtn, step10, buyBtn, sellBtn, closeBtn]) b.disabled = !!st.finished;
    playBtn.disabled = !!st.finished;
    if (st.finished) pause();
  }

  function renderOrders() {
    clear(logBody);
    for (const o of state.orders) {
      logBody.append(el("tr", { "data-status": o.status },
        el("td", { class: "mono", "data-label": "#" }, String(o.id)),
        el("td", { class: "mono", "data-label": "Placed" }, String(o.placed_at)),
        el("td", { "data-label": "Side" }, o.side),
        el("td", { class: "mono", "data-label": "Shares" }, o.qty === null ? "all" : fmtNum(o.qty)),
        el("td", { "data-label": "Status" }, el("span", { class: "badge " + (o.status === "filled" ? "ok" : o.status === "rejected" ? "off" : "") }, o.status)),
        el("td", { class: "mono", "data-label": "Filled" }, o.fill_date ? String(o.fill_date) : ""),
        el("td", { class: "mono", "data-label": "Price" }, o.fill_price === null ? "" : fmtNum(o.fill_price)),
        el("td", { class: "mono", "data-label": "Fee" }, o.fee === null ? "" : fmtNum(Math.round(o.fee * 1e4) / 1e4)),
        el("td", { class: "muted", "data-label": "Note" }, o.reason || "")));
    }
  }

  async function advance(n) {
    if (busy || !sess || state.finished) return;
    busy = true;
    try {
      const r = await sendJSON("/api/replay/sessions/" + encodeURIComponent(sess.replay_id) + "/step", "POST", { n });
      if (stopped) return;
      pushBars(r.new_bars);
      state = r.state;
      sess.cursor = r.cursor;
      paint(false);
      renderOrders();
    } catch (e) {
      pause();
      orderErr.replaceChildren(errorBox(e));
    } finally {
      busy = false;
    }
  }

  function pause() {
    clearInterval(timer);
    timer = 0;
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
  }
  function play() {
    if (timer || !sess) return;
    playBtn.textContent = "Pause";
    playBtn.setAttribute("aria-pressed", "true");
    timer = setInterval(() => advance(1), Math.max(30, 900 / speed));
  }
  playBtn.addEventListener("click", () => (timer ? pause() : play()));
  stepBtn.addEventListener("click", () => advance(1));
  step10.addEventListener("click", () => advance(10));
  speedSel.addEventListener("change", () => { speed = parseInt(speedSel.value, 10); if (timer) { pause(); play(); } });
  exitBtn.addEventListener("click", async () => { await stop(false); onStatus && onStatus("off"); });

  async function order(side) {
    orderErr.replaceChildren();
    if (!sess) return;
    const body = { side };
    if (side !== "close") {
      const q = parseFloat(qty.value);
      if (!(q > 0)) { orderErr.append(errorBox({ type: "ValidationError", message: "enter a positive number of shares" })); return; }
      body.qty = q;
    }
    try {
      const r = await sendJSON("/api/replay/sessions/" + encodeURIComponent(sess.replay_id) + "/orders", "POST", body);
      state = r.state;
      unsaved += 1;
      paint(false);
      renderOrders();
    } catch (e) {
      orderErr.append(errorBox(e));
    }
  }
  buyBtn.addEventListener("click", () => order("buy"));
  sellBtn.addEventListener("click", () => order("sell"));
  closeBtn.addEventListener("click", () => order("close"));

  scoreBtn.addEventListener("click", async () => {
    clear(outHost);
    outHost.append(el("div", { class: "notice" }, "Scoring..."));
    scoreBtn.disabled = true;
    const c = sess.costs;
    const req = {
      simulator: "manual_replay", dataset_id: ds.id, seed: 0,
      params: { orders: state.orders_string, start_bar: sess.start, end_bar: state.cursor, initial_cash: c.initial_cash, fee_bps: c.fee_bps, slippage_bps: c.slippage_bps, allow_short: c.allow_short },
    };
    try {
      const r = await sendJSON("/api/simlab/run", "POST", req);
      clear(outHost);
      outHost.append(el("h3", null, "Session score (replayed on the server with your costs)"),
        el("div", { class: "sim-banner", "data-testid": "result-banner", style: "position:static" }, r.banner || REAL_MARK));
      const anns = draw ? draw.getAnnotations() : [];
      outHost.append(saveControl({ kind: "strategy_test", request: anns.length ? { ...req, annotations: anns } : req, response: r, onSaved: () => { unsaved = 0; } }));
      renderStrategy(outHost, r.result, { watermark: [r.watermark || SIM_MARK, REAL_MARK] });
      outHost.append(provenanceBlock(r.provenance));
      outHost.scrollIntoView({ block: "nearest" });
    } catch (e) {
      clear(outHost);
      outHost.append(errorBox(e));
    } finally {
      scoreBtn.disabled = false;
    }
  });

  // keyboard: space = play/pause, "." = step (when focus is not in a form field)
  const onKey = (e) => {
    if (!sess || e.target.closest("input,textarea,select,button,[contenteditable]")) return;
    if (!panel.isConnected) return;
    if (e.key === " ") { e.preventDefault(); timer ? pause() : play(); }
    else if (e.key === ".") { e.preventDefault(); advance(1); }
  };
  document.addEventListener("keydown", onKey);
  ctx.onLeave(() => document.removeEventListener("keydown", onKey));

  setup();
  return { stop, panel, drawing: () => draw, chart: () => chart };
}
