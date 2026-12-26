// Workstation price chart: candlestick / OHLC / line / area with volume, indicator overlays and panes, pan/zoom, crosshair.
// Hand-written SVG. It draws ONLY the arrays it is handed (from API responses). Nothing is drawn when there are no bars.
import { s, cssVar, niceTicks, tickLabels, TICK_PX, watermarkGroup, BRAND } from "./chart.js";

const NS = "http://www.w3.org/2000/svg";
let CID = 0;
const OVERLAY_VARS = ["--c2", "--c4", "--c1", "--c6", "--c5", "--c3"];
const num = (v) => v !== null && v !== undefined && Number.isFinite(v);
const fmtV = (v) => (num(v) ? String(Math.abs(v) >= 1e5 ? Number(v.toFixed(2)) : Number(v.toPrecision(7))) : "NA");

function fmtVol(v) {
  if (!num(v)) return "NA";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(2) + "K";
  return String(v);
}

function mkScale(lo, hi, y0, y1, log) {
  if (log) {
    const a = Math.log(lo);
    const b = Math.log(hi);
    return { f: (v) => y1 - ((Math.log(v) - a) / (b - a || 1)) * (y1 - y0), inv: (y) => Math.exp(a + ((y1 - y) / (y1 - y0 || 1)) * (b - a)) };
  }
  return { f: (v) => y1 - ((v - lo) / (hi - lo || 1)) * (y1 - y0), inv: (y) => lo + ((y1 - y) / (y1 - y0 || 1)) * (hi - lo) };
}

export function createPriceChart(container, spec) {
  const st = {
    title: "", dates: [], ohlc: null, values: null, type: "candles", log: false, volume: true,
    overlays: [], panes: [], markers: [], watermark: [], ...spec,
  };
  const cid = "pcc" + (++CID);
  const n0 = () => st.dates.length;
  const closeArr = () => (st.ohlc && st.ohlc.close) || st.values || [];
  const wm = () => (st.watermark || []).filter(Boolean);

  const box = document.createElement("div");
  box.className = "chartbox pchart";
  box.dataset.chart = "price";
  const head = document.createElement("div");
  head.className = "pc-head";
  const h = document.createElement("h3");
  h.textContent = st.title || "";
  const readout = document.createElement("div");
  readout.className = "pc-readout mono";
  readout.dataset.testid = "readout";
  readout.setAttribute("aria-live", "off");
  head.append(h, readout);
  const tools = document.createElement("div");
  tools.className = "pc-tools";
  const holder = document.createElement("div");
  holder.className = "pc-holder";
  holder.tabIndex = 0;
  holder.setAttribute("role", "group");
  holder.setAttribute("aria-label", "Price chart. Left and right arrows move the crosshair, plus and minus zoom, Page Up and Page Down pan, Home and End jump to the ends, 0 resets.");
  const actions = document.createElement("div");
  actions.className = "chart-actions";
  box.append(head, tools, holder, actions);
  container.append(box);

  let view = { a: 0, b: 1 };
  const afterDraw = [];
  const cursorCbs = [];
  const viewCbs = [];
  let lastView = null;
  let silentView = false;
  let svg = null;
  let geom = null;
  let ci = -1;
  let cy = null;
  let raf = 0;
  let drag = null;

  function minWin() { return Math.min(10, Math.max(2, n0())); }
  function clampView(a, b) {
    const n = n0();
    let w = Math.min(Math.max(b - a, minWin()), Math.max(n, 1));
    if (a < 0) a = 0;
    if (a + w > n) a = n - w;
    if (a < 0) a = 0;
    return { a, b: a + w };
  }
  function resetView() {
    const n = n0();
    // with trade markers the whole tested range is shown so that no trade is hidden
    view = n > 300 && !(st.markers || []).length ? { a: n - 250, b: n } : { a: 0, b: Math.max(n, 1) };
  }
  resetView();

  function positive() {
    const o = st.ohlc;
    const arrs = o ? [o.open, o.high, o.low, o.close] : [st.values];
    for (const a of arrs) for (const v of a || []) if (num(v) && v <= 0) return false;
    return true;
  }
  function logOK() { return st.log && positive(); }

  function colors() {
    return {
      bg: cssVar("--panel"), text: cssVar("--text"), muted: cssVar("--muted"), grid: cssVar("--grid"), amber: cssVar("--amber"),
      up: cssVar("--c3"), down: cssVar("--c5"), line: cssVar("--c1"),
      ov: OVERLAY_VARS.map(cssVar),
    };
  }

  // rightMin: set on the second pass when the price labels need more room than the default margin
  function build(rightMin = 0) {
    const C = colors();
    const n = n0();
    const W = Math.max(holder.clientWidth || 320, 260);
    const compact = W < 520;
    const m = { l: 8, r: Math.max(compact ? 54 : 66, rightMin) };
    let labelChars = 0;
    const topH = 24;
    const priceH = compact ? 250 : 340;
    const paneH = compact ? 90 : 110;
    const gap = 8;
    const panes = st.panes || [];
    const wmRows = wm().length;
    const H = topH + priceH + panes.length * (paneH + gap) + 24 + (wmRows ? 14 * wmRows + 4 : 0);
    const root = s("svg", {
      xmlns: NS, viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": (st.title || "price chart") + (wm().length ? ". " + wm().join(". ") : ""),
    });
    root.append(s("title", null, (st.title || "price chart") + (wm().length ? " - " + wm().join(" / ") : "")));
    root.append(s("rect", { x: 0, y: 0, width: W, height: H, fill: C.bg }));
    root.append(s("text", { x: W - 6, y: 13, "text-anchor": "end", "font-size": 10, "font-family": "system-ui, sans-serif", fill: C.muted, "data-brand": "true" }, BRAND));
    const plot = { x0: m.l, x1: W - m.r, y0: topH, y1: topH + priceH };
    if (!n) {
      root.append(s("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: C.muted }, "no values in response"));
      return { root, geom: null };
    }
    const { a, b } = view;
    const w = b - a;
    const pw = plot.x1 - plot.x0;
    const X = (i) => plot.x0 + ((i + 0.5 - a) / w) * pw;
    const lo = Math.max(0, Math.ceil(a - 0.5));
    const hi = Math.min(n - 1, Math.floor(b - 0.5));
    const o = st.ohlc;
    const cl = closeArr();
    const isCandle = !!o && (st.type === "candles" || st.type === "ohlc");
    const log = logOK();

    // y range of visible bars + visible overlay values
    let vmin = Infinity;
    let vmax = -Infinity;
    const take = (v) => { if (num(v)) { if (v < vmin) vmin = v; if (v > vmax) vmax = v; } };
    for (let i = lo; i <= hi; i++) {
      if (isCandle) { take(o.high && o.high[i]); take(o.low && o.low[i]); } else take(cl[i]);
    }
    // Price sets the scale. An overlay far from the price (e.g. anchored VWAP) is clipped and flagged, never allowed to flatten it.
    const span = vmax - vmin || Math.abs(vmax) * 0.1 || 1;
    const oLo = vmin - span * 0.25;
    const oHi = vmax + span * 0.25;
    for (const ov of st.overlays) {
      ov.offScale = false;
      for (let i = lo; i <= hi; i++) {
        const v = ov.values[i];
        if (!num(v)) continue;
        if (v < oLo || v > oHi) ov.offScale = true;
        else take(v);
      }
    }
    const gfont = { "font-family": "ui-monospace, Menlo, Consolas, monospace", "font-size": 11 };
    const g = s("g", gfont);
    root.append(g);
    let Y = () => plot.y0;
    let invY = () => 0;
    if (Number.isFinite(vmin)) {
      const pad = (vmax - vmin) * 0.06 || Math.abs(vmax) * 0.05 || 1;
      let ylo = vmin - pad;
      const yhi = vmax + pad;
      if (log) ylo = Math.max(vmin * 0.97, 1e-12);
      const sc = mkScale(ylo, yhi, plot.y0 + 4, plot.y1 - 4, log);
      Y = sc.f;
      invY = sc.inv;
      const ticks = niceTicks(ylo, yhi, compact ? 4 : 6).filter((t) => t >= ylo && t <= yhi && (!log || t > 0));
      const tl = tickLabels(ticks);
      labelChars = Math.max(tl.chars, fmtV(yhi).length);
      ticks.forEach((t, i) => {
        g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: Y(t), y2: Y(t), stroke: C.grid }));
        g.append(s("text", { x: plot.x1 + 6, y: Y(t) + 4, fill: C.muted, "data-ytick": "true" }, tl.labels[i]));
      });
      if (tl.base !== null) g.append(s("text", { x: plot.x0 + 6, y: plot.y0 + 13, fill: C.muted, "data-axis": "y-base" }, "axis: offset from " + tl.base));
    }
    g.append(s("rect", { x: plot.x0, y: plot.y0, width: pw, height: priceH, fill: "none", stroke: C.grid }));

    // volume (bottom 18% of price pane)
    if (st.volume && o && o.volume) {
      let vm = 0;
      for (let i = lo; i <= hi; i++) if (num(o.volume[i]) && o.volume[i] > vm) vm = o.volume[i];
      if (vm > 0) {
        const vh = priceH * 0.18;
        const bw = Math.max(1, (pw / w) * 0.7);
        let du = "";
        let dd = "";
        for (let i = lo; i <= hi; i++) {
          const v = o.volume[i];
          if (!num(v)) continue;
          const hh = (v / vm) * vh;
          const up = num(o.close[i]) && num(o.open && o.open[i]) ? o.close[i] >= o.open[i] : true;
          const seg = `M${(X(i) - bw / 2).toFixed(1)} ${plot.y1}v${(-hh).toFixed(1)}h${bw.toFixed(1)}v${hh.toFixed(1)}z`;
          if (up) du += seg; else dd += seg;
        }
        root.append(s("path", { d: du, fill: C.up, "fill-opacity": 0.28, "data-role": "volume-up" }));
        root.append(s("path", { d: dd, fill: C.down, "fill-opacity": 0.28, "data-role": "volume-down" }));
      }
    }

    // price marks
    const clip = s("clipPath", { id: cid });
    clip.append(s("rect", { x: plot.x0, y: plot.y0, width: pw, height: priceH }));
    const defs = s("defs", null);
    defs.append(clip);
    root.append(defs);
    const marks = s("g", { "clip-path": `url(#${cid})` });
    root.append(marks);
    if (isCandle) {
      const bw = Math.max(1, Math.min(18, (pw / w) * 0.7));
      const px = pw / w;
      let wick = "";
      let bu = "";
      let bd = "";
      let tk = "";
      let wu = "";
      let wd = "";
      for (let i = lo; i <= hi; i++) {
        const op = o.open && o.open[i];
        const hg = o.high && o.high[i];
        const lw = o.low && o.low[i];
        const c = o.close[i];
        if (!num(c) || !num(hg) || !num(lw)) continue;
        const x = X(i);
        const up = num(op) ? c >= op : true;
        const yh = Y(hg).toFixed(1);
        const yl = Y(lw).toFixed(1);
        if (st.type === "ohlc") {
          const t = `M${x.toFixed(1)} ${yh}V${yl}`;
          const yo = num(op) ? Y(op).toFixed(1) : null;
          const yc = Y(c).toFixed(1);
          const tw = Math.max(1.5, Math.min(7, px * 0.35));
          const seg = t + (yo ? `M${(x - tw).toFixed(1)} ${yo}H${x.toFixed(1)}` : "") + `M${x.toFixed(1)} ${yc}H${(x + tw).toFixed(1)}`;
          if (up) wu += seg; else wd += seg;
        } else {
          const seg = `M${x.toFixed(1)} ${yh}V${yl}`;
          if (up) wu += seg; else wd += seg;
          const y1 = Y(num(op) ? op : c);
          const y2 = Y(c);
          const top = Math.min(y1, y2);
          const hh = Math.max(1, Math.abs(y1 - y2));
          const box_ = `M${(x - bw / 2).toFixed(1)} ${top.toFixed(1)}h${bw.toFixed(1)}v${hh.toFixed(1)}h${(-bw).toFixed(1)}z`;
          if (up) bu += box_; else bd += box_;
        }
      }
      void wick; void tk;
      marks.append(s("path", { d: wu, fill: "none", stroke: C.up, "stroke-width": 1, "data-series": "wick-up" }));
      marks.append(s("path", { d: wd, fill: "none", stroke: C.down, "stroke-width": 1, "data-series": "wick-down" }));
      // up candles hollow (outline), down candles filled: the direction is not colour-only
      if (bu) marks.append(s("path", { d: bu, fill: C.bg, stroke: C.up, "stroke-width": 1, "data-series": "body-up" }));
      if (bd) marks.append(s("path", { d: bd, fill: C.down, stroke: C.down, "stroke-width": 1, "data-series": "body-down" }));
    } else {
      const maxPts = Math.max(2, pw * 2);
      const stride = Math.max(1, Math.floor((hi - lo + 1) / maxPts));
      let d = "";
      let pen = false;
      let first = null;
      let last = null;
      for (let i = lo; i <= hi; i += stride) {
        const v = cl[i];
        if (!num(v)) { pen = false; continue; }
        const x = X(i);
        const y = Y(v);
        d += (pen ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
        pen = true;
        if (first === null) first = x;
        last = x;
      }
      if (st.type === "area" && d && first !== null) {
        marks.append(s("path", { d: d + `L${last.toFixed(1)} ${plot.y1}L${first.toFixed(1)} ${plot.y1}Z`, fill: C.line, "fill-opacity": 0.14, stroke: "none", "data-role": "area" }));
      }
      marks.append(s("path", { d, fill: "none", stroke: C.line, "stroke-width": 1.6, "stroke-linejoin": "round", "data-series": "price" }));
    }

    // overlays
    st.overlays.forEach((ov, k) => {
      let d = "";
      let pen = false;
      const stride = Math.max(1, Math.floor((hi - lo + 1) / (pw * 2)));
      for (let i = lo; i <= hi; i += stride) {
        const v = ov.values[i];
        if (!num(v)) { pen = false; continue; }
        d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + Y(v).toFixed(1);
        pen = true;
      }
      ov.color = C.ov[k % C.ov.length];
      marks.append(s("path", { d, fill: "none", stroke: ov.color, "stroke-width": 1.3, "stroke-linejoin": "round", "data-series": "overlay:" + ov.name, "stroke-dasharray": k % 3 === 2 ? "5 3" : null }));
    });

    // trade markers (buy: up triangle below price, sell: down triangle above) - only from the response
    const mk = s("g", { "clip-path": `url(#${cid})` });
    const dateIdx = geomIndex();
    for (const t of st.markers || []) {
      const i = dateIdx.get(String(t.x)) ?? dateIdx.get(String(t.x).slice(0, 10));
      if (i === undefined || i < lo || i > hi) continue;
      const price = num(t.price) ? t.price : cl[i];
      if (!num(price)) continue;
      const x = X(i);
      const y = Y(price);
      const buy = t.side === "buy";
      const d = buy ? `M${x} ${y + 4}l-6 10h12z` : `M${x} ${y - 4}l-6 -10h12z`;
      mk.append(s("path", { d, fill: buy ? C.up : C.down, stroke: C.bg, "stroke-width": 1, "data-marker": t.side }));
    }
    root.append(mk);

    // indicator panes
    const paneGeoms = [];
    let py = plot.y1 + gap;
    panes.forEach((pn) => {
      const y0 = py;
      const y1 = py + paneH;
      py = y1 + gap;
      let plo = Infinity;
      let phi = -Infinity;
      for (const ln of pn.lines) for (let i = lo; i <= hi; i++) { const v = ln.values[i]; if (num(v)) { if (v < plo) plo = v; if (v > phi) phi = v; } }
      for (const ln of pn.lines) if (ln.kind === "bars" && Number.isFinite(plo)) { plo = Math.min(plo, 0); phi = Math.max(phi, 0); }
      root.append(s("rect", { x: plot.x0, y: y0, width: pw, height: paneH, fill: "none", stroke: C.grid }));
      root.append(s("text", { x: plot.x0 + 6, y: y0 + 13, "font-size": 11, "font-family": "system-ui, sans-serif", fill: C.text, "font-weight": 600 }, pn.title));
      let PY = () => y0;
      if (Number.isFinite(plo)) {
        const pad = (phi - plo) * 0.08 || 1;
        const sc = mkScale(plo - pad, phi + pad, y0 + 4, y1 - 4, false);
        PY = sc.f;
        const ts = niceTicks(plo, phi, 3).filter((t) => t >= plo - pad && t <= phi + pad);
        const tl = tickLabels(ts);
        labelChars = Math.max(labelChars, tl.chars);
        const pg = s("g", gfont);
        ts.forEach((t, i) => {
          pg.append(s("line", { x1: plot.x0, x2: plot.x1, y1: PY(t), y2: PY(t), stroke: C.grid }));
          pg.append(s("text", { x: plot.x1 + 6, y: PY(t) + 4, fill: C.muted }, tl.labels[i]));
        });
        if (tl.base !== null) pg.append(s("text", { x: plot.x1 - 6, y: y0 + 13, "text-anchor": "end", fill: C.muted }, "axis: offset from " + tl.base));
        root.append(pg);
      }
      const pclip = s("clipPath", { id: cid + "-" + paneGeoms.length });
      pclip.append(s("rect", { x: plot.x0, y: y0, width: pw, height: paneH }));
      root.append(pclip);
      const pgm = s("g", { "clip-path": `url(#${cid}-${paneGeoms.length})` });
      pn.lines.forEach((ln, k) => {
        ln.color = C.ov[(st.overlays.length + paneGeoms.length + k) % C.ov.length];
        if (ln.kind === "bars") {
          let du = "";
          const bw = Math.max(1, (pw / w) * 0.7);
          const zy = PY(0);
          for (let i = lo; i <= hi; i++) {
            const v = ln.values[i];
            if (!num(v)) continue;
            const yy = PY(v);
            du += `M${(X(i) - bw / 2).toFixed(1)} ${zy.toFixed(1)}V${yy.toFixed(1)}h${bw.toFixed(1)}V${zy.toFixed(1)}z`;
          }
          pgm.append(s("path", { d: du, fill: ln.color, "fill-opacity": 0.55, "data-series": "pane:" + ln.name }));
        } else {
          let d = "";
          let pen = false;
          const stride = Math.max(1, Math.floor((hi - lo + 1) / (pw * 2)));
          for (let i = lo; i <= hi; i += stride) {
            const v = ln.values[i];
            if (!num(v)) { pen = false; continue; }
            d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + PY(v).toFixed(1);
            pen = true;
          }
          pgm.append(s("path", { d, fill: "none", stroke: ln.color, "stroke-width": 1.3, "stroke-linejoin": "round", "data-series": "pane:" + ln.name }));
        }
      });
      root.append(pgm);
      paneGeoms.push({ y0, y1, inv: null });
    });

    const need = Math.ceil(labelChars * TICK_PX) + 10;
    if (need > m.r && !rightMin) return build(need);

    // x axis
    const axY = py - gap + 2 + 0;
    const bottom = panes.length ? py - gap : plot.y1;
    g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: bottom, y2: bottom, stroke: C.muted }));
    const want = compact ? 2 : 6;
    let lastLab = -1e9;
    for (let k = 0; k <= want; k++) {
      const i = Math.min(hi, Math.max(lo, Math.round(lo + (k / want) * (hi - lo))));
      const lab = String(st.dates[i]).slice(0, st.interval === "intraday" ? 16 : 10);
      const half = lab.length * 3.4;
      const x = X(i);
      const tx = Math.min(Math.max(x, plot.x0 + half), plot.x1 + m.r - 4 - half);
      if (tx - lastLab < half * 2 + 14) continue;
      lastLab = tx;
      g.append(s("line", { x1: x, x2: x, y1: bottom, y2: bottom + 4, stroke: C.muted }));
      g.append(s("text", { x: tx, y: bottom + 17, "text-anchor": "middle", fill: C.muted }, lab));
    }
    void axY;

    const cur = s("g", { "data-role": "cursor", "pointer-events": "none" });
    root.append(cur);
    if (wm().length) root.append(watermarkGroup(W, H, wm(), C, plot));
    return { root, geom: { X, Y, invY, plot, lo, hi, bottom, W, H, C, paneGeoms, w, pw, a } };
  }

  let idxCache = null;
  let idxFor = null;
  function geomIndex() {
    if (idxFor !== st.dates) {
      idxCache = new Map();
      st.dates.forEach((d, i) => idxCache.set(String(d), i));
      idxFor = st.dates;
    }
    return idxCache;
  }

  function line(txt, cls) {
    const sp = document.createElement("span");
    if (cls) sp.className = cls;
    sp.textContent = txt;
    return sp;
  }

  function updateReadout() {
    readout.replaceChildren();
    const n = n0();
    if (!n) return;
    const i = ci >= 0 ? ci : Math.min(n - 1, Math.max(0, Math.floor(view.b - 0.5)));
    const o = st.ohlc;
    readout.append(line(String(st.dates[i]).slice(0, 19) + (ci >= 0 ? "" : " (last visible)"), "rd-date"));
    if (o) {
      const c = o.close[i];
      const op = o.open && o.open[i];
      readout.append(line("O " + fmtV(op)), line("H " + fmtV(o.high && o.high[i])), line("L " + fmtV(o.low && o.low[i])), line("C " + fmtV(c)));
      if (num(c) && num(op) && op !== 0) {
        const pct = ((c - op) / op) * 100;
        readout.append(line((pct >= 0 ? "+" : "") + pct.toFixed(2) + "%", pct >= 0 ? "rd-up" : "rd-down"));
      }
      if (o.volume) readout.append(line("V " + fmtVol(o.volume[i])));
    } else {
      readout.append(line("value " + fmtV(closeArr()[i])));
    }
    const swatched = (item, txt) => {
      const sp = line(txt, "rd-ind");
      const sw = document.createElement("i");
      sw.className = "rd-sw";
      if (item.color) sw.style.background = item.color;
      sp.prepend(sw);
      return sp;
    };
    for (const ov of st.overlays) readout.append(swatched(ov, ov.name + " " + fmtV(ov.values[i]) + (ov.offScale ? " (off scale)" : "")));
    for (const pn of st.panes) for (const ln of pn.lines) readout.append(swatched(ln, ln.name + " " + fmtV(ln.values[i])));
  }

  function drawCursor() {
    const cur = svg && svg.querySelector('[data-role="cursor"]');
    if (!cur) return;
    cur.replaceChildren();
    updateReadout();
    if (!geom || ci < 0 || ci >= n0()) return;
    const { X, plot, bottom, C, invY } = geom;
    const x = X(ci);
    if (x < plot.x0 || x > plot.x1) return;
    cur.append(s("line", { x1: x, x2: x, y1: plot.y0, y2: bottom, stroke: C.muted, "stroke-dasharray": "3 3" }));
    const ff = { "font-family": "ui-monospace, Menlo, Consolas, monospace", "font-size": 11 };
    if (cy !== null && cy >= plot.y0 && cy <= plot.y1) {
      cur.append(s("line", { x1: plot.x0, x2: plot.x1, y1: cy, y2: cy, stroke: C.muted, "stroke-dasharray": "3 3" }));
      const v = invY(cy);
      cur.append(s("rect", { x: plot.x1 + 1, y: cy - 8, width: geom.W - plot.x1 - 1, height: 16, fill: C.text }));
      cur.append(s("text", { x: plot.x1 + 5, y: cy + 4, fill: C.bg, ...ff }, fmtV(v)));
    }
    const lab = String(st.dates[ci]).slice(0, 16);
    const lw = lab.length * 6.6 + 10;
    const lx = Math.min(Math.max(x - lw / 2, plot.x0), geom.W - lw);
    cur.append(s("rect", { x: lx, y: bottom + 2, width: lw, height: 16, fill: C.text }));
    cur.append(s("text", { x: lx + 5, y: bottom + 14, fill: C.bg, ...ff }, lab));
  }

  function draw() {
    raf = 0;
    const r = build();
    geom = r.geom;
    svg = r.root;
    holder.querySelector("svg")?.remove();
    holder.prepend(svg);
    h.textContent = st.title || "";
    box.dataset.bars = String(n0());
    box.dataset.view = `${Math.round(view.a)}-${Math.round(view.b)}`;
    box.dataset.type = st.type;
    box.dataset.scale = logOK() ? "log" : "linear";
    for (const f of afterDraw) f(svg, geom);
    drawCursor();
    if (!lastView || lastView.a !== view.a || lastView.b !== view.b) {
      lastView = { a: view.a, b: view.b };
      if (!silentView) for (const f of viewCbs) f({ a: view.a, b: view.b });
    }
    silentView = false;
  }
  function schedule() {
    if (!raf) raf = requestAnimationFrame(draw);
  }

  function pxToIndex(clientX) {
    const r = svg.getBoundingClientRect();
    const px = ((clientX - r.left) / r.width) * geom.W;
    return Math.floor(view.a + ((px - geom.plot.x0) / geom.pw) * geom.w);
  }
  function setView(a, b) {
    view = clampView(a, b);
    schedule();
  }
  function zoom(f, frac = 0.5) {
    const w = view.b - view.a;
    const nw = Math.min(Math.max(w * f, minWin()), n0());
    const anchor = view.a + frac * w;
    setView(anchor - frac * nw, anchor - frac * nw + nw);
  }

  holder.addEventListener("wheel", (e) => {
    if (!geom) return;
    e.preventDefault();
    const r = svg.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (((e.clientX - r.left) / r.width) * geom.W - geom.plot.x0) / geom.pw));
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      const w = view.b - view.a;
      setView(view.a + (e.deltaX / geom.pw) * w, view.b + (e.deltaX / geom.pw) * w);
    } else zoom(Math.exp(e.deltaY * 0.0015), frac);
  }, { passive: false });
  holder.addEventListener("pointerdown", (e) => {
    if (!geom || e.button > 0) return;
    drag = { x: e.clientX, a: view.a, b: view.b, moved: false, id: e.pointerId };
    try { holder.setPointerCapture(e.pointerId); } catch (_) {}
  });
  holder.addEventListener("pointermove", (e) => {
    if (!geom) return;
    const r = svg.getBoundingClientRect();
    if (drag && e.buttons) {
      const dxBars = ((e.clientX - drag.x) / r.width) * geom.W / geom.pw * (drag.b - drag.a);
      if (Math.abs(e.clientX - drag.x) > 3) drag.moved = true;
      view = clampView(drag.a - dxBars, drag.b - dxBars);
      holder.classList.add("dragging");
      schedule();
      return;
    }
    ci = Math.min(n0() - 1, Math.max(0, pxToIndex(e.clientX)));
    cy = ((e.clientY - r.top) / r.height) * geom.H;
    drawCursor();
    emitCursor();
  });
  function emitCursor() { for (const f of cursorCbs) f(ci); }
  const endDrag = () => { drag = null; holder.classList.remove("dragging"); };
  holder.addEventListener("pointerup", endDrag);
  holder.addEventListener("pointercancel", endDrag);
  holder.addEventListener("pointerleave", () => { if (!drag) { ci = -1; cy = null; drawCursor(); emitCursor(); } });
  holder.addEventListener("keydown", (e) => {
    const n = n0();
    if (!n) return;
    const w = view.b - view.a;
    const move = (d) => {
      const base = ci < 0 ? Math.min(n - 1, Math.max(0, Math.floor(view.b - 0.5))) : ci;
      ci = Math.min(n - 1, Math.max(0, base + d));
      cy = null;
      const c = closeArr()[ci];
      if (geom && num(c)) cy = geom.Y(c);
      if (ci < view.a) setView(ci, ci + w);
      else if (ci + 1 > view.b) setView(ci + 1 - w, ci + 1);
      else drawCursor();
      emitCursor();
    };
    if (e.key === "ArrowRight") move(e.shiftKey ? 10 : 1);
    else if (e.key === "ArrowLeft") move(e.shiftKey ? -10 : -1);
    else if (e.key === "+" || e.key === "=") zoom(0.7);
    else if (e.key === "-" || e.key === "_") zoom(1 / 0.7);
    else if (e.key === "PageUp") setView(view.a - w / 2, view.b - w / 2);
    else if (e.key === "PageDown") setView(view.a + w / 2, view.b + w / 2);
    else if (e.key === "Home") setView(0, w);
    else if (e.key === "End") setView(n - w, n);
    else if (e.key === "0") { resetView(); schedule(); }
    else if (e.key === "Escape") { ci = -1; cy = null; drawCursor(); }
    else return;
    e.preventDefault();
  });
  holder.addEventListener("blur", () => { ci = -1; cy = null; if (svg) drawCursor(); emitCursor(); });

  // toolbar: pan/zoom buttons (also the touch route)
  function tbtn(label, text, fn, testid) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn small";
    b.textContent = text;
    b.setAttribute("aria-label", label);
    if (testid) b.dataset.testid = testid;
    b.addEventListener("click", fn);
    tools.append(b);
    return b;
  }
  tbtn("Zoom in", "+", () => zoom(0.7), "zoom-in");
  tbtn("Zoom out", "-", () => zoom(1 / 0.7), "zoom-out");
  tbtn("Pan left", "<", () => { const w = view.b - view.a; setView(view.a - w / 4, view.b - w / 4); });
  tbtn("Pan right", ">", () => { const w = view.b - view.a; setView(view.a + w / 4, view.b + w / 4); });
  tbtn("Show all bars", "All", () => setView(0, n0()), "zoom-all");
  tbtn("Reset view", "Reset", () => { resetView(); schedule(); }, "zoom-reset");

  function serialize() {
    const c = svg.cloneNode(true);
    c.querySelector('[data-role="cursor"]')?.replaceChildren();
    c.querySelectorAll("[data-export-skip]").forEach((n) => n.remove());
    c.setAttribute("xmlns", NS);
    return new XMLSerializer().serializeToString(c);
  }
  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  function toPng(scale = 2) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(new Blob([serialize()], { type: "image/svg+xml;charset=utf-8" }));
      const img = new Image();
      img.onload = () => {
        const cv = document.createElement("canvas");
        cv.width = svg.viewBox.baseVal.width * scale;
        cv.height = svg.viewBox.baseVal.height * scale;
        cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
        URL.revokeObjectURL(url);
        cv.toBlob((bl) => (bl ? resolve(bl) : reject(new Error("PNG export failed"))), "image/png");
      };
      img.onerror = () => reject(new Error("PNG export failed"));
      img.src = url;
    });
  }
  const prefix = wm().length ? "SIMULATION_" : "";
  const base = (st.title || "chart").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "chart";
  for (const [label, fn] of [
    ["Export SVG", () => download(new Blob([serialize()], { type: "image/svg+xml" }), prefix + base + ".svg")],
    ["Export PNG", async () => download(await toPng(), prefix + base + ".png")],
  ]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn small";
    b.textContent = label;
    b.addEventListener("click", fn);
    actions.append(b);
  }
  if (wm().length) box.dataset.watermarked = "true";

  draw();
  let lastW = holder.clientWidth;
  const ro = new ResizeObserver(() => {
    if (!box.isConnected) return ro.disconnect();
    if (Math.abs(holder.clientWidth - lastW) > 1) { lastW = holder.clientWidth; schedule(); }
  });
  ro.observe(holder);
  const mo = new MutationObserver(() => schedule());
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener && mq.addEventListener("change", () => schedule());

  box.__chart = {
    state: st,
    update(patch) {
      Object.assign(st, patch);
      if (patch.dates || patch.ohlc || patch.values) { ci = -1; setView(view.a, view.b); }
      schedule();
    },
    resetView() { resetView(); schedule(); },
    zoom, serialize, toPng, draw, logOK, positive,
    getView: () => ({ ...view }),
    holder, tools, actions,
    geom: () => geom,
    svg: () => svg,
    indexOf: (label) => geomIndex().get(String(label)),
    onAfterDraw(fn) { afterDraw.push(fn); if (svg && geom) fn(svg, geom); },
    onCursor(fn) { cursorCbs.push(fn); },
    onView(fn) { viewCbs.push(fn); },
    setCursorIndex(i) { ci = i; cy = null; if (svg) drawCursor(); },
    setView(a, b, silent = false) { silentView = silent; view = clampView(a, b); schedule(); },
    follow() { const w = view.b - view.a; view = clampView(n0() - w, n0()); schedule(); },
    refresh: schedule,
  };
  return box;
}
