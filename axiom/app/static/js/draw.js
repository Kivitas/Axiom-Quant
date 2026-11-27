// Drawing tools for the price chart: trendline, horizontal/vertical line, rectangle, Fibonacci retracement, measure, text note.
// Drawings are the user's own marks, anchored by (bar date label, price). They are persisted per dataset sha256 through
// /api/annotations, drawn inside the chart SVG (so SVG/PNG exports include them) and rendered with textContent only.
import { getJSON, sendJSON } from "./api.js";
import { el, errorBox, field, uid } from "./ui.js";
import { s, cssVar } from "./chart.js";
import { openDialog } from "./save.js";

const MONO = "ui-monospace, Menlo, Consolas, monospace";
const FIB = "0 0.236 0.382 0.5 0.618 0.786 1".split(" ").map(Number); // Fibonacci retracement ratios (constants, not data)
const FIB_COLORS = ["--c1", "--c2", "--c3", "--c4", "--c5", "--c6", "--c1"];
const TOOLS = [
  ["select", "Select", "Esc", "S"], ["trend", "Trend", "T", "T"], ["hline", "H-line", "H", "H"], ["vline", "V-line", "V", "V"],
  ["rect", "Rect", "R", "R"], ["fib", "Fib", "F", "F"], ["measure", "Measure", "M", "M"], ["text", "Text", "N", "N"],
];
const TWO = { trend: true, rect: true, fib: true, measure: true };
const DEFAULT_COLOR = { trend: "c1", hline: "c2", vline: "c6", rect: "c4", fib: "c1", measure: "c3", text: "text" };
const SWATCHES = ["c1", "c2", "c3", "c4", "c5", "c6"];
const MAX_UNDO = 100;
let INST = 0;

const clampN = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fp = (v) => String(Number(Number(v).toPrecision(6)));
const cvar = (tok) => cssVar(tok.startsWith("--") ? tok : tok === "text" ? "--text" : tok === "amber" ? "--amber" : "--" + tok);

function distSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - x1) * dx + (py - y1) * dy) / L : 0;
  t = clampN(t, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function wrapText(txt, width) {
  const out = [];
  let line = "";
  for (const w of String(txt).split(" ")) {
    if (w.length > width) {
      if (line) { out.push(line); line = ""; }
      for (let i = 0; i < w.length; i += width) out.push(w.slice(i, i + width));
      continue;
    }
    if ((line + " " + w).trim().length > width) { out.push(line); line = w; } else line = (line + " " + w).trim();
  }
  if (line) out.push(line);
  return out.slice(0, 8);
}

export function attachDrawing(chartBox, { sha256, onHidden } = {}) {
  const chart = chartBox.__chart;
  const inst = ++INST;
  const clipId = "annclip" + inst;
  let anns = [];
  let sel = null;
  let tool = "select";
  let color = null;
  let snapOn = true;
  let draft = null; // {type, points:[a,b], clickMode}
  let drag = null;
  let hits = [];
  let undo = [];
  let redo = [];
  let timer = 0;
  let loaded = !sha256;
  let seq = 0;
  let hidden = 0;
  const canSave = typeof sha256 === "string" && /^[0-9a-f]{64}$/.test(sha256);

  // ---------------------------------------------------------------------------------------------------- toolbar
  const status = el("span", { class: "muted dstatus", role: "status", "data-testid": "draw-status" });
  const errHost = el("div", { "aria-live": "polite" });
  const toolBtns = {};
  const bar = el("div", { class: "dtools", role: "toolbar", "aria-label": "Drawing tools", "data-testid": "draw-toolbar" });
  for (const [id, label, key] of TOOLS) {
    const b = el("button", {
      type: "button", class: "btn small", "aria-pressed": String(id === "select"), "data-testid": "tool-" + id, "data-tool": id,
      title: label + " (" + key + ")", "aria-label": label + " tool, shortcut " + key,
    }, label);
    b.addEventListener("click", () => setTool(id));
    toolBtns[id] = b;
    bar.append(b);
  }
  const snapBtn = el("button", { type: "button", class: "btn small", "aria-pressed": "true", "data-testid": "snap-toggle", title: "Snap to open/high/low/close (G). Hold Shift to place freely." }, "Snap");
  snapBtn.addEventListener("click", () => { snapOn = !snapOn; snapBtn.setAttribute("aria-pressed", String(snapOn)); });
  const sw = el("span", { class: "swatches", role: "group", "aria-label": "Drawing colour" });
  for (const tok of SWATCHES) {
    const b = el("button", { type: "button", class: "swatch", "data-color": tok, "aria-label": "Colour " + tok, "aria-pressed": "false", title: "Colour", style: "background:var(--" + tok + ")" });
    b.addEventListener("click", () => {
      color = tok;
      const a = anns.find((x) => x.id === sel);
      if (a) { const before = JSON.stringify(anns); a.color = tok; commit(before); }
      for (const x of sw.children) x.setAttribute("aria-pressed", String(x.dataset.color === tok));
    });
    sw.append(b);
  }
  const undoBtn = el("button", { type: "button", class: "btn small", "data-testid": "draw-undo", title: "Undo (Ctrl/Cmd+Z)", disabled: true }, "Undo");
  const redoBtn = el("button", { type: "button", class: "btn small", "data-testid": "draw-redo", title: "Redo (Ctrl/Cmd+Shift+Z)", disabled: true }, "Redo");
  const delBtn = el("button", { type: "button", class: "btn small", "data-testid": "draw-delete", title: "Delete selected (Delete)", disabled: true }, "Delete");
  const clearBtn = el("button", { type: "button", class: "btn small danger", "data-testid": "draw-clear", title: "Remove all drawings on this dataset" }, "Clear all");
  undoBtn.addEventListener("click", doUndo);
  redoBtn.addEventListener("click", doRedo);
  delBtn.addEventListener("click", deleteSel);
  clearBtn.addEventListener("click", () => {
    if (!anns.length) return;
    const yes = el("button", { class: "btn danger", type: "button", "data-testid": "clear-confirm" }, "Remove all");
    const no = el("button", { class: "btn", type: "button" }, "Keep");
    const dlg = openDialog({ title: "Remove all drawings?", labelId: "clr-title", body: el("p", null, "All " + anns.length + " drawing(s) on this dataset will be removed (you can undo this)."), actions: el("div", { class: "row end" }, no, yes) });
    no.addEventListener("click", dlg.close);
    yes.addEventListener("click", () => { dlg.close(); const before = JSON.stringify(anns); anns = []; sel = null; commit(before); });
  });
  bar.append(snapBtn, sw, undoBtn, redoBtn, delBtn, clearBtn, status);
  const wrap = el("div", { class: "dwrap" }, bar, errHost);
  chartBox.insertBefore(wrap, chart.holder);

  function syncButtons() {
    undoBtn.disabled = !undo.length;
    redoBtn.disabled = !redo.length;
    delBtn.disabled = !sel;
    clearBtn.disabled = !anns.length;
  }
  function setStatus(t) { status.textContent = t; }
  function setTool(t) {
    tool = t;
    draft = null;
    for (const [id, b] of Object.entries(toolBtns)) b.setAttribute("aria-pressed", String(id === t));
    chartBox.dataset.tool = t;
    paint();
  }

  // ---------------------------------------------------------------------------------------------------- state + persistence
  function pushUndo(before) {
    undo.push(before);
    if (undo.length > MAX_UNDO) undo.shift();
    redo = [];
  }
  function commit(before) {
    if (before === JSON.stringify(anns)) { syncButtons(); paint(); return; }
    pushUndo(before);
    syncButtons();
    paint();
    persist();
  }
  function restore(json) {
    anns = JSON.parse(json);
    if (!anns.some((a) => a.id === sel)) sel = null;
    syncButtons();
    paint();
    persist();
  }
  function doUndo() {
    if (!undo.length) return;
    redo.push(JSON.stringify(anns));
    restore(undo.pop());
  }
  function doRedo() {
    if (!redo.length) return;
    undo.push(JSON.stringify(anns));
    restore(redo.pop());
  }
  function deleteSel() {
    if (!sel) return;
    const before = JSON.stringify(anns);
    anns = anns.filter((a) => a.id !== sel);
    sel = null;
    commit(before);
  }
  function persist() {
    if (!canSave) { setStatus("Not saved: this dataset has no sha256."); return; }
    clearTimeout(timer);
    setStatus("Saving...");
    timer = setTimeout(async () => {
      const snap = anns;
      try {
        errHost.replaceChildren();
        await sendJSON("/api/annotations/" + sha256, "PUT", { annotations: snap });
        setStatus(snap.length ? snap.length + " drawing(s) saved on this computer" : "No drawings");
      } catch (e) {
        setStatus("Not saved");
        errHost.replaceChildren(errorBox(e));
      }
    }, 350);
  }
  async function load() {
    if (!canSave) { loaded = true; setStatus("Drawings are not saved for this dataset (no sha256)."); return; }
    try {
      const r = await getJSON("/api/annotations/" + sha256);
      anns = Array.isArray(r.annotations) ? r.annotations : [];
      setStatus(anns.length ? anns.length + " drawing(s) loaded" : "No drawings");
    } catch (e) {
      errHost.replaceChildren(errorBox(e));
    }
    loaded = true;
    syncButtons();
    paint();
  }

  // ---------------------------------------------------------------------------------------------------- geometry helpers
  const geom = () => chart.geom();
  const nBars = () => chart.state.dates.length;
  function pos(e) {
    const sv = chart.svg();
    const g = geom();
    const r = sv.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * g.W, y: ((e.clientY - r.top) / r.height) * g.H };
  }
  function inPlot(p) {
    const g = geom();
    return g && p.x >= g.plot.x0 && p.x <= g.plot.x1 && p.y >= g.plot.y0 && p.y <= g.plot.y1;
  }
  const idxAtX = (x) => {
    const g = geom();
    return clampN(Math.round(((x - g.plot.x0) / g.pw) * g.w + g.a - 0.5), 0, nBars() - 1);
  };
  function anchorAt(x, y, free) {
    const g = geom();
    const st = chart.state;
    const i = idxAtX(x);
    let p = g.invY(y);
    if (snapOn && !free) {
      const o = st.ohlc;
      const cand = o ? [o.open && o.open[i], o.high && o.high[i], o.low && o.low[i], o.close && o.close[i]] : [(st.values || [])[i]];
      let best = null;
      let bd = 18;
      for (const v of cand) {
        if (typeof v === "number" && Number.isFinite(v)) {
          const d = Math.abs(g.Y(v) - y);
          if (d < bd) { bd = d; best = v; }
        }
      }
      if (best !== null) p = best;
    }
    return { t: String(st.dates[i]), p };
  }
  function xy(pt) {
    const g = geom();
    const i = chart.indexOf(pt.t);
    if (i === undefined) return null;
    const x = g.X(i);
    const y = g.Y(pt.p);
    return Number.isFinite(x) && Number.isFinite(y) ? { x, y, i } : null;
  }
  const newId = () => "a" + Date.now().toString(36) + (++seq).toString(36);

  // ---------------------------------------------------------------------------------------------------- rendering
  function tag(g, x, y, txt, fill, anchor = "start") {
    const w = txt.length * 6.5 + 10;
    const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
    const grp = s("g", { "pointer-events": "none" });
    grp.append(s("rect", { x: x0, y: y - 9, width: w, height: 17, rx: 3, fill, "fill-opacity": 0.95 }));
    grp.append(s("text", { x: x0 + 5, y: y + 3.5, fill: cvar("--panel"), "font-size": 11, "font-family": MONO }, txt));
    g.append(grp);
    return { x: x0, y: y - 9, w, h: 17 };
  }

  function drawOne(a, body, tags, g, preview) {
    const col = cvar(a.color || DEFAULT_COLOR[a.type]);
    const P = a.points.map(xy);
    if (P.some((q) => !q)) return false;
    const isSel = !preview && a.id === sel;
    const sw = isSel ? 2.4 : 1.5;
    const op = preview ? 0.8 : 1;
    const grp = s("g", { "data-ann": a.id, "data-type": a.type, opacity: op });
    const hit = { id: a.id, type: a.type, segs: [], rect: null, handles: P.map((q, k) => ({ x: q.x, y: q.y, k })) };
    const { plot } = g;
    if (a.type === "trend") {
      grp.append(s("line", { x1: P[0].x, y1: P[0].y, x2: P[1].x, y2: P[1].y, stroke: col, "stroke-width": sw, "stroke-linecap": "round" }));
      for (const q of P) grp.append(s("circle", { cx: q.x, cy: q.y, r: 2.6, fill: cvar("--panel"), stroke: col, "stroke-width": 1.4 }));
      hit.segs.push([P[0].x, P[0].y, P[1].x, P[1].y]);
    } else if (a.type === "hline") {
      grp.append(s("line", { x1: plot.x0, x2: plot.x1, y1: P[0].y, y2: P[0].y, stroke: col, "stroke-width": sw, "stroke-dasharray": "6 3" }));
      if (P[0].y >= plot.y0 && P[0].y <= plot.y1) tag(tags, plot.x1 + 1, P[0].y, fp(a.points[0].p), col);
      hit.segs.push([plot.x0, P[0].y, plot.x1, P[0].y]);
      hit.handles = [{ x: plot.x0 + 14, y: P[0].y, k: 0 }];
    } else if (a.type === "vline") {
      grp.append(s("line", { x1: P[0].x, x2: P[0].x, y1: plot.y0, y2: plot.y1, stroke: col, "stroke-width": sw, "stroke-dasharray": "6 3" }));
      const lab = String(a.points[0].t).slice(0, 16);
      tag(tags, clampN(P[0].x, plot.x0 + lab.length * 3.4 + 5, plot.x1 - lab.length * 3.4 - 5), plot.y0 + 10, lab, col, "middle");
      hit.segs.push([P[0].x, plot.y0, P[0].x, plot.y1]);
      hit.handles = [{ x: P[0].x, y: plot.y0 + 30, k: 0 }];
    } else if (a.type === "rect") {
      const x = Math.min(P[0].x, P[1].x);
      const y = Math.min(P[0].y, P[1].y);
      const w = Math.abs(P[0].x - P[1].x);
      const h = Math.abs(P[0].y - P[1].y);
      grp.append(s("rect", { x, y, width: w, height: h, fill: col, "fill-opacity": 0.12, stroke: col, "stroke-width": sw }));
      hit.rect = { x, y, w, h };
    } else if (a.type === "fib") {
      const p1 = a.points[0].p;
      const p2 = a.points[1].p;
      const xl = Math.min(P[0].x, P[1].x);
      const xr = plot.x1;
      const ys = FIB.map((L) => g.Y(p2 - (p2 - p1) * L));
      FIB.forEach((L, k) => {
        const lc = cvar(FIB_COLORS[k]);
        if (k < FIB.length - 1) {
          const ya = Math.min(ys[k], ys[k + 1]);
          grp.append(s("rect", { x: xl, y: ya, width: Math.max(0, xr - xl), height: Math.abs(ys[k + 1] - ys[k]), fill: lc, "fill-opacity": 0.07 }));
        }
        grp.append(s("line", { x1: xl, x2: xr, y1: ys[k], y2: ys[k], stroke: lc, "stroke-width": isSel ? 1.8 : 1.1 }));
        const tx = Math.max(xl, plot.x0) + 4;
        grp.append(s("text", { x: tx, y: ys[k] - 3, fill: lc, "font-size": 10.5, "font-family": MONO, "data-fib-level": L, stroke: cvar("--panel"), "stroke-width": 3, "paint-order": "stroke" }, L + "  " + fp(p2 - (p2 - p1) * L)));
        hit.segs.push([xl, ys[k], xr, ys[k]]);
      });
      grp.append(s("line", { x1: P[0].x, y1: P[0].y, x2: P[1].x, y2: P[1].y, stroke: col, "stroke-width": 1, "stroke-dasharray": "3 3" }));
      const yt = Math.min(...ys);
      hit.rect = { x: xl, y: yt, w: Math.max(0, xr - xl), h: Math.max(...ys) - yt };
    } else if (a.type === "measure") {
      const p1 = a.points[0].p;
      const p2 = a.points[1].p;
      const up = p2 >= p1;
      const mc = cvar(up ? "--c3" : "--c5");
      const x = Math.min(P[0].x, P[1].x);
      const y = Math.min(P[0].y, P[1].y);
      const w = Math.abs(P[0].x - P[1].x);
      const h = Math.abs(P[0].y - P[1].y);
      grp.append(s("rect", { x, y, width: w, height: h, fill: mc, "fill-opacity": 0.12, stroke: mc, "stroke-width": sw, "stroke-dasharray": "4 3" }));
      grp.append(s("line", { x1: P[0].x, y1: P[0].y, x2: P[1].x, y2: P[1].y, stroke: mc, "stroke-width": 1.4 }));
      const dp = p2 - p1;
      const pct = p1 !== 0 ? (dp / Math.abs(p1)) * 100 : null;
      const bars = Math.abs(P[1].i - P[0].i);
      const l1 = (dp >= 0 ? "+" : "") + fp(dp) + (pct === null ? "" : "  (" + (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%)");
      const l2 = bars + " bar" + (bars === 1 ? "" : "s") + "  " + String(a.points[0].t).slice(0, 10) + " > " + String(a.points[1].t).slice(0, 10);
      const bw = Math.max(l1.length, l2.length) * 6.4 + 12;
      const bx = clampN(x + w / 2 - bw / 2, plot.x0 + 2, plot.x1 - bw - 2);
      const by = clampN(up ? y - 38 : y + h + 6, plot.y0 + 2, plot.y1 - 36);
      const lg = s("g", { "pointer-events": "none", "data-measure": "true" });
      lg.append(s("rect", { x: bx, y: by, width: bw, height: 32, rx: 4, fill: mc, "fill-opacity": 0.96 }));
      lg.append(s("text", { x: bx + 6, y: by + 13, fill: cvar("--panel"), "font-size": 11, "font-family": MONO, "font-weight": 700 }, l1));
      lg.append(s("text", { x: bx + 6, y: by + 26, fill: cvar("--panel"), "font-size": 10, "font-family": MONO }, l2));
      grp.append(lg);
      hit.rect = { x, y, w, h };
      hit.segs.push([P[0].x, P[0].y, P[1].x, P[1].y]);
    } else if (a.type === "text") {
      const lines = wrapText(a.text || "", 26);
      const w = Math.max(...lines.map((l) => l.length), 2) * 6.4 + 12;
      const h = lines.length * 14 + 8;
      const bx = clampN(P[0].x + 6, plot.x0 + 1, plot.x1 - w - 1);
      const by = clampN(P[0].y - h - 6, plot.y0 + 1, plot.y1 - h - 1);
      grp.append(s("line", { x1: P[0].x, y1: P[0].y, x2: bx + Math.min(w, 8), y2: by + h, stroke: col, "stroke-width": 1 }));
      grp.append(s("circle", { cx: P[0].x, cy: P[0].y, r: 3.2, fill: col }));
      grp.append(s("rect", { x: bx, y: by, width: w, height: h, rx: 4, fill: cvar("--panel"), stroke: col, "stroke-width": isSel ? 2.2 : 1.2 }));
      lines.forEach((l, k) => grp.append(s("text", { x: bx + 6, y: by + 15 + k * 14, fill: cvar("--text"), "font-size": 11, "font-family": MONO, "data-note-line": "1" }, l)));
      hit.rect = { x: bx, y: by, w, h };
      hit.handles = [{ x: P[0].x, y: P[0].y, k: 0 }];
    }
    body.append(grp);
    if (!preview) hits.push(hit);
    if (isSel) {
      for (const hd of hit.handles) tags.append(s("circle", { cx: hd.x, cy: hd.y, r: 5, fill: cvar("--panel"), stroke: cvar("--accent"), "stroke-width": 2, "data-export-skip": "true", "data-handle": hd.k }));
    }
    return true;
  }

  function render(svg, g) {
    svg.querySelector('[data-role="annotations"]')?.remove();
    hits = [];
    hidden = 0;
    if (!g) return;
    const layer = s("g", { "data-role": "annotations", "pointer-events": "none", "font-family": MONO, "font-size": 11 });
    const defs = s("defs");
    const clip = s("clipPath", { id: clipId });
    clip.append(s("rect", { x: g.plot.x0, y: g.plot.y0, width: g.plot.x1 - g.plot.x0, height: g.plot.y1 - g.plot.y0 }));
    defs.append(clip);
    const body = s("g", { "clip-path": "url(#" + clipId + ")" });
    const tags = s("g");
    layer.append(defs, body, tags);
    for (const a of anns) if (!drawOne(a, body, tags, g, false)) hidden += 1;
    if (draft && draft.points.length === 2) drawOne({ id: "draft", type: draft.type, points: draft.points, color: color || undefined, text: draft.text }, body, tags, g, true);
    layer.dataset.count = String(anns.length - hidden);
    const cur = svg.querySelector('[data-role="cursor"]');
    svg.insertBefore(layer, cur);
    chartBox.dataset.annotations = String(anns.length - hidden);
    chartBox.dataset.annotationsHidden = String(hidden);
    if (onHidden) onHidden(hidden);
  }
  function paint() {
    const sv = chart.svg();
    if (sv && geom()) render(sv, geom());
    syncButtons();
  }
  chart.onAfterDraw((svg, g) => render(svg, g));

  // ---------------------------------------------------------------------------------------------------- hit testing
  function hitAt(x, y, onlySel) {
    for (let k = hits.length - 1; k >= 0; k--) {
      const h = hits[k];
      if (onlySel && h.id !== sel) continue;
      for (const sg of h.segs) if (distSeg(x, y, ...sg) <= 6) return h;
      if (h.rect) {
        const r = h.rect;
        const inside = x >= r.x - 3 && x <= r.x + r.w + 3 && y >= r.y - 3 && y <= r.y + r.h + 3;
        if (inside && (h.type === "text" || h.type === "fib" || h.type === "measure")) return h;
        if (inside && h.type === "rect") {
          const edge = Math.min(Math.abs(x - r.x), Math.abs(x - r.x - r.w), Math.abs(y - r.y), Math.abs(y - r.y - r.h));
          if (edge <= 7 || (x > r.x && x < r.x + r.w && y > r.y && y < r.y + r.h)) return h;
        }
      }
    }
    return null;
  }
  function handleAt(x, y) {
    const h = hits.find((q) => q.id === sel);
    if (!h) return null;
    for (const hd of h.handles) if (Math.hypot(hd.x - x, hd.y - y) <= 9) return { hit: h, k: hd.k };
    return null;
  }

  // ---------------------------------------------------------------------------------------------------- pointer interaction
  function finishDraft(second) {
    const d = draft;
    draft = null;
    d.points[1] = second;
    const before = JSON.stringify(anns);
    const a = { id: newId(), type: d.type, points: d.points };
    if (color) a.color = color;
    anns.push(a);
    sel = a.id;
    setTool("select");
    commit(before);
  }
  function addSingle(type, pt, text) {
    const before = JSON.stringify(anns);
    const a = { id: newId(), type, points: [pt] };
    if (text !== undefined) a.text = text;
    if (color) a.color = color;
    anns.push(a);
    sel = a.id;
    setTool("select");
    commit(before);
  }
  function noteDialog(initial, done) {
    const tId = uid("note");
    const ta = el("textarea", { id: tId, rows: "3", maxlength: "280", "data-testid": "note-text", autocomplete: "off" });
    ta.value = initial || "";
    const ok = el("button", { class: "btn primary", type: "submit", "data-testid": "note-ok" }, "Save note");
    const cancel = el("button", { class: "btn", type: "button" }, "Cancel");
    const err = el("div", { "aria-live": "polite" });
    const form = el("form", { novalidate: true }, field("Note (max 280 characters, shown as plain text)", ta, tId), err, el("div", { class: "row end", style: "margin-top:12px" }, cancel, ok));
    const dlg = openDialog({ title: "Text note", body: form, actions: null, labelId: "note-dlg" });
    ta.focus();
    cancel.addEventListener("click", dlg.close);
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const t = ta.value.replace(/\s+/g, " ").trim();
      if (!t) { err.replaceChildren(errorBox({ type: "ValidationError", message: "the note is empty" })); return; }
      dlg.close();
      done(t);
    });
  }

  chart.holder.addEventListener("pointerdown", (e) => {
    if (!loaded || e.button > 0 || !chart.geom()) return;
    const p = pos(e);
    if (tool === "select") {
      const hd = handleAt(p.x, p.y);
      const h = hd ? hd.hit : hitAt(p.x, p.y, false);
      if (!h) { if (sel) { sel = null; paint(); } return; } // empty space: the chart pans as usual
      e.stopImmediatePropagation();
      e.preventDefault();
      sel = h.id;
      const a = anns.find((x) => x.id === h.id);
      drag = { id: h.id, k: hd ? hd.k : -1, sx: p.x, sy: p.y, before: JSON.stringify(anns), orig: JSON.parse(JSON.stringify(a.points)), moved: false };
      try { chart.holder.setPointerCapture(e.pointerId); } catch (_) {}
      chart.holder.focus({ preventScroll: true });
      paint();
      return;
    }
    if (!inPlot(p)) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    chart.holder.focus({ preventScroll: true });
    const a = anchorAt(p.x, p.y, e.shiftKey);
    if (!TWO[tool]) {
      if (tool === "text") noteDialog("", (t) => addSingle("text", a, t));
      else addSingle(tool, a);
      return;
    }
    if (!draft) {
      draft = { type: tool, points: [a, a], down: { x: e.clientX, y: e.clientY }, clickMode: false };
      try { chart.holder.setPointerCapture(e.pointerId); } catch (_) {}
      paint();
    } else {
      finishDraft(a);
    }
  }, true);

  chart.holder.addEventListener("pointermove", (e) => {
    if (!chart.geom()) return;
    const p = pos(e);
    if (draft) {
      draft.points[1] = anchorAt(p.x, p.y, e.shiftKey);
      paint();
      return;
    }
    if (drag) {
      const g = geom();
      const a = anns.find((x) => x.id === drag.id);
      const dx = p.x - drag.sx;
      const dy = p.y - drag.sy;
      if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
      const mv = (pt0) => {
        const i0 = chart.indexOf(pt0.t);
        const x0 = g.X(i0);
        const i = idxAtX(x0 + dx);
        return { t: String(chart.state.dates[i]), p: g.invY(g.Y(pt0.p) + dy) };
      };
      if (drag.k >= 0) {
        const na = anchorAt(p.x, p.y, e.shiftKey);
        a.points[drag.k] = a.type === "hline" ? { t: a.points[0].t, p: na.p } : a.type === "vline" ? { t: na.t, p: a.points[0].p } : na;
      } else {
        a.points = drag.orig.map((q, k) => {
          const m = mv(q);
          return a.type === "hline" ? { t: q.t, p: m.p } : a.type === "vline" ? { t: m.t, p: q.p } : m;
        });
      }
      paint();
      return;
    }
    if (tool === "select") {
      const h = handleAt(p.x, p.y) || hitAt(p.x, p.y, false);
      chart.holder.style.cursor = h ? "move" : "";
    }
  }, true);

  chart.holder.addEventListener("pointerup", (e) => {
    if (draft && !draft.clickMode) {
      const moved = Math.hypot(e.clientX - draft.down.x, e.clientY - draft.down.y);
      if (moved > 6) {
        const p = pos(e);
        finishDraft(anchorAt(p.x, p.y, e.shiftKey));
        e.stopImmediatePropagation();
      } else draft.clickMode = true; // a click: the second click places the other end
      return;
    }
    if (drag) {
      const d = drag;
      drag = null;
      if (d.moved) { commit(d.before); persist(); } else paint();
      e.stopImmediatePropagation();
    }
  }, true);

  chart.holder.addEventListener("dblclick", (e) => {
    const p = pos(e);
    const h = hitAt(p.x, p.y, false);
    const a = h && anns.find((x) => x.id === h.id);
    if (a && a.type === "text") {
      noteDialog(a.text, (t) => { const before = JSON.stringify(anns); a.text = t; commit(before); });
    }
  });

  // ---------------------------------------------------------------------------------------------------- keyboard (focus inside the chart box)
  chartBox.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input,textarea,select")) return;
    const mod = e.ctrlKey || e.metaKey;
    const k = e.key;
    if (mod && (k === "z" || k === "Z")) { e.preventDefault(); if (e.shiftKey) doRedo(); else doUndo(); return; }
    if (mod && (k === "y" || k === "Y")) { e.preventDefault(); doRedo(); return; }
    if (mod || e.altKey) return;
    const map = { t: "trend", h: "hline", v: "vline", r: "rect", f: "fib", m: "measure", n: "text", s: "select" };
    if (map[k.toLowerCase()] && k.length === 1) { e.preventDefault(); setTool(map[k.toLowerCase()]); return; }
    if (k === "g" || k === "G") { e.preventDefault(); snapBtn.click(); return; }
    if (k === "Delete" || k === "Backspace") { if (sel) { e.preventDefault(); deleteSel(); } return; }
    if (k === "Escape") {
      if (draft) { draft = null; paint(); e.stopPropagation(); } else if (tool !== "select") setTool("select");
      else if (sel) { sel = null; paint(); }
    }
  });

  const ctrl = {
    toolbar: wrap,
    getAnnotations: () => JSON.parse(JSON.stringify(anns)),
    setTool,
    selected: () => sel,
    hiddenCount: () => hidden,
    ready: load(),
    flush: () => { clearTimeout(timer); return sendJSON("/api/annotations/" + sha256, "PUT", { annotations: anns }); },
    undo: doUndo,
    redo: doRedo,
  };
  chartBox.__draw = ctrl;
  chartBox.dataset.tool = tool;
  syncButtons();
  return ctrl;
}
