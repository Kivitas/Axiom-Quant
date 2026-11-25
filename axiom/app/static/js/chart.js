// Minimal hand-written SVG line chart. It draws ONLY the series it is handed (from an API response) and nothing else.
// Colours are read from CSS custom properties and written as SVG attributes so exported SVG/PNG are self-contained.
// An optional watermark (array of lines) is drawn diagonally and in the corners, and is part of every export.
const NS = "http://www.w3.org/2000/svg";
export const BRAND = "AXIOM by kivitas";
const DATE_RE = /^\d{4}-\d{2}/;

export function s(tag, attrs, text) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = text;
  return n;
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function niceTicks(lo, hi, want) {
  if (!(hi > lo)) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad;
    hi += pad;
  }
  const raw = (hi - lo) / want;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const r = raw / mag;
  const step = (r >= 5 ? 5 : r >= 2 ? 2 : 1) * mag;
  const t0 = Math.floor(lo / step) * step;
  const t1 = Math.ceil(hi / step) * step;
  const out = [];
  const k0 = Math.round(t0 / step);
  const k1 = Math.round(t1 / step);
  for (let k = k0; k <= k1; k++) out.push(Number((k * step).toPrecision(12)) + 0);
  return out;
}

export function fmtTick(v, step) {
  const d = step >= 1 ? 0 : Math.min(8, Math.ceil(-Math.log10(step)));
  const a = Math.abs(v);
  if (a >= 1e6 || (a > 0 && a < 1e-4)) return v.toExponential(1);
  return v.toFixed(d);
}

function xmlSafe(str) {
  return String(str);
}

export function drawLineChart(container, spec) {
  const { title, dates, columns, watermark } = spec;
  const names = Object.keys(columns || {});
  const n = (dates || []).length;
  const isTime = n > 0 && dates.every((d) => typeof d === "string" && DATE_RE.test(d));
  const xs = isTime ? dates.map((d) => Date.parse(d)) : dates.map((_, i) => i);
  const wm = (watermark || []).filter(Boolean);

  const box = document.createElement("div");
  box.className = "chartbox";
  box.dataset.chart = "line";
  if (wm.length) box.dataset.watermarked = "true";
  const h = document.createElement("h3");
  h.textContent = title || "";
  const holder = document.createElement("div");
  holder.style.position = "relative";
  const tip = document.createElement("div");
  tip.className = "chart-tip";
  tip.hidden = true;
  const actions = document.createElement("div");
  actions.className = "chart-actions";
  box.append(h, holder, actions);
  holder.append(tip);
  container.append(box);

  let svg = null;
  let cursor = -1;

  function build() {
    const colors = {
      bg: cssVar("--panel"),
      text: cssVar("--text"),
      muted: cssVar("--muted"),
      grid: cssVar("--grid"),
      amber: cssVar("--amber"),
      series: ["--c1", "--c2", "--c3", "--c4", "--c5", "--c6"].map(cssVar),
    };
    const W = Math.max(holder.clientWidth || box.clientWidth - 16 || 320, 240);
    const compact = W < 520;
    const H = compact ? 280 : 360;
    const m = { l: compact ? 44 : 58, r: 14, t: 22, b: 34 + 14 * wm.length };
    // legend rows (inside the SVG so they export)
    const legendY0 = m.t;
    let lx = m.l;
    let ly = legendY0;
    const legend = [];
    names.forEach((nm, i) => {
      const w = nm.length * 7 + 28;
      if (lx + w > W - m.r && lx > m.l) {
        lx = m.l;
        ly += 18;
      }
      legend.push({ nm, x: lx, y: ly, c: colors.series[i % colors.series.length] });
      lx += w;
    });
    const top = legend.length ? ly + 14 + 10 : m.t;
    const plot = { x0: m.l, x1: W - m.r, y0: top, y1: H - m.b };

    let lo = Infinity;
    let hi = -Infinity;
    for (const nm of names)
      for (const v of columns[nm]) if (v !== null && Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    const hasData = n > 0 && Number.isFinite(lo);
    const root = s("svg", {
      xmlns: NS,
      viewBox: `0 0 ${W} ${H}`,
      width: W,
      height: H,
      role: "img",
      "aria-label": (title || "chart") + (wm.length ? ". " + wm.join(". ") : ""),
      tabindex: 0,
    });
    root.append(s("title", null, (title || "chart") + (wm.length ? " - " + wm.join(" / ") : "")));
    root.append(s("rect", { x: 0, y: 0, width: W, height: H, fill: colors.bg }));
    root.append(s("text", { x: W - 6, y: 10, "text-anchor": "end", "font-size": 10, "font-family": "system-ui, sans-serif", fill: colors.muted, "data-brand": "true" }, BRAND));
    if (!hasData) {
      root.append(s("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: colors.muted }, "no values in response"));
      return root;
    }
    const yt = niceTicks(lo, hi, compact ? 4 : 6);
    const y0v = yt[0];
    const y1v = yt[yt.length - 1];
    const ystep = yt.length > 1 ? yt[1] - yt[0] : 1;
    let xmin = Infinity;
    let xmax = -Infinity;
    for (const v of xs) {
      if (v < xmin) xmin = v;
      if (v > xmax) xmax = v;
    }
    const X = (v) => plot.x0 + (xmax > xmin ? ((v - xmin) / (xmax - xmin)) * (plot.x1 - plot.x0) : (plot.x1 - plot.x0) / 2);
    const Y = (v) => plot.y1 - ((v - y0v) / (y1v - y0v || 1)) * (plot.y1 - plot.y0);

    const g = s("g", { "font-family": "ui-monospace, Menlo, Consolas, monospace", "font-size": 11 });
    for (const t of yt) {
      g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: Y(t), y2: Y(t), stroke: colors.grid, "stroke-width": 1 }));
      g.append(s("text", { x: plot.x0 - 6, y: Y(t) + 4, "text-anchor": "end", fill: colors.muted }, fmtTick(t, ystep)));
    }
    // x ticks
    const xcount = compact ? 2 : 6;
    const used = new Set();
    for (let k = 0; k <= xcount; k++) {
      const idx = Math.round((k / xcount) * (n - 1));
      if (used.has(idx)) continue;
      used.add(idx);
      const label = isTime ? String(dates[idx]).slice(0, 10) : String(dates[idx]);
      const anchor = k === 0 ? "start" : k === xcount ? "end" : "middle";
      g.append(s("line", { x1: X(xs[idx]), x2: X(xs[idx]), y1: plot.y1, y2: plot.y1 + 4, stroke: colors.muted }));
      g.append(s("text", { x: X(xs[idx]), y: plot.y1 + 18, "text-anchor": anchor, fill: colors.muted }, label));
    }
    g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: plot.y1, y2: plot.y1, stroke: colors.muted }));
    root.append(g);

    // series paths; null breaks the line (missing values are never filled or interpolated)
    const maxPts = Math.max(2, (plot.x1 - plot.x0) * 2);
    names.forEach((nm, ci) => {
      const col = columns[nm];
      let d = "";
      let pen = false;
      const stride = Math.max(1, Math.floor(n / maxPts));
      for (let i = 0; i < n; i += stride) {
        const v = col[i];
        if (v === null || v === undefined || !Number.isFinite(v)) {
          pen = false;
          continue;
        }
        d += (pen ? "L" : "M") + X(xs[i]).toFixed(1) + " " + Y(v).toFixed(1);
        pen = true;
      }
      root.append(
        s("path", { d, fill: "none", stroke: colors.series[ci % colors.series.length], "stroke-width": 1.6, "stroke-linejoin": "round", "data-series": nm }),
      );
    });

    const lg = s("g", { "font-family": "system-ui, sans-serif", "font-size": 12 });
    for (const it of legend) {
      lg.append(s("rect", { x: it.x, y: it.y - 9, width: 12, height: 3, fill: it.c }));
      lg.append(s("text", { x: it.x + 18, y: it.y - 3, fill: colors.text }, it.nm));
    }
    root.append(lg);

    // cursor layer (kept last before watermark)
    const cur = s("g", { "data-role": "cursor" });
    root.append(cur);
    root.__geom = { X, Y, xs, plot, colors };

    if (wm.length) root.append(watermarkGroup(W, H, wm, colors, plot));
    return root;
  }

  function drawCursor(i) {
    cursor = i;
    const cur = svg.querySelector('[data-role="cursor"]');
    if (!cur || !svg.__geom) return;
    cur.replaceChildren();
    if (i < 0) {
      tip.hidden = true;
      return;
    }
    const { X, Y, xs: gx, plot, colors } = svg.__geom;
    const x = X(gx[i]);
    cur.append(s("line", { x1: x, x2: x, y1: plot.y0, y2: plot.y1, stroke: colors.muted, "stroke-dasharray": "3 3" }));
    tip.replaceChildren();
    const head = document.createElement("div");
    head.textContent = String(dates[i]);
    tip.append(head);
    names.forEach((nm, ci) => {
      const v = columns[nm][i];
      const row = document.createElement("div");
      const dot = document.createElement("i");
      dot.style.background = colors.series[ci % colors.series.length];
      row.append(dot, nm + ": " + (v === null || v === undefined ? "missing" : String(Number(Number(v).toPrecision(7)))));
      tip.append(row);
      if (v !== null && v !== undefined && Number.isFinite(v))
        cur.append(s("circle", { cx: x, cy: Y(v), r: 3.5, fill: colors.series[ci % colors.series.length], stroke: colors.bg }));
    });
    tip.hidden = false;
    const scale = svg.getBoundingClientRect().width / (svg.viewBox.baseVal.width || 1);
    const left = x * scale;
    tip.style.left = Math.min(Math.max(left + 12, 0), holder.clientWidth - tip.offsetWidth) + "px";
    tip.style.top = plot.y0 * scale + "px";
  }

  function nearest(clientX) {
    const r = svg.getBoundingClientRect();
    const px = ((clientX - r.left) / r.width) * svg.viewBox.baseVal.width;
    const gx = svg.__geom.xs;
    let best = 0;
    let bd = Infinity;
    for (let i = 0; i < gx.length; i++) {
      const d = Math.abs(svg.__geom.X(gx[i]) - px);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  }

  function render() {
    const keep = cursor;
    svg = build();
    holder.querySelector("svg")?.remove();
    holder.prepend(svg);
    if (svg.__geom) {
      svg.addEventListener("pointermove", (e) => drawCursor(nearest(e.clientX)));
      svg.addEventListener("pointerleave", () => drawCursor(-1));
      svg.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") drawCursor(Math.min(n - 1, cursor < 0 ? 0 : cursor + 1));
        else if (e.key === "ArrowLeft") drawCursor(Math.max(0, cursor < 0 ? 0 : cursor - 1));
        else if (e.key === "Escape") drawCursor(-1);
        else return;
        e.preventDefault();
      });
      if (keep >= 0) drawCursor(keep);
    }
  }

  function serialize() {
    const clone = svg.cloneNode(true);
    clone.querySelector('[data-role="cursor"]')?.replaceChildren();
    clone.removeAttribute("tabindex");
    clone.setAttribute("xmlns", NS);
    return new XMLSerializer().serializeToString(clone);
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

  const base = (title || "chart").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "chart";
  const prefix = wm.length ? "SIMULATION_" : "";
  const btnSvg = document.createElement("button");
  btnSvg.type = "button";
  btnSvg.className = "btn small";
  btnSvg.textContent = "Export SVG";
  btnSvg.addEventListener("click", () => download(new Blob([serialize()], { type: "image/svg+xml" }), prefix + base + ".svg"));
  const btnPng = document.createElement("button");
  btnPng.type = "button";
  btnPng.className = "btn small";
  btnPng.textContent = "Export PNG";
  btnPng.addEventListener("click", async () => {
    const png = await toPng();
    download(png, prefix + base + ".png");
  });
  actions.append(btnSvg, btnPng);

  function toPng(scale = 2) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(new Blob([serialize()], { type: "image/svg+xml;charset=utf-8" }));
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = svg.viewBox.baseVal.width * scale;
        c.height = svg.viewBox.baseVal.height * scale;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(url);
        c.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG export failed"))), "image/png");
      };
      img.onerror = () => reject(new Error("PNG export failed"));
      img.src = url;
    });
  }

  render();
  let last = holder.clientWidth;
  const ro = new ResizeObserver(() => {
    if (!box.isConnected) return ro.disconnect();
    if (Math.abs(holder.clientWidth - last) > 1) {
      last = holder.clientWidth;
      render();
    }
  });
  ro.observe(holder);
  const mo = new MutationObserver(() => render());
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  box.__api = { serialize, toPng, xmlSafe };
  return box;
}

export function watermarkGroup(W, H, lines, colors, plot) {
  const g = s("g", { "data-watermark": "true", "pointer-events": "none", "font-family": "system-ui, sans-serif", "font-weight": 700 });
  const longest = Math.max(...lines.map((l) => l.length));
  const size = Math.max(12, Math.min(44, (W * 0.78) / (longest * 0.6)));
  const cx = (plot.x0 + plot.x1) / 2;
  const cy = (plot.y0 + plot.y1) / 2;
  lines.forEach((ln, i) => {
    const dy = (i - (lines.length - 1) / 2) * size * 1.3;
    g.append(
      s(
        "text",
        {
          x: cx,
          y: cy + dy,
          "text-anchor": "middle",
          "font-size": size,
          fill: colors.amber,
          "fill-opacity": 0.26,
          transform: `rotate(-22 ${cx} ${cy})`,
          "data-watermark-line": ln,
        },
        ln,
      ),
    );
  });
  // corner stamps, higher opacity, survive any cropping of the centre
  const cs = 11;
  lines.forEach((ln, i) => {
    g.append(s("text", { x: W - 8, y: H - 6 - i * (cs + 3), "text-anchor": "end", "font-size": cs, fill: colors.amber, "fill-opacity": 0.95 }, ln));
  });
  if (W >= 560) g.append(s("text", { x: 8, y: H - 6, "text-anchor": "start", "font-size": cs, fill: colors.amber, "fill-opacity": 0.95 }, lines[0]));
  return g;
}
