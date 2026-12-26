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
  for (let k = k0; k <= k1; k++) out.push(Number((k * step).toPrecision(15)) + 0);
  return out;
}

// Labels for one axis. Neighbouring ticks always read differently: on a narrow range far from zero the labels get more digits, and
// beyond MAX_CHARS they become offsets from `base` (which the caller must print). -> { labels, base: number | null, chars }
const MAX_CHARS = 12;
export function tickLabels(ticks) {
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1;
  const max = Math.max(...ticks.map(Math.abs));
  const sig = max > 0 ? Math.max(1, Math.ceil(Math.log10(max / step) - 1e-9)) : 1;
  const fixed = (v) => v.toFixed(step >= 1 ? 0 : Math.min(20, Math.ceil(-Math.log10(step) - 1e-9)));
  const width = (ls) => Math.max(0, ...ls.map((l) => l.length));
  let base = null;
  let labels = null;
  if (max > 0 && (max >= 1e6 || max < 1e-4) && sig <= 3) labels = ticks.map((v) => (v === 0 ? "0" : v.toExponential(sig)));
  else labels = ticks.map(fixed);
  if (width(labels) > MAX_CHARS) {
    base = ticks[0];
    labels = tickLabels(ticks.map((v) => v - base)).labels.map((l) => "+" + l);
  }
  return { labels, base, chars: width(labels) };
}
export const TICK_PX = 6.7; // width of one 11px monospace character

function xmlSafe(str) {
  return String(str);
}

export function drawLineChart(container, spec) {
  const { title, dates, columns, watermark } = spec;
  const names = Object.keys(columns || {});
  const n = (dates || []).length;
  const isTime = n > 0 && dates.every((d) => typeof d === "string" && DATE_RE.test(d));
  // numeric x values are placed at their true position (strikes, quantiles, horizons); names are categories.
  const isNum = !isTime && n > 1 && dates.every((d) => typeof d === "number" && Number.isFinite(d));
  // unordered numeric x (e.g. assets placed by volatility) is a scatter: joining the points would suggest an order that is not there
  const scatter = isNum && dates.some((d, i) => i > 0 && d < dates[i - 1]);
  const isCat = !isTime && !isNum && n > 0 && dates.every((d) => typeof d === "string");
  const bars = /histogram/i.test(title || "") || (isCat && n <= 60);
  const xs = isTime ? dates.map((d) => Date.parse(d)) : isNum ? dates.slice() : dates.map((_, i) => i);
  const xTitle = spec.xLabel || (isTime ? "date" : "");
  const yTitle = spec.yLabel || (/drawdown|underwater/i.test(title || "") ? "drawdown (fraction)" : /histogram/i.test(title || "") ? "count"
    : /^equity/i.test(title || "") ? "equity" : names.length === 1 ? names[0] : "value");
  const many = names.length > 10; // e.g. simulated paths: a legend of dozens of entries is unreadable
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
  let digits = 7;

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
    const m = { l: compact ? 44 : 58, r: 14, t: 24, b: 46 + 14 * wm.length };
    let lo = Infinity;
    let hi = -Infinity;
    for (const nm of names)
      for (const v of columns[nm]) if (v !== null && Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    const hasData = n > 0 && Number.isFinite(lo);
    if (bars && hasData) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const yt = hasData ? niceTicks(lo, hi, compact ? 4 : 6) : [0];
    const yl = tickLabels(yt);
    m.l = Math.max(m.l, Math.ceil(yl.chars * TICK_PX) + 12);
    // legend rows (inside the SVG so they export)
    const legendY0 = m.t;
    let lx = m.l;
    let ly = legendY0;
    const legend = [];
    (many ? [] : names).forEach((nm, i) => {
      const w = nm.length * 8 + 32;
      if (lx + w > W - m.r && lx > m.l) {
        lx = m.l;
        ly += 18;
      }
      legend.push({ nm, x: lx, y: ly, c: colors.series[i % colors.series.length] });
      lx += w;
    });
    const top = legend.length ? ly + 14 + 10 : m.t + 12;
    const plot = { x0: m.l, x1: W - m.r, y0: top, y1: H - m.b };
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
    const y0v = yt[0];
    const y1v = yt[yt.length - 1];
    // tooltip digits: enough to tell apart values that the axis tells apart
    const span = Math.max(Math.abs(y0v), Math.abs(y1v)) / (y1v - y0v || 1);
    digits = Math.min(15, Math.max(7, Math.ceil(Math.log10(span)) + 4));
    let xmin = Infinity;
    let xmax = -Infinity;
    for (const v of xs) {
      if (v < xmin) xmin = v;
      if (v > xmax) xmax = v;
    }
    const barPad = bars ? (plot.x1 - plot.x0) / (2 * n) : 0;
    const X = (v) => plot.x0 + barPad + (xmax > xmin ? ((v - xmin) / (xmax - xmin)) * (plot.x1 - plot.x0 - 2 * barPad) : (plot.x1 - plot.x0) / 2 - barPad);
    const Y = (v) => plot.y1 - ((v - y0v) / (y1v - y0v || 1)) * (plot.y1 - plot.y0);

    const g = s("g", { "font-family": "ui-monospace, Menlo, Consolas, monospace", "font-size": 11 });
    yt.forEach((t, i) => {
      g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: Y(t), y2: Y(t), stroke: colors.grid, "stroke-width": 1 }));
      g.append(s("text", { x: plot.x0 - 6, y: Y(t) + 4, "text-anchor": "end", fill: colors.muted, "data-ytick": "true" }, yl.labels[i]));
    });
    // x ticks
    let xBase = "";
    const xcount = compact ? 2 : 6;
    const tick = (px, label, anchor) => {
      g.append(s("line", { x1: px, x2: px, y1: plot.y1, y2: plot.y1 + 4, stroke: colors.muted }));
      g.append(s("text", { x: px, y: plot.y1 + 18, "text-anchor": anchor, fill: colors.muted, "data-xtick": "true" }, label));
    };
    if (isNum && xmax > xmin) {
      const all = niceTicks(xmin, xmax, compact ? 3 : 6);
      const xl = tickLabels(all);
      if (xl.base !== null) xBase = " (offset from " + xl.base + ")";
      all.forEach((t, i) => { if (t >= xmin && t <= xmax) tick(X(t), xl.labels[i], "middle"); });
    } else {
      const used = new Set();
      for (let k = 0; k <= xcount; k++) {
        const idx = Math.round((k / xcount) * (n - 1));
        if (used.has(idx)) continue;
        used.add(idx);
        const label = isTime ? String(dates[idx]).slice(0, 10) : String(dates[idx]).slice(0, 14);
        tick(X(xs[idx]), label, bars ? "middle" : k === 0 ? "start" : k === xcount ? "end" : "middle");
      }
    }
    if (xTitle || xBase) g.append(s("text", { x: (plot.x0 + plot.x1) / 2, y: plot.y1 + 33, "text-anchor": "middle", fill: colors.text, "data-axis": "x" }, xTitle + xBase));
    g.append(s("text", { x: 6, y: plot.y0 - 8, fill: colors.text, "data-axis": "y" }, yTitle + (yl.base !== null ? " (offset from " + yl.base + ")" : "") + (many ? "  (" + names.length + " series)" : "")));
    g.append(s("line", { x1: plot.x0, x2: plot.x1, y1: plot.y1, y2: plot.y1, stroke: colors.muted }));
    root.append(g);

    // series paths; null breaks the line (missing values are never filled or interpolated)
    const maxPts = Math.max(2, (plot.x1 - plot.x0) * 2);
    names.forEach((nm, ci) => {
      const col = columns[nm];
      let d = "";
      let pen = false;
      const color = colors.series[ci % colors.series.length];
      const stride = bars ? 1 : Math.max(1, Math.floor(n / maxPts));
      const bw = bars ? Math.max(1, ((plot.x1 - plot.x0) / n / names.length) * 0.8) : 0;
      for (let i = 0; i < n; i += stride) {
        const v = col[i];
        if (v === null || v === undefined || !Number.isFinite(v)) {
          pen = false;
          continue;
        }
        if (bars) {
          const x = X(xs[i]) - (bw * names.length) / 2 + bw * ci;
          d += `M${x.toFixed(1)} ${Y(0).toFixed(1)}V${Y(v).toFixed(1)}h${bw.toFixed(1)}V${Y(0).toFixed(1)}z`;
          continue;
        }
        d += (pen ? "L" : "M") + X(xs[i]).toFixed(1) + " " + Y(v).toFixed(1);
        pen = true;
      }
      if (scatter) {
        d = "";
        for (let i = 0; i < n; i++) {
          const v = col[i];
          if (v === null || v === undefined || !Number.isFinite(v)) continue;
          d += `M${(X(xs[i]) - 3.5).toFixed(1)} ${Y(v).toFixed(1)}a3.5 3.5 0 1 0 7 0a3.5 3.5 0 1 0 -7 0z`;
        }
        root.append(s("path", { d, fill: color, "data-series": nm, "data-mark": "point" }));
        return;
      }
      root.append(
        bars
          ? s("path", { d, fill: color, "fill-opacity": 0.8, "data-series": nm, "data-mark": "bar" })
          : s("path", { d, fill: "none", stroke: color, "stroke-width": many ? 1 : 1.6, "stroke-opacity": many ? 0.55 : 1, "stroke-linejoin": "round", "data-series": nm }),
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
    head.textContent = (xTitle && !isTime ? xTitle + " " : "") + (typeof dates[i] === "number" ? String(Number(dates[i].toPrecision(6))) : String(dates[i]));
    tip.append(head);
    names.slice(0, 8).forEach((nm, ci) => {
      const v = columns[nm][i];
      const row = document.createElement("div");
      const dot = document.createElement("i");
      dot.style.background = colors.series[ci % colors.series.length];
      row.append(dot, nm + ": " + (v === null || v === undefined ? "missing" : String(Number(Number(v).toPrecision(digits)))));
      tip.append(row);
      if (v !== null && v !== undefined && Number.isFinite(v))
        cur.append(s("circle", { cx: x, cy: Y(v), r: 3.5, fill: colors.series[ci % colors.series.length], stroke: colors.bg }));
    });
    if (names.length > 8) {
      const more = document.createElement("div");
      more.textContent = "+" + (names.length - 8) + " more series";
      tip.append(more);
    }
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
