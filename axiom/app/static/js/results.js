import { el, fmtCell, provenanceBlock } from "./ui.js";
import { PERCENT_LABELS } from "./meta.js";
import { drawLineChart } from "./chart.js";

function normTable(t) {
  if (Array.isArray(t)) t = { rows: t };
  let columns = t.columns;
  let rows = t.rows || t.data || [];
  if (columns && !Array.isArray(columns) && typeof columns === "object") {
    const names = Object.keys(columns);
    const len = names.length ? columns[names[0]].length : 0;
    rows = Array.from({ length: len }, (_, i) => names.map((k) => columns[k][i]));
    columns = names;
  } else if (rows.length && !Array.isArray(rows[0]) && typeof rows[0] === "object") {
    columns = columns || Object.keys(rows[0]);
    rows = rows.map((r) => columns.map((c) => r[c]));
  }
  return { title: t.title || t.name || "", columns: columns || [], rows, note: t.note || "" };
}

export function renderTable(t, opts = {}) {
  const { title, columns, rows, note } = normTable(t);
  const numCol = columns.map((_, i) => rows.some((r) => typeof r[i] === "number") && rows.every((r) => r[i] === null || r[i] === undefined || typeof r[i] === "number"));
  const tb = el("tbody");
  for (const r of rows) {
    const rowPct = typeof r[0] === "string" && PERCENT_LABELS.has(r[0]);
    tb.append(
      el(
        "tr",
        null,
        r.map((v, i) => {
          if (v === null || v === undefined) return el("td", { class: "na", "data-label": columns[i] }, "NA");
          if (typeof v !== "number") return el("td", { "data-label": columns[i] }, typeof v === "object" ? JSON.stringify(v) : String(v));
          const pct = rowPct || PERCENT_LABELS.has(columns[i]);
          return el("td", { class: "num", "data-label": columns[i], title: String(v) }, fmtCell(v, pct));
        }),
      ),
    );
  }
  const kv = columns.length <= 3 && /^(name|metric)$/i.test(String(columns[0]));
  const table = el(
    "table",
    { class: [opts.stack ? "stack-sm" : "", kv ? "kv-table" : ""].join(" ").trim() || null },
    el("thead", null, el("tr", null, columns.map((c, i) => el("th", { scope: "col", class: numCol[i] || (kv && i) ? "num" : null }, c)))),
    tb,
  );
  return el("div", { class: "table-block" },
    title ? el("div", { class: "caption" }, title) : null,
    el("div", { class: "tablewrap" + (kv ? " fit" : ""), tabindex: 0, role: "region", "aria-label": title || "table" }, table),
    note ? el("div", { class: "hint muted" }, String(note)) : null);
}

function renderLattice(lat) {
  if (!lat || !Array.isArray(lat.grid)) return null;
  const rows = lat.grid.map((row) => (Array.isArray(row) ? row.map((v) => (v > 0 ? "+" : "-")).join("") : String(row))).join("\n");
  return el("div", null,
    lat.title ? el("div", { class: "caption" }, String(lat.title)) : null,
    el("pre", { class: "mono", style: "font-size:10px;line-height:1;overflow:auto" }, rows));
}

export function normSeries(s) {
  if (s.dates && s.columns) return { title: s.title || s.name || "", dates: s.dates, columns: s.columns, xLabel: s.x_label || "date", yLabel: s.y_label };
  const x = s.x || s.index || s.dates || [];
  if (s.columns && !s.dates) return { title: s.title || s.name || "", dates: s.x || s.index || [], columns: s.columns, xLabel: s.x_label, yLabel: s.y_label };
  if (s.y) return { title: s.title || s.name || "", dates: x, columns: { [s.name || "value"]: s.y }, xLabel: s.x_label, yLabel: s.y_label };
  return { title: s.title || "", dates: x, columns: s.values ? { [s.name || "value"]: s.values } : {}, xLabel: s.x_label, yLabel: s.y_label };
}

// result = {tables:[], series:[], text:[]}; everything drawn comes from the response.
export function renderResult(container, result, { watermark = null } = {}) {
  const r = result || {};
  const wrap = el("div", { class: "stack", "data-testid": "result" });
  for (const t of r.text || []) wrap.append(el("p", null, typeof t === "string" ? t : JSON.stringify(t)));
  for (const t of r.tables || []) wrap.append(renderTable(t));
  if (r.lattice) {
    const ln = renderLattice(r.lattice);
    if (ln) wrap.append(ln);
  }
  for (const s of r.series || []) {
    const ns = normSeries(s);
    drawLineChart(wrap, { ...ns, watermark });
  }
  container.append(wrap);
  return wrap;
}

export function renderProvenance(container, prov) {
  container.append(provenanceBlock(prov));
}
