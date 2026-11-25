import { el, fmtNum, provenanceBlock } from "./ui.js";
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
  return { title: t.title || t.name || "", columns: columns || [], rows };
}

export function renderTable(t, opts = {}) {
  const { title, columns, rows } = normTable(t);
  const tb = el("tbody");
  for (const r of rows) {
    tb.append(
      el(
        "tr",
        null,
        r.map((v, i) => {
          if (v === null || v === undefined) return el("td", { class: "na", "data-label": columns[i] }, "NA");
          const isNum = typeof v === "number";
          return el("td", { class: isNum ? "num" : "", "data-label": columns[i] }, isNum ? fmtNum(v) : String(v));
        }),
      ),
    );
  }
  const table = el(
    "table",
    { class: opts.stack ? "stack-sm" : "" },
    el("thead", null, el("tr", null, columns.map((c) => el("th", { scope: "col" }, c)))),
    tb,
  );
  return el("div", null, title ? el("div", { class: "caption" }, title) : null, el("div", { class: "tablewrap", tabindex: 0 }, table));
}

export function normSeries(s) {
  if (s.dates && s.columns) return { title: s.title || s.name || "", dates: s.dates, columns: s.columns };
  const x = s.x || s.index || s.dates || [];
  if (s.columns && !s.dates) return { title: s.title || s.name || "", dates: s.x || s.index || [], columns: s.columns, xLabel: s.x_label };
  if (s.y) return { title: s.title || s.name || "", dates: x, columns: { [s.name || "value"]: s.y } };
  return { title: s.title || "", dates: x, columns: s.values ? { [s.name || "value"]: s.values } : {} };
}

// result = {tables:[], series:[], text:[]}; everything drawn comes from the response.
export function renderResult(container, result, { watermark = null } = {}) {
  const r = result || {};
  const wrap = el("div", { class: "stack", "data-testid": "result" });
  for (const t of r.text || []) wrap.append(el("p", null, typeof t === "string" ? t : JSON.stringify(t)));
  for (const t of r.tables || []) wrap.append(renderTable(t));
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
