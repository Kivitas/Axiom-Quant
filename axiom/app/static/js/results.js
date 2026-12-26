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

// ---- model warnings -------------------------------------------------------------------------------------------------
// Problems that a result reports about itself: fits that did not converge or stopped at a bound, too few rows, and texts that the
// server marks as warnings. Read from the response only; nothing is judged here.
const WARN_TEXT = /^\s*warning\b|\btoo few\b|\bfewer than\b|\b(not|non-)\s?converged?\b/i;
const no = (v) => v === false || /^(false|no)$/i.test(String(v));

export function resultWarnings(result) {
  const r = result || {};
  const items = [];
  for (const t of r.tables || []) {
    const { title, columns, rows, note } = normTable(t);
    const at = title ? title + ": " : "";
    if (columns.length === 2) {
      for (const [k, v] of rows) {
        const name = String(k);
        if (/\bnon-converged\b/i.test(name)) {
          if (Number(v) > 0) items.push(at + v + " " + name + ". Values that rest on them are unreliable.");
        } else if (/converged$/i.test(name) && no(v)) items.push(at + "the model fit did not converge. Treat its estimates and forecasts as unreliable.");
        else if (/\bat (a )?bounds?$/i.test(name) && v && !/^none$/i.test(String(v)))
          items.push(at + name + ": " + (Array.isArray(v) ? v.join(", ") : v) + ". The fit stopped at the edge of the allowed range, so standard errors and forecasts may be unreliable.");
      }
    } else {
      columns.forEach((c, i) => {
        if (!/(^|[\s_])converged$/i.test(String(c)) || /non-/i.test(String(c))) return;
        const bad = rows.filter((row) => no(row[i]));
        if (bad.length) items.push(at + bad.length + " of " + rows.length + " fits did not converge (" + bad.slice(0, 5).map((row) => row[0]).join(", ") + (bad.length > 5 ? ", ..." : "") + ").");
      });
    }
    if (note && WARN_TEXT.test(note)) items.push(at + note);
  }
  const texts = (r.text || []).filter((t) => typeof t === "string" && WARN_TEXT.test(t));
  return { items: [...items, ...texts.map((t) => t.replace(/^\s*warning:?\s*/i, ""))], texts };
}

// Number of warnings in a run response (a tearsheet: over all its sections).
export function warningCount(resp) {
  const parts = resp && Array.isArray(resp.sections) ? resp.sections.map((s) => s.result) : [resp && resp.result];
  return parts.reduce((n, p) => n + resultWarnings(p).items.length, 0);
}

// -> [box or null, the result's texts that are not already in the box]
export function warningBox(result) {
  const { items, texts } = resultWarnings(result);
  const rest = ((result || {}).text || []).filter((t) => !texts.includes(t));
  if (!items.length) return [null, rest];
  return [el("div", { class: "model-warnings", role: "note", "aria-label": "Warnings about this result", "data-testid": "model-warnings" },
    el("strong", null, items.length === 1 ? "Warning: check before using this result" : items.length + " warnings: check before using this result"),
    el("ul", null, items.map((t) => el("li", null, t)))), rest];
}

// result = {tables:[], series:[], text:[]}; everything drawn comes from the response.
export function renderResult(container, result, { watermark = null } = {}) {
  const r = result || {};
  const wrap = el("div", { class: "stack", "data-testid": "result" });
  const [warn, text] = warningBox(r);
  if (warn) wrap.append(warn);
  for (const t of text) wrap.append(el("p", null, typeof t === "string" ? t : JSON.stringify(t)));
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
