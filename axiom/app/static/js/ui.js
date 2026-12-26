// Small DOM helpers. All text is inserted via textContent (no HTML parsing), so API strings can never inject markup.
export function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v; // CSSOM, not a style attribute (CSP)
    else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
    else if (v === true) n.setAttribute(k, "");
    else n.setAttribute(k, v);
  }
  append(n, kids);
  return n;
}

export function append(node, kids) {
  for (const k of kids) {
    if (k === null || k === undefined || k === false) continue;
    if (Array.isArray(k)) append(node, k);
    else node.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return node;
}

export function clear(node) {
  node.replaceChildren();
  return node;
}

export function fmtNum(v) {
  if (v === null || v === undefined) return "";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  return String(Number(n.toPrecision(7)));
}

// Table-cell formatting. The full value stays available as the cell's title.
export function fmtCell(v, percent) {
  if (!Number.isFinite(v)) return String(v);
  if (percent) return (v * 100).toFixed(2) + "%";
  if (Number.isInteger(v)) return Math.abs(v) >= 10000 ? v.toLocaleString("en-US") : String(v);
  const a = Math.abs(v);
  if (a >= 10000) return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (a !== 0 && a < 1e-4) return v.toExponential(3);
  return String(Number(v.toPrecision(5)));
}

// Screen-reader announcement for run completion / route results (one polite region, outside <main>).
export function announce(msg) {
  const n = document.getElementById("announce");
  if (n) n.textContent = msg;
}

export function shortHash(h) {
  return typeof h === "string" ? h.slice(0, 12) : "";
}

const TYPE_HINTS = {
  ComputeTimeout: "The run was stopped at the server's time limit. Use fewer rows, fewer draws or a coarser setting and run it again.",
  Busy: "Other runs are still using the server. Wait for one to finish or cancel it, then try again.",
};
const HINTS = [
  [/column .* is not numeric/i, "Pick a numeric column."],
  [/numeric columns: \[\]/i, "This dataset has no numeric column. Remove thousands separators or text from the price cells and load it again."],
  [/at least two column/i, "Select two or more columns above."],
  [/choose a column/i, "Select a column above."],
  [/no dataset|not found/i, "Datasets are kept in memory and ids reset when the server restarts. Load the file or series again."],
];
export function errorHint(err) {
  const msg = (err && err.message) || "";
  const hit = HINTS.find(([re]) => re.test(msg));
  const text = (err && TYPE_HINTS[err.type]) || (hit && hit[1]);
  return text ? el("div", { class: "hint muted", "data-testid": "error-hint" }, text) : null;
}

export function errorBox(err) {
  // Typed API errors are shown verbatim: "<Type>: <message>".
  const type = err && err.type ? err.type : "Error";
  const msg = err && err.message ? err.message : String(err);
  return el("div", { class: "error", role: "alert", "data-error-type": type }, type + ": " + msg);
}

// On the Data page the two empty-state actions move focus to the matching control; elsewhere they navigate there first.
export function focusData(target) {
  const sel = target === "upload" ? '[data-testid="dropzone"]' : '[data-testid="providers"] input';
  const n = document.querySelector(sel);
  if (!n) return false;
  const card = n.closest("details");
  if (card) card.open = true;
  n.scrollIntoView({ block: "center" });
  n.focus();
  return true;
}

export function emptyState() {
  const go = (target) => (e) => {
    e.preventDefault();
    if (focusData(target)) return;
    location.hash = "#/data?focus=" + target;
  };
  return el(
    "div",
    { class: "empty", "data-testid": "empty-state" },
    el("h2", null, "No data loaded"),
    el("p", null, "This workstation shows only data you bring: a provider using your own API key, or a file you upload."),
    el(
      "div",
      { class: "row" },
      el("a", { class: "btn primary", href: "#/data?focus=provider", onclick: go("provider") }, "Connect a provider"),
      el("a", { class: "btn", href: "#/data?focus=upload", onclick: go("upload") }, "Upload a file"),
    ),
  );
}

export function provBadge(p) {
  if (!p) return el("span", { class: "badge off" }, "no provenance");
  if (p.kind === "provider") {
    return el(
      "span",
      { class: "badge provider", title: "provider data" },
      [p.provider, p.endpoint, shortTime(p.retrieved_at), "sha " + shortHash(p.sha256)].filter(Boolean).join(" | "),
    );
  }
  if (p.kind === "upload") {
    const tr = (p.transformations || []).length;
    return el(
      "span",
      { class: "badge upload", title: "uploaded file" },
      [p.filename, "sha " + shortHash(p.sha256), shortTime(p.uploaded_at), tr + " transformation(s)"].join(" | "),
    );
  }
  if (p.kind === "derived") {
    const t = p.transformation || {};
    return el("span", { class: "badge upload", title: "derived dataset" },
      ["derived", t.type, t.rule, p.parent && p.parent.dataset_id ? "from " + p.parent.dataset_id : "", "sha " + shortHash(p.sha256)].filter(Boolean).join(" | "));
  }
  if (p.kind === "simulation") {
    return el("span", { class: "badge simulation" }, "simulation | " + (p.simulator || "") + " | not market data");
  }
  return el("span", { class: "badge" }, p.kind || "provenance");
}

function valueNode(v) {
  if (v !== null && typeof v === "object") return el("pre", null, JSON.stringify(v, null, 2));
  return String(v);
}

export function provDetail(p) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of Object.entries(p || {})) {
    dl.append(el("dt", null, k), el("dd", null, valueNode(v)));
  }
  return dl;
}

// Provenance shown under every result: dataset hashes, code version, params.
export function provenanceBlock(list, { open = true } = {}) {
  const items = Array.isArray(list) ? list : list ? [list] : [];
  const d = el("details", { class: "prov", "data-testid": "provenance", open });
  d.append(el("summary", null, "Provenance (" + items.length + ")"));
  for (const p of items) d.append(el("div", { class: "prov-item" }, provBadge(p), provDetail(p)));
  return d;
}

export function field(label, control, id) {
  return el("div", { class: "field" }, el("label", { for: id }, label), control);
}

let seq = 0;
export function uid(prefix) {
  seq += 1;
  return prefix + "-" + seq;
}

// "2024-01-02T10:11:12.123456+00:00" -> "2024-01-02 10:11 UTC". The full value stays in titles and Details.
export function shortTime(t) {
  const s = String(t || "");
  const m = s.match(/^(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d)(?::\d\d(?:\.\d+)?)?(Z|\+00:00)?$/);
  return m ? m[1] + " " + m[2] + (m[3] ? " UTC" : "") : s;
}

// Selector text for a dataset: enough to tell two uploads of the same file apart.
export function dsLabel(d) {
  const day = (t) => String(t).slice(0, 10);
  return d.label + " (" + d.id + ") | " + d.rows + " rows" + (d.first_bar ? ", " + day(d.first_bar) + " to " + day(d.last_bar) : "");
}

// After a run disables the focused button, focus would fall back to <body>: move it to the result instead.
export function focusResult(node, button) {
  const a = document.activeElement;
  if (!node || (a && a !== document.body && a !== button)) return;
  node.tabIndex = -1;
  node.focus({ preventScroll: true });
  node.scrollIntoView({ block: "nearest" });
}

// Jump buttons for long stacked results. Buttons, not fragment links: the URL hash belongs to the router.
export function sectionIndex(items) {
  if (items.length < 2) return null;
  return el("nav", { class: "row section-index", "aria-label": "Sections", "data-testid": "section-index" },
    el("span", { class: "muted" }, "Jump to:"),
    items.map(([title, node]) => el("button", { class: "btn small", type: "button", onclick: () => {
      node.open = true;
      node.scrollIntoView({ block: "start" });
      const s = node.querySelector("summary");
      if (s) s.focus({ preventScroll: true });
    } }, title)));
}
