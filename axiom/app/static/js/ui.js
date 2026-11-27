// Small DOM helpers. All text is inserted via textContent (no HTML parsing), so API strings can never inject markup.
export function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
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

export function shortHash(h) {
  return typeof h === "string" ? h.slice(0, 12) : "";
}

export function errorBox(err) {
  // Typed API errors are shown verbatim: "<Type>: <message>".
  const type = err && err.type ? err.type : "Error";
  const msg = err && err.message ? err.message : String(err);
  return el("div", { class: "error", role: "alert", "data-error-type": type }, type + ": " + msg);
}

export function emptyState(onNav) {
  return el(
    "div",
    { class: "empty", "data-testid": "empty-state" },
    el("h2", null, "No data loaded"),
    el("p", null, "This workstation shows only data you bring: a provider using your own API key, or a file you upload."),
    el(
      "div",
      { class: "row" },
      el("a", { class: "btn primary", href: "#/data", onclick: onNav }, "Connect a provider"),
      el("a", { class: "btn", href: "#/data", onclick: onNav }, "Upload a file"),
    ),
  );
}

export function provBadge(p) {
  if (!p) return el("span", { class: "badge off" }, "no provenance");
  if (p.kind === "provider") {
    return el(
      "span",
      { class: "badge provider", title: "provider data" },
      [p.provider, p.endpoint, p.retrieved_at, "sha " + shortHash(p.sha256)].filter(Boolean).join(" | "),
    );
  }
  if (p.kind === "upload") {
    const tr = (p.transformations || []).length;
    return el(
      "span",
      { class: "badge upload", title: "uploaded file" },
      [p.filename, "sha " + shortHash(p.sha256), p.uploaded_at, tr + " transformation(s)"].join(" | "),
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
