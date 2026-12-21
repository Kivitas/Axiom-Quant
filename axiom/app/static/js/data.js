import { api, getJSON, sendJSON } from "./api.js";
import { store, refresh } from "./store.js";
import { el, clear, errorBox, provBadge, provDetail, field, uid, fmtNum, emptyState } from "./ui.js";
import { watchlistCard } from "./watchlists.js";
import { forgetColumns } from "./forms.js";

const PAGE = 25;
const ASSET_CLASSES = ["stock", "etf", "index", "crypto", "fx", "commodity", "macro"];
const INTERVALS = ["1d", "4h", "1h", "30m", "15m", "5m", "1m", "1w", "1mo"];
let caps = null;
let capsError = null;
let flash = null;
let pendingFill = null; // {provider, symbol, asset_class} chosen from a watchlist; applied to that provider's fetch form once

function providerCard(p, rerender) {
  const status = el("div");
  const out = el("div", { "aria-live": "polite" });
  const keyId = uid("key");
  const keyInput = el("input", {
    id: keyId, type: "password", autocomplete: "off", spellcheck: "false", name: "provider-key-" + p.name, "data-testid": "key-input",
    placeholder: p.env_var ? "or set " + p.env_var : "API key",
  });
  const saveBtn = el("button", { class: "btn primary", type: "submit" }, "Save key");
  const keyForm = el(
    "form",
    { autocomplete: "off", onsubmit: async (e) => {
      e.preventDefault();
      clear(out);
      const value = keyInput.value;
      if (!value) return;
      saveBtn.disabled = true;
      try {
        await sendJSON("/api/providers/" + encodeURIComponent(p.name) + "/key", "POST", { key: value });
        keyInput.value = "";
        keyInput.remove(); // cleared from the DOM; the card is rebuilt from server state
        await refresh();
        rerender();
      } catch (err) {
        keyInput.value = "";
        out.append(errorBox(err));
        saveBtn.disabled = false;
      }
    } },
    el("div", { class: "row" }, field("API key", keyInput, keyId), el("div", null, saveBtn)),
  );
  const forget = el(
    "button",
    { class: "btn small danger", type: "button", onclick: async () => {
      clear(out);
      try {
        await api("/api/providers/" + encodeURIComponent(p.name) + "/key", { method: "DELETE" });
        await refresh();
        rerender();
      } catch (err) {
        out.append(errorBox(err));
      }
    } },
    "Remove key",
  );
  status.append(
    el("span", { class: "badge " + (p.key_present ? "ok" : "off"), "data-testid": "key-status" }, p.key_present ? "key present" : "no key"),
  );

  // fetch form: asset class + interval + provider-driven symbol search; capability hints come from the server
  const cap = caps && caps.providers && caps.providers[p.name];
  const sym = el("input", { id: uid("sym"), type: "text", required: true, autocomplete: "off", placeholder: "symbol / series id", "data-testid": "symbol-input" });
  const start = el("input", { id: uid("start"), type: "date" });
  const end = el("input", { id: uid("end"), type: "date" });
  const acId = uid("ac");
  const ivId = uid("iv");
  const acSel = el("select", { id: acId, "data-testid": "asset-class" }, ASSET_CLASSES.map((c) => el("option", { value: c }, c)));
  const ivSel = el("select", { id: ivId, "data-testid": "interval" }, INTERVALS.map((c) => el("option", { value: c }, c)));
  const hint = el("div", { class: "muted hint", "data-testid": "cap-hint", "aria-live": "polite" });
  const fetchBtn = el("button", { class: "btn", type: "submit", "data-testid": "fetch-btn" }, "Fetch");
  function applyCaps() {
    if (cap) {
      for (const o of acSel.options) o.disabled = Array.isArray(cap.asset_classes) && !cap.asset_classes.includes(o.value);
      for (const o of ivSel.options) o.disabled = Array.isArray(cap.intervals) && !cap.intervals.includes(o.value);
      if (acSel.selectedOptions[0] && acSel.selectedOptions[0].disabled) acSel.value = [...acSel.options].find((o) => !o.disabled)?.value ?? acSel.value;
      if (ivSel.selectedOptions[0] && ivSel.selectedOptions[0].disabled) ivSel.value = [...ivSel.options].find((o) => !o.disabled)?.value ?? ivSel.value;
    }
    const bad = cap && ((acSel.selectedOptions[0] && acSel.selectedOptions[0].disabled) || (ivSel.selectedOptions[0] && ivSel.selectedOptions[0].disabled));
    fetchBtn.disabled = !!bad;
    clear(hint);
    if (cap) {
      hint.append("Supported here: " + (cap.asset_classes || []).join(", ") + " | " + (cap.intervals || []).join(", ") + ". ");
      if (cap.verified === "unverified") hint.append(el("span", { class: "badge off", "data-testid": "unverified-badge", title: "These capabilities are not verified against the provider documentation" }, "unverified"));
      else if (cap.verified) hint.append(el("span", { class: "badge ok" }, "verified: " + cap.verified));
    } else if (capsError) hint.append("Capability hints unavailable: " + capsError.type + ": " + capsError.message);
  }
  acSel.addEventListener("change", applyCaps);
  ivSel.addEventListener("change", applyCaps);
  applyCaps();
  const fill = pendingFill && pendingFill.provider === p.name ? pendingFill : null;
  if (fill) {
    pendingFill = null;
    sym.value = fill.symbol;
    if (fill.asset_class) {
      const o = [...acSel.options].find((x) => x.value === fill.asset_class && !x.disabled);
      if (o) acSel.value = o.value;
    }
    applyCaps();
    queueMicrotask(() => { sym.scrollIntoView({ block: "center" }); sym.focus(); });
  }

  // symbol search: shows only what the provider returns
  const searchIn = el("input", { id: uid("q"), type: "search", autocomplete: "off", placeholder: "name or ticker", "data-testid": "search-input" });
  const searchBtn = el("button", { class: "btn", type: "submit", "data-testid": "search-btn", disabled: cap && cap.search === false }, "Search");
  const searchOut = el("div", { "data-testid": "search-results", "aria-live": "polite" });
  const searchForm = el("form", { role: "search", onsubmit: async (e) => {
    e.preventDefault();
    clear(searchOut);
    const q = searchIn.value.trim();
    if (!q) return;
    searchBtn.disabled = true;
    searchOut.append(el("div", { class: "notice" }, "Searching " + p.name + "..."));
    try {
      const ac = acSel.value && !(acSel.selectedOptions[0] && acSel.selectedOptions[0].disabled) && p.name !== "fmp"
        ? "&asset_class=" + encodeURIComponent(acSel.value)
        : "";
      const r = await getJSON("/api/providers/" + encodeURIComponent(p.name) + "/search?q=" + encodeURIComponent(q) + ac);
      clear(searchOut);
      const res = r.results || [];
      if (!res.length) {
        searchOut.append(el("div", { class: "notice", "data-testid": "search-empty" }, p.name + " returned no results for \"" + q + "\"."));
        return;
      }
      const tb = el("tbody");
      for (const it of res) {
        tb.append(el("tr", { "data-symbol": it.symbol },
          el("td", { class: "mono", "data-label": "Symbol" }, it.symbol),
          el("td", { "data-label": "Name" }, it.name || ""),
          el("td", { "data-label": "Class" }, it.asset_class || ""),
          el("td", { "data-label": "Exchange" }, it.exchange || ""),
          el("td", { "data-label": "Ccy" }, it.currency || ""),
          el("td", { "data-label": "Use" }, el("button", { class: "btn small", type: "button", onclick: () => {
            sym.value = it.symbol;
            if (it.asset_class) {
              const o = [...acSel.options].find((x) => x.value === it.asset_class && !x.disabled);
              if (o) acSel.value = o.value;
            }
            applyCaps();
            sym.focus();
          } }, "Use"))));
      }
      searchOut.append(el("div", { class: "tablewrap" }, el("table", { class: "stack-sm" },
        el("thead", null, el("tr", null, ["Symbol", "Name", "Class", "Exchange", "Ccy", ""].map((h) => el("th", { scope: "col" }, h)))), tb)),
      el("div", { class: "muted", style: "font-size:12px" }, "Results are exactly what " + p.name + " reported."));
    } catch (err) {
      clear(searchOut);
      searchOut.append(errorBox(err));
    } finally {
      searchBtn.disabled = !!(cap && cap.search === false);
    }
  } },
  el("div", { class: "row" }, field("Search symbols", searchIn, searchIn.id), el("div", null, searchBtn)),
  cap && cap.search === false ? el("div", { class: "muted hint" }, p.name + " has no symbol search endpoint. Type the symbol directly.") : null);

  const result = el("div");
  const fetchForm = el(
    "form",
    { onsubmit: async (e) => {
      e.preventDefault();
      clear(result);
      fetchBtn.disabled = true;
      const body = { symbol: sym.value.trim(), asset_class: acSel.value, interval: ivSel.value };
      if (start.value) body.start = start.value;
      if (end.value) body.end = end.value;
      try {
        const r = await sendJSON("/api/providers/" + encodeURIComponent(p.name) + "/fetch", "POST", body);
        flash = el("div", { class: "notice", role: "status", "data-testid": "flash" }, "Fetched dataset " + r.dataset_id + " from " + p.name + " (" + (r.preview_rows || []).length + " preview rows). ", provBadge(Array.isArray(r.provenance) ? r.provenance[0] : r.provenance),
          " ", el("a", { href: "#/chart?ds=" + encodeURIComponent(r.dataset_id) }, "Open in Chart"));
        await refresh();
        rerender();
      } catch (err) {
        result.append(errorBox(err));
      } finally {
        applyCaps();
      }
    } },
    el("div", { class: "row" }, field("Asset class", acSel, acId), field("Interval", ivSel, ivId)),
    hint,
    el("div", { class: "row", style: "margin-top:8px" },
      field("Symbol", sym, sym.id), field("Start", start, start.id), field("End", end, end.id), el("div", null, fetchBtn)),
  );
  return el(
    "article",
    { class: "card", "data-provider": p.name, "aria-label": p.name },
    el("div", { class: "row", style: "justify-content:space-between" }, el("h2", null, p.name), status),
    p.env_var ? el("p", { class: "muted mono", style: "font-size:12px" }, "env: " + p.env_var + " | a typed key is sent once to the local server and kept in its memory only") : null,
    p.key_present ? el("div", { class: "row" }, forget) : keyForm,
    el("hr", { style: "border:0;border-top:1px solid var(--line);margin:12px 0" }),
    searchForm,
    searchOut,
    el("div", { style: "height:10px" }),
    fetchForm,
    out,
    result,
  );
}

function uploadCard(rerender) {
  const input = el("input", { type: "file", accept: ".csv,.parquet,.xlsx,.xls", class: "sr-only", id: "file-input", "data-testid": "file-input" });
  const sheet = el("input", { type: "text", id: "sheet-input", placeholder: "Excel sheet name (optional)", autocomplete: "off" });
  const out = el("div", { "aria-live": "polite" });
  const zone = el(
    "div",
    { class: "dropzone", tabindex: 0, role: "button", "aria-label": "Upload a file: drop a CSV, Parquet or Excel file here, or press Enter to choose" },
    el("strong", null, "Upload a file"),
    el("div", { class: "muted" }, "Drop a CSV, Parquet or Excel file here, or click to choose. Parsed locally; missing values stay missing."),
  );
  async function send(file) {
    clear(out);
    const fd = new FormData();
    fd.append("file", file);
    if (sheet.value.trim()) fd.append("sheet", sheet.value.trim());
    out.append(el("div", { class: "notice" }, "Uploading " + file.name + "..."));
    try {
      const r = await api("/api/uploads", { method: "POST", body: fd });
      clear(out);
      const prov0 = Array.isArray(r.provenance) ? r.provenance[0] : r.provenance;
      const tr = (prov0 && prov0.transformations) || [];
      flash = el("div", { class: "notice", role: "status", "data-testid": "flash" },
        "Uploaded " + file.name + " as dataset " + r.dataset_id + ". ", provBadge(Array.isArray(r.provenance) ? r.provenance[0] : r.provenance),
        el("div", { class: "muted" }, tr.length ? "Transformations applied: " + tr.join("; ") : "No transformations applied."));
      await refresh();
      rerender();
    } catch (err) {
      clear(out);
      out.append(errorBox(err));
    }
  }
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) send(f);
  });
  input.addEventListener("change", () => {
    if (input.files[0]) send(input.files[0]);
    input.value = "";
  });
  return el("section", { class: "card", "aria-label": "Upload" },
    el("h2", null, "Upload a file"), el("div", { style: "height:10px" }), zone, input,
    el("div", { style: "height:10px" }), field("Sheet (Excel only)", sheet, "sheet-input"), out);
}

async function viewRaw(host, ds, offset = 0) {
  clear(host);
  host.append(el("div", { class: "notice" }, "Loading..."));
  try {
    const r = await getJSON("/api/datasets/" + encodeURIComponent(ds.id) + "?limit=" + PAGE + "&offset=" + offset);
    const s = r.series;
    const names = Object.keys(s.columns);
    const tb = el("tbody");
    s.dates.forEach((d, i) => {
      tb.append(el("tr", null, el("td", { class: "mono" }, String(d)),
        names.map((n) => {
          const v = s.columns[n][i];
          return v === null || v === undefined ? el("td", { class: "na" }, "NA") : el("td", { class: "num" }, fmtNum(v));
        })));
    });
    const total = ds.rows;
    clear(host);
    host.append(
      el("h2", null, "Raw table: " + ds.label),
      el("p", { class: "muted" }, "Rows " + (offset + 1) + " to " + (offset + s.dates.length) + " of " + total + ". NA = missing in the source (never filled)."),
      el("div", { class: "tablewrap", tabindex: 0, "data-testid": "raw-table" },
        el("table", null, el("thead", null, el("tr", null, el("th", null, "index"), names.map((n) => el("th", null, n)))), tb)),
      el("div", { class: "row", style: "margin-top:8px" },
        el("button", { class: "btn small", type: "button", disabled: offset <= 0, onclick: () => viewRaw(host, ds, Math.max(0, offset - PAGE)) }, "Previous"),
        el("button", { class: "btn small", type: "button", "data-testid": "next-page", disabled: offset + PAGE >= total, onclick: () => viewRaw(host, ds, offset + PAGE) }, "Next"),
        el("button", { class: "btn small", type: "button", onclick: () => clear(host) }, "Close")),
      el("details", { class: "prov", open: true }, el("summary", null, "Provenance"), ...(Array.isArray(r.provenance) ? r.provenance : [r.provenance]).filter(Boolean).map((p) => provDetail(p))),
    );
    host.scrollIntoView({ block: "nearest" });
  } catch (err) {
    clear(host);
    host.append(errorBox(err));
  }
}

function datasetTable(rerender) {
  const rawHost = el("section", { class: "card", "aria-label": "Raw table viewer", hidden: true });
  const wrap = el("div");
  if (!store.datasets.length) {
    wrap.append(el("p", { class: "muted", "data-testid": "no-datasets" }, "No datasets yet. Connect a provider or upload a file above."));
    return wrap;
  }
  const tb = el("tbody");
  for (const d of store.datasets) {
    const p = (d.provenance && (Array.isArray(d.provenance) ? d.provenance[0] : d.provenance)) || null;
    tb.append(el("tr", { "data-dataset": d.id },
      el("td", { "data-label": "Dataset" }, el("strong", null, d.label), el("div", { class: "muted mono", style: "font-size:12px" }, d.id)),
      el("td", { "data-label": "Kind" }, d.kind),
      el("td", { "data-label": "Shape", class: "mono" }, d.rows + " x " + d.cols),
      el("td", { "data-label": "Provenance" }, provBadge(p), el("details", { class: "prov" }, el("summary", null, "details"), p ? provDetail(p) : null)),
      el("td", { "data-label": "Actions" }, el("div", { class: "row" },
        el("button", { class: "btn small", type: "button", onclick: () => { rawHost.hidden = false; viewRaw(rawHost, d, 0); } }, "View raw"),
        el("a", { class: "btn small", href: "#/chart?ds=" + encodeURIComponent(d.id) }, "Chart"),
        el("button", { class: "btn small danger", type: "button", onclick: async () => {
          try { await api("/api/datasets/" + encodeURIComponent(d.id), { method: "DELETE" }); } catch (err) { wrap.prepend(errorBox(err)); return; }
          forgetColumns(d.id);
          await refresh(); rerender();
        } }, "Delete")))));
  }
  wrap.append(el("div", { class: "tablewrap" }, el("table", { class: "stack-sm", "data-testid": "dataset-table" },
    el("thead", null, el("tr", null, ["Dataset", "Kind", "Shape", "Provenance", "Actions"].map((h) => el("th", { scope: "col" }, h)))), tb)),
    el("div", { style: "height:16px" }), rawHost);
  return wrap;
}

export async function render(root) {
  try {
    caps = await getJSON("/api/providers/capabilities");
    capsError = null;
  } catch (e) {
    caps = null;
    capsError = e;
  }
  async function paint(opts = {}) {
    clear(root);
    root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Data"),
      el("p", null, "Data enters only from a provider using your own API key, or from a file you upload."))));
    if (store.error) root.append(errorBox(store.error));
    if (flash) { root.append(flash); flash = null; }
    if (!store.datasets.length) root.append(emptyState(() => {}));
    const grid = el("div", { class: "grid", "data-testid": "providers" });
    for (const p of store.providers) grid.append(providerCard(p, paint));
    grid.append(uploadCard(paint));
    root.append(watchlistCard((it) => { pendingFill = it; paint(); }), el("div", { style: "height:16px" }),
      el("h3", null, "Providers and uploads"), el("div", { style: "height:10px" }), grid,
      el("div", { style: "height:24px" }), el("h3", null, "Datasets"), el("div", { style: "height:10px" }), datasetTable(paint));
  }
  await paint();
}
