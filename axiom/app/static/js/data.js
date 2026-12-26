import { api, getJSON, sendJSON } from "./api.js";
import { store, refresh } from "./store.js";
import { el, clear, errorBox, focusData, shortTime, provBadge, provDetail, field, uid, fmtNum, emptyState } from "./ui.js";
import { watchlistCard } from "./watchlists.js";
import { forgetColumns } from "./forms.js";
import { datasetInfo, adjNote, pickPriceColumn, NO_NUMERIC } from "./columns.js";
import { confirmAction } from "./save.js";

const PAGE = 25;
const ASSET_CLASSES = ["stock", "etf", "index", "crypto", "fx", "commodity", "macro"];
const INTERVALS = ["1d", "4h", "1h", "30m", "15m", "5m", "1m", "1w", "1mo"];
let caps = null;
let capsError = null;
let flash = null;
let pendingFill = null; // {provider, symbol, asset_class} chosen from a watchlist; applied to that provider's fetch form once

function isoDaysAgo(days) {
  return new Date(Date.now() - days * 86400000).toISOString().slice(0, 10);
}

function rangeButtons(startEl, endEl) {
  const mk = (lbl, days) => el("button", {
    class: "btn small", type: "button",
    onclick: () => {
      endEl.value = new Date().toISOString().slice(0, 10);
      startEl.value = days === null ? "" : isoDaysAgo(days);
    },
  }, lbl);
  return el("div", { class: "row", style: "gap:4px;margin-top:4px" },
    el("span", { class: "muted", style: "font-size:11px" }, "Range:"),
    mk("1Y", 365), mk("3Y", 365 * 3), mk("5Y", 365 * 5), mk("Max", null));
}

const openCards = new Set(); // provider cards the person opened: kept open when the page is redrawn

function providerCard(p, rerender) {
  const cap = caps && caps.providers && caps.providers[p.name];
  const meta = (caps && caps.meta && caps.meta[p.name]) || {};
  const needsSecret = Array.isArray(meta.auth_fields) && meta.auth_fields.includes("secret");

  const status = el("div");
  const out = el("div", { "aria-live": "polite" });
  const keyId = uid("key");
  const keyInput = el("input", {
    id: keyId, type: "password", autocomplete: "off", spellcheck: "false", name: "provider-key-" + p.name, "data-testid": "key-input",
    placeholder: p.env_var ? "or set " + p.env_var : "API key",
  });
  const secId = uid("sec");
  const secInput = needsSecret ? el("input", {
    id: secId, type: "password", autocomplete: "off", spellcheck: "false", name: "provider-secret-" + p.name, "data-testid": "secret-input",
    placeholder: meta.key_env_secondary ? "or set " + meta.key_env_secondary : "API secret",
  }) : null;
  const saveBtn = el("button", { class: "btn primary", type: "submit" }, needsSecret ? "Save keys" : "Save key");
  const keyForm = el(
    "form",
    { autocomplete: "off", onsubmit: async (e) => {
      e.preventDefault();
      clear(out);
      const value = keyInput.value;
      const secVal = secInput ? secInput.value : "";
      if (!value && !secVal) return;
      const body = {};
      if (value) body.key = value;
      if (secVal) body.secret = secVal;
      saveBtn.disabled = true;
      try {
        await sendJSON("/api/providers/" + encodeURIComponent(p.name) + "/key", "POST", body);
        keyInput.value = "";
        keyInput.remove();
        if (secInput) { secInput.value = ""; secInput.remove(); }
        await refresh();
        rerender();
      } catch (err) {
        keyInput.value = "";
        if (secInput) secInput.value = "";
        out.append(errorBox(err));
        saveBtn.disabled = false;
      }
    } },
    el("div", { class: "row" },
      field(needsSecret ? "API key ID" : "API key", keyInput, keyId),
      secInput ? field("Secret key", secInput, secId) : null,
      el("div", null, saveBtn)),
  );
  const testOut = el("span", { class: "muted", style: "font-size:12px", "data-testid": "test-key-out" });
  const testBtn = el("button", {
    class: "btn small", type: "button", "data-testid": "test-key-btn",
    onclick: async () => {
      testBtn.disabled = true;
      testOut.textContent = "Testing...";
      try {
        const r = await sendJSON("/api/providers/" + encodeURIComponent(p.name) + "/test", "POST", {});
        testOut.textContent = r.ok ? (r.status + (r.latency_ms ? " (" + r.latency_ms + " ms)" : "")) : "failed";
      } catch (err) {
        testOut.textContent = err.type + ": " + err.message;
      } finally {
        testBtn.disabled = false;
      }
    },
  }, "Test key");
  const forget = el(
    "button",
    { class: "btn small danger", type: "button", "data-testid": "remove-key", onclick: () => confirmAction({
      title: "Remove the " + p.name + " key?", confirmLabel: "Remove key",
      message: "The key is held in memory only and cannot be shown or recovered here. You will have to paste it again to fetch from " + p.name + ".",
      onConfirm: async () => {
        await api("/api/providers/" + encodeURIComponent(p.name) + "/key", { method: "DELETE" });
        await refresh();
        rerender();
      },
    }) },
    "Remove key",
  );
  status.append(
    el("span", { class: "badge " + (p.key_present ? "ok" : "off"), "data-testid": "key-status" }, p.key_present ? "key present" : "no key"),
  );

  // fetch form: asset class + interval + provider-driven symbol search; capability hints come from the server
  const sym = el("input", {
    id: uid("sym"), type: "text", required: true, autocomplete: "off",
    placeholder: meta.ticker_hint || "symbol / series id", "data-testid": "symbol-input",
  });
  const start = el("input", { id: uid("start"), type: "date" });
  const end = el("input", { id: uid("end"), type: "date" });
  if (meta.requires_dates) {
    start.value = isoDaysAgo(365);
    end.value = new Date().toISOString().slice(0, 10);
  }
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
      if (meta.rate_limit_note) hint.append(" ", el("span", { class: "muted" }, meta.rate_limit_note));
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
          " ", el("a", { href: "#/chart?ds=" + encodeURIComponent(r.dataset_id) }, "Open in Chart"),
          " | ", el("a", { href: "#/analyses?ds=" + encodeURIComponent(r.dataset_id) + "&bundle=1" }, "Full Tearsheet"));
        await refresh();
        rerender();
      } catch (err) {
        result.append(errorBox(err));
        if (err.type === "MissingApiKeyError" && !p.key_present) result.append(el("div", { class: "hint muted", "data-testid": "key-hint" }, "Paste your key into the API key field on this card, save it, then fetch again."));
      } finally {
        applyCaps();
      }
    } },
    el("div", { class: "row" }, field("Asset class", acSel, acId), field("Interval", ivSel, ivId)),
    hint,
    el("div", { class: "row", style: "margin-top:8px" },
      field("Symbol", sym, sym.id), field("Start", start, start.id), field("End", end, end.id), el("div", null, fetchBtn)),
    rangeButtons(start, end),
  );
  // A provider without a key starts collapsed: its name and state stay visible, the forms are one key press away.
  const card = el("details", { class: "card provider", "data-provider": p.name, open: !!(p.key_present || fill || openCards.has(p.name)) },
    el("summary", null, el("h2", null, p.name), status),
    p.env_var ? el("p", { class: "muted mono", style: "font-size:12px" }, "env: " + p.env_var + (meta.key_env_secondary ? " + " + meta.key_env_secondary : "") + " | memory only") : null,
    meta.notes ? el("p", { class: "muted", style: "font-size:12px" }, meta.notes + " ", (meta.docs_url && /^https:\/\//.test(meta.docs_url)) ? el("a", { href: meta.docs_url, target: "_blank", rel: "noopener noreferrer" }, "Docs") : null) : null,
    p.key_present ? el("div", { class: "row", style: "align-items:center" }, testBtn, forget, testOut) : el("div", null, (p.status && p.status !== "missing") ? el("p", { class: "muted", style: "font-size:12px;margin-bottom:4px" }, "Status: " + p.status) : null, keyForm),
    el("hr", { style: "border:0;border-top:1px solid var(--line);margin:12px 0" }),
    searchForm,
    searchOut,
    el("div", { style: "height:10px" }),
    fetchForm,
    out,
    result,
  );
  card.addEventListener("toggle", () => { if (card.open) openCards.add(p.name); else openCards.delete(p.name); });
  return card;
}

let batchFlash = null;

function batchFetchCard(rerender) {
  const sorted = [...store.providers].sort((a, b) => (b.key_present ? 1 : 0) - (a.key_present ? 1 : 0));
  const provSel = el("select", { id: "bf-prov" }, sorted.map((p) => el("option", { value: p.name }, p.name + (p.key_present ? " (key set)" : ""))));
  const symsIn = el("input", { id: "bf-syms", type: "text", placeholder: "e.g. AAPL, MSFT, SPY (max 10)", autocomplete: "off" });
  const start = el("input", { id: "bf-start", type: "date", value: isoDaysAgo(365) });
  const end = el("input", { id: "bf-end", type: "date", value: new Date().toISOString().slice(0, 10) });
  const btn = el("button", { class: "btn primary", type: "submit" }, "Batch fetch");
  const out = el("div", { "aria-live": "polite", style: "margin-top:8px" });
  if (batchFlash) out.append(batchFlash);
  const form = el("form", { onsubmit: async (e) => {
    e.preventDefault();
    clear(out);
    batchFlash = null;
    const symbols = symsIn.value.split(",").map((s) => s.trim()).filter(Boolean);
    if (!symbols.length) return;
    btn.disabled = true;
    out.append(el("div", { class: "notice" }, "Fetching " + symbols.length + " symbols..."));
    try {
      const r = await sendJSON("/api/providers/batch-fetch", "POST", {
        provider: provSel.value, symbols, start: start.value || null, end: end.value || null, interval: "1d",
      });
      const list = el("ul", { style: "margin:0;padding-left:18px" });
      for (const it of r.results || []) {
        list.append(it.ok
          ? el("li", null, el("strong", null, it.symbol), ": loaded " + it.rows + " rows ", el("a", { href: "#/chart?ds=" + encodeURIComponent(it.dataset_id) }, "Chart"))
          : el("li", { class: "err" }, el("strong", null, it.symbol), ": " + it.error));
      }
      batchFlash = list;
      await refresh();
      rerender();
    } catch (err) {
      clear(out);
      out.append(errorBox(err));
    } finally {
      btn.disabled = false;
    }
  } },
  el("div", { class: "row" }, field("Provider", provSel, "bf-prov"), field("Symbols (comma-separated)", symsIn, "bf-syms")),
  el("div", { class: "row", style: "margin-top:8px" }, field("Start", start, "bf-start"), field("End", end, "bf-end"), el("div", null, btn)),
  rangeButtons(start, end));
  return el("details", { class: "card", "data-testid": "batch-fetch-card", open: !!batchFlash },
    el("summary", { style: "cursor:pointer;font-weight:600" }, "Multi-symbol batch fetch (pairs, factor models & portfolios)"),
    el("div", { style: "margin-top:10px" }, form, out));
}

function tradingViewCard() {
  const host = el("section", { class: "card", "data-testid": "tv-card", "aria-label": "TradingView integration" });
  const out = el("div", { "aria-live": "polite" });
  const inbox = el("div", { style: "margin-top:10px" });
  async function load() {
    clear(host);
    host.append(el("h2", null, "TradingView Integration (CSV Exports & Alert Webhooks)"));
    let info;
    try {
      info = await getJSON("/api/integrations/tradingview");
    } catch (e) {
      host.append(errorBox(e));
      return;
    }
    host.append(
      el("p", { class: "muted" }, info.official_statement),
      el("ul", { class: "muted", style: "font-size:13px;margin:6px 0 12px 18px" },
        (info.supported_workflows || []).map((w) => el("li", null, w))),
      el("p", { class: "mono muted", style: "font-size:12px" },
        "Webhook POST " + info.webhook_endpoint + " | header: " + info.webhook_header + " | status: " + (info.webhook_enabled ? "enabled" : "disabled")),
    );
    const tokIn = el("input", { id: "tv-tok", type: "password", autocomplete: "off", placeholder: "min 16 chars secret token", "data-testid": "tv-token-input" });
    const setTok = el("form", { class: "row", onsubmit: async (e) => {
      e.preventDefault();
      clear(out);
      try {
        await sendJSON("/api/webhooks/tradingview/token", "POST", { token: tokIn.value });
        tokIn.value = "";
        await load();
      } catch (err) {
        tokIn.value = "";
        out.append(errorBox(err));
      }
    } }, field("Webhook token", tokIn, "tv-tok"), el("button", { class: "btn small primary", type: "submit" }, info.webhook_enabled ? "Rotate token" : "Enable webhook"));
    const disBtn = el("button", { class: "btn small danger", type: "button", onclick: () => confirmAction({
      title: "Disable the webhook?", message: "Alerts sent to this address will be refused until a new token is set.", confirmLabel: "Disable",
      onConfirm: async () => { await api("/api/webhooks/tradingview/token", { method: "DELETE" }); await load(); },
    }) }, "Disable webhook");
    const clrBtn = el("button", { class: "btn small danger", type: "button", onclick: () => confirmAction({
      title: "Clear the alert inbox?", message: "All received alerts are removed. This cannot be undone.", confirmLabel: "Clear",
      onConfirm: async () => { await api("/api/webhooks/tradingview", { method: "DELETE" }); await load(); },
    }) }, "Clear inbox");
    const actions = el("div", { class: "row", style: "align-items:flex-end;gap:8px;flex-wrap:wrap" },
      setTok,
      info.webhook_enabled ? disBtn : null,
      (info.webhook_enabled || info.alert_count > 0) ? clrBtn : null);
    host.append(actions, out, inbox);
    try {
      const wh = await getJSON("/api/webhooks/tradingview?limit=20");
      const alerts = wh.alerts || [];
      if (!alerts.length) {
        inbox.replaceChildren(el("p", { class: "muted", style: "font-size:12px" }, "No alerts received yet. (Alert inbox is strictly isolated from market datasets.)"));
      } else {
        const tb = el("tbody");
        for (const a of alerts) {
          tb.append(el("tr", null,
            el("td", { class: "mono" }, String(a.received_at || "").slice(0, 19)),
            el("td", { class: "mono" }, a.ticker || ""),
            el("td", null, a.action || ""),
            el("td", null, a.price || ""),
            el("td", null, a.message || "")));
        }
        inbox.replaceChildren(el("div", { class: "tablewrap" }, el("table", null,
          el("thead", null, el("tr", null, ["Time", "Ticker", "Action", "Price", "Message"].map((h) => el("th", null, h)))), tb)));
      }
    } catch (e) {
      inbox.replaceChildren(errorBox(e));
    }
  }
  load();
  return host;
}

// What was detected in an upload: column types, and anything that would make later steps fail or mislead.
function uploadSummary({ all, numeric, bad, dated }, warnings) {
  const lines = [el("div", null, "Numeric columns: " + (numeric.join(", ") || "none") + ". Other (dates or text): " + (all.filter((c) => !numeric.includes(c)).join(", ") || "none") + ".")];
  const warn = (t) => lines.push(el("div", { class: "warn" }, t));
  // The server's warnings are authoritative; the client-side detection covers servers that send none.
  if (Array.isArray(warnings)) warnings.forEach(warn);
  else {
    if (!numeric.length) warn(NO_NUMERIC);
    if (!dated) warn("No date or time column was recognised: rows are used in file order.");
    for (const b of bad) warn("Column '" + b.name + "' is read as text because of cells such as " + b.hits.map((h) => "'" + h.value + "' (row " + h.row + ")").join(", ") + "." + (b.separators ? " Remove thousands separators and upload again." : ""));
  }
  const adj = adjNote(numeric, pickPriceColumn(numeric));
  if (adj) warn(adj + " Choose the adjusted column in the Column control.");
  return el("div", { "data-testid": "upload-summary" }, lines);
}

function uploadCard(rerender) {
  const input = el("input", { type: "file", accept: ".csv,.parquet,.xlsx", class: "sr-only", id: "file-input", "data-testid": "file-input", tabindex: "-1", "aria-label": "Choose a data file" });
  const sheet = el("input", { type: "text", id: "sheet-input", placeholder: "Excel sheet name (optional)", autocomplete: "off" });
  const out = el("div", { "aria-live": "polite" });
  const order = el("select", { id: "date-order", "data-testid": "date-order" },
    [["", "Auto"], ["dmy", "Day first"], ["mdy", "Month first"]].map(([v, l]) => el("option", { value: v }, l)));
  const pickOne = (id, choices) => el("select", { id, "data-testid": id }, choices.map(([v, l]) => el("option", { value: v }, l)));
  const delimiter = pickOne("delimiter", [["", "Not set"], ["comma", "Comma ,"], ["semicolon", "Semicolon ;"], ["tab", "Tab"], ["pipe", "Pipe |"]]);
  const decimal = pickOne("decimal", [["", "Not set"], ["point", "Point 1.5"], ["comma", "Comma 1,5"]]);
  const sortRows = el("input", { type: "checkbox", id: "sort-by-date", "data-testid": "sort-by-date" });
  const zone = el(
    "div",
    { class: "dropzone", tabindex: 0, role: "button", "data-testid": "dropzone", "aria-label": "Upload a file: drop a CSV, Parquet or Excel file here, or press Enter to choose" },
    el("strong", null, "Upload a file (incl. TradingView CSV exports)"),
    el("div", { class: "muted" }, "Drop a CSV, Parquet or Excel file here, or click to choose. Parsed locally; TradingView time + OHLCV exports are auto-detected."),
  );
  async function send(file) {
    clear(out);
    const fd = new FormData();
    fd.append("file", file);
    if (sheet.value.trim()) fd.append("sheet", sheet.value.trim());
    if (order.value) fd.append("date_order", order.value);
    if (delimiter.value) fd.append("delimiter", delimiter.value);
    if (decimal.value) fd.append("decimal", decimal.value);
    if (sortRows.checked) fd.append("sort_by_date", "true");
    out.append(el("div", { class: "notice" }, "Uploading " + file.name + "..."));
    try {
      const r = await api("/api/uploads", { method: "POST", body: fd });
      clear(out);
      const prov0 = Array.isArray(r.provenance) ? r.provenance[0] : r.provenance;
      // Warnings are listed separately below, so not repeated here.
      const tr = ((prov0 && prov0.transformations) || []).filter((t) => !(Array.isArray(r.warnings) && t.startsWith("WARNING:")));
      const same = store.datasets.filter((d) => d.id !== r.dataset_id && [].concat(d.provenance)[0]?.sha256 === prov0?.sha256);
      let summary = null;
      try {
        summary = uploadSummary(await datasetInfo(r.dataset_id), r.warnings);
      } catch (_) {}
      flash = el("div", { class: "notice", role: "status", tabindex: "-1", "data-testid": "flash" },
        "Uploaded " + file.name + " as dataset " + r.dataset_id + ". ", provBadge(prov0),
        " ", el("a", { href: "#/chart?ds=" + encodeURIComponent(r.dataset_id) }, "Open in Chart"),
        " | ", el("a", { href: "#/analyses?ds=" + encodeURIComponent(r.dataset_id) + "&bundle=1" }, "Full Tearsheet"),
        el("div", { class: "muted" }, tr.length ? "Transformations applied: " + tr.join("; ") : "No transformations applied."),
        summary,
        same.length ? el("div", { class: "warn", "data-testid": "duplicate-upload" }, "The identical file was already loaded as " + same.map((d) => d.id).join(", ") + ". Delete one if this was not intended.") : null);
      const done = flash;
      await refresh();
      await rerender();
      done.focus();
    } catch (err) {
      clear(out);
      out.append(errorBox(err));
      // A refusal names the option that settles it: point at that control and offer the same file again.
      const fixes = [
        [/date[_ ]order/i, order, "date-order-hint", "Set \"Date order\" above to Day first or Month first, then retry. "],
        [/delimiter/i, delimiter, "delimiter-hint", "Set \"Column separator\" above to the character between the columns, then retry. "],
        [/decimal/i, decimal, "decimal-hint", "Set \"Decimal mark\" above to the way this file writes 1.5, then retry. "],
      ].filter(([re]) => re.test(err.message));
      if (fixes.length) {
        out.append(...fixes.map(([, , id, text]) => el("div", { class: "hint", "data-testid": id }, text)),
          el("button", { class: "btn small", type: "button", "data-testid": "retry-upload", onclick: () => send(file) }, "Retry " + file.name));
        fixes[0][1].focus();
      }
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
    el("div", { style: "height:10px" }), el("div", { class: "row upload-options" }, field("Column separator (CSV)", delimiter, "delimiter"), field("Decimal mark (CSV)", decimal, "decimal"),
      field("Date order", order, "date-order"), field("Sheet (Excel only)", sheet, "sheet-input"),
      el("label", { class: "chk", for: "sort-by-date" }, sortRows, "Sort rows by date, oldest first")),
    el("p", { class: "muted hint" }, "European CSV files often use ; between columns and 1.234,56 for numbers: set both. Date order Auto reads ISO and unambiguous dates; set it for dates like 03/04/2021."), out);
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
    const flags = el("div");
    datasetInfo(d.id).then(({ numeric }) => {
      if (!numeric.length) flags.append(el("span", { class: "badge off", "data-testid": "no-numeric", title: NO_NUMERIC }, "no numeric column"));
      else if (adjNote(numeric, pickPriceColumn(numeric))) flags.append(el("span", { class: "badge off", title: adjNote(numeric, "close") }, "has adjusted close"));
    }).catch(() => {});
    tb.append(el("tr", { "data-dataset": d.id },
      el("td", { "data-label": "Dataset" }, el("strong", null, d.label), el("div", { class: "muted mono", style: "font-size:12px" }, d.id),
        d.first_bar ? el("div", { class: "muted", style: "font-size:12px" }, shortTime(d.first_bar).slice(0, 10) + " to " + shortTime(d.last_bar).slice(0, 10)) : null, flags),
      el("td", { "data-label": "Kind" }, d.kind),
      el("td", { "data-label": "Shape", class: "mono" }, d.rows + " x " + d.cols),
      el("td", { "data-label": "Provenance" }, provBadge(p), el("details", { class: "prov" }, el("summary", null, "details"), p ? provDetail(p) : null)),
      el("td", { "data-label": "Actions" }, el("div", { class: "row" },
        el("button", { class: "btn small", type: "button", onclick: () => { rawHost.hidden = false; viewRaw(rawHost, d, 0); } }, "View raw"),
        el("a", { class: "btn small", href: "#/chart?ds=" + encodeURIComponent(d.id) }, "Chart"),
        el("a", { class: "btn small primary", href: "#/analyses?ds=" + encodeURIComponent(d.id) + "&bundle=1" }, "Tearsheet"),
        el("button", { class: "btn small danger", type: "button", "data-testid": "delete-dataset", onclick: () => confirmAction({
          title: "Delete dataset?",
          message: d.label + " (" + d.id + ") is held in memory only. Deleting it cannot be undone; you would have to fetch or upload it again.",
          onConfirm: async () => {
            await api("/api/datasets/" + encodeURIComponent(d.id), { method: "DELETE" });
            forgetColumns(d.id);
            await refresh(); rerender();
          },
        }) }, "Delete")))));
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
  async function paint() {
    clear(root);
    root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Data"),
      el("p", null, "Data enters only from a provider using your own API key, or from a file you upload. Datasets are held in memory: restarting the server clears them.")),
      store.datasets.length ? el("button", { class: "btn", type: "button", "data-testid": "jump-upload", onclick: () => focusData("upload") }, "Upload a file") : null));
    if (store.error) root.append(errorBox(store.error));
    if (flash) { root.append(flash); flash = null; }
    const ordered = [...store.providers].sort((a, b) => Number(!!b.key_present) - Number(!!a.key_present));
    const grid = el("div", { class: "grid", "data-testid": "providers" });
    for (const p of ordered) grid.append(providerCard(p, paint));
    // The main task first: what is loaded and how to add a file. Providers, batch fetch, watchlists and webhooks follow.
    if (!store.datasets.length) root.append(emptyState());
    const loaded = el("section", { class: "stack", "aria-label": "Loaded datasets" }, el("h3", null, "Datasets"), datasetTable(paint));
    root.append(
      store.datasets.length ? loaded : "",
      uploadCard(paint),
      store.datasets.length ? "" : loaded,
      el("h3", { class: "section-head" }, "Providers (your own API keys)"),
      el("p", { class: "muted", "data-testid": "providers-note" }, ordered.filter((p) => p.key_present).length + " of " + ordered.length + " have a key. Open a provider to add a key or fetch."),
      grid,
      batchFetchCard(paint),
      el("h3", { class: "section-head" }, "Watchlists and integrations"),
      watchlistCard((it) => { pendingFill = it; paint(); }),
      tradingViewCard(),
    );
  }
  await paint();
}
