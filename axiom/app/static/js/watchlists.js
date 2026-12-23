// Watchlists: named lists of provider + symbol + asset class. Local files only; a list never contains prices or any market data.
// Clicking an item fills the fetch form of that provider (no request is made until you press Fetch).
import { api, getJSON, sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, field, uid } from "./ui.js";
import { confirmAction } from "./save.js";

const CLASSES = ["stock", "etf", "index", "crypto", "fx", "commodity", "macro"];

export function watchlistCard(onFill) {
  const host = el("section", { class: "card", "aria-label": "Watchlists", "data-testid": "watchlists" });
  const err = el("div", { "aria-live": "polite" });
  let lists = [];

  async function reload() {
    try {
      lists = (await getJSON("/api/watchlists")).watchlists || [];
      clear(err);
    } catch (e) {
      lists = [];
      err.replaceChildren(errorBox(e));
    }
    paint();
  }
  async function save(wl, patch) {
    try {
      await sendJSON("/api/watchlists/" + encodeURIComponent(wl.id), "PUT", patch);
      await reload();
    } catch (e) {
      err.replaceChildren(errorBox(e));
    }
  }

  function listView(wl) {
    const tb = el("tbody");
    for (const it of wl.items) {
      const baseLbl = it.provider + ":" + it.symbol;
      const existing = store.datasets.find((d) => d.label === baseLbl || (d.label && d.label.startsWith(baseLbl + " (")));
      const fetchNow = el("button", {
        class: "btn small primary",
        type: "button",
        "data-testid": "wl-fetch",
        title: "Fetch 1Y daily bars for " + it.symbol + " from " + it.provider,
        onclick: async () => {
          clear(err);
          const end = new Date().toISOString().slice(0, 10);
          const st = new Date(Date.now() - 365 * 86400000).toISOString().slice(0, 10);
          const body = { symbol: it.symbol, interval: "1d", start: st, end };
          if (it.asset_class) body.asset_class = it.asset_class;
          try {
            const r = await sendJSON("/api/providers/" + encodeURIComponent(it.provider) + "/fetch", "POST", body);
            location.hash = "#/chart?ds=" + encodeURIComponent(r.dataset_id);
          } catch (e) {
            err.replaceChildren(errorBox(e));
          }
        },
      }, "Fetch");
      tb.append(el("tr", { "data-item": it.provider + ":" + it.symbol },
        el("td", { "data-label": "Symbol" }, el("button", { class: "btn small", type: "button", "data-testid": "wl-item", title: "Fill the " + it.provider + " fetch form with " + it.symbol,
          onclick: () => onFill(it) }, it.symbol)),
        el("td", { "data-label": "Provider", class: "mono" }, it.provider),
        el("td", { "data-label": "Class" }, it.asset_class || ""),
        el("td", { "data-label": "Actions" }, el("div", { class: "row" },
          fetchNow,
          existing ? el("a", { class: "btn small", href: "#/chart?ds=" + encodeURIComponent(existing.id) }, "Open") : null,
          el("button", { class: "btn small danger", type: "button", "data-testid": "wl-remove", "aria-label": "Remove " + it.symbol,
            onclick: () => save(wl, { items: wl.items.filter((x) => x !== it) }) }, "Remove")))));
    }
    const prov = el("select", { id: uid("wlp"), "aria-label": "Provider", "data-testid": "wl-provider" }, store.providers.map((p) => el("option", { value: p.name }, p.name)));
    const sym = el("input", { id: uid("wls"), type: "text", placeholder: "symbol", maxlength: "64", autocomplete: "off", "aria-label": "Symbol", "data-testid": "wl-symbol" });
    const cls = el("select", { id: uid("wlc"), "aria-label": "Asset class", "data-testid": "wl-class" }, el("option", { value: "" }, "(class)"), CLASSES.map((c) => el("option", { value: c }, c)));
    const add = el("button", { class: "btn small primary", type: "submit", "data-testid": "wl-add" }, "Add");
    const e2 = el("div", { "aria-live": "polite" });
    return el("article", { class: "wl", "data-testid": "watchlist", "data-wl": wl.id },
      el("div", { class: "row", style: "justify-content:space-between" }, el("h3", null, wl.name),
        el("button", { class: "btn small danger", type: "button", "data-testid": "wl-delete", onclick: () => confirmAction({
          title: "Delete watchlist?", message: wl.name + " and its " + wl.items.length + " symbol(s) will be removed from this computer.",
          onConfirm: async () => { await api("/api/watchlists/" + encodeURIComponent(wl.id), { method: "DELETE" }); await reload(); },
        }) }, "Delete list")),
      wl.items.length ? el("div", { class: "tablewrap" }, el("table", { class: "stack-sm" }, el("tbody", null, tb))) : el("p", { class: "muted" }, "Empty list."),
      el("form", { class: "row", style: "margin-top:8px", onsubmit: async (e) => {
        e.preventDefault();
        clear(e2);
        if (!sym.value.trim()) return;
        const item = { provider: prov.value, symbol: sym.value.trim() };
        if (cls.value) item.asset_class = cls.value;
        try {
          await sendJSON("/api/watchlists/" + encodeURIComponent(wl.id), "PUT", { items: [...wl.items, item] });
          await reload();
        } catch (er) { e2.append(errorBox(er)); }
      } }, prov, sym, cls, add), e2);
  }

  function paint() {
    clear(host);
    const name = el("input", { id: uid("wln"), type: "text", maxlength: "60", placeholder: "New watchlist name", autocomplete: "off", "data-testid": "wl-name", "aria-label": "Watchlist name" });
    const create = el("button", { class: "btn", type: "submit", "data-testid": "wl-create" }, "Create list");
    host.append(el("div", { class: "row", style: "justify-content:space-between" }, el("h2", null, "Watchlists"),
      el("span", { class: "muted", style: "font-size:12px" }, "Symbols only: lists never hold prices. Click a symbol to fill the fetch form.")),
    err,
    el("form", { class: "row", style: "margin-top:8px", onsubmit: async (e) => {
      e.preventDefault();
      if (!name.value.trim()) return;
      try {
        await sendJSON("/api/watchlists", "POST", { name: name.value.trim(), items: [] });
        await reload();
      } catch (er) { err.replaceChildren(errorBox(er)); }
    } }, name, create));
    if (!lists.length) host.append(el("p", { class: "muted", "data-testid": "wl-empty" }, "No watchlists yet."));
    for (const wl of lists) host.append(listView(wl));
  }
  paint();
  reload();
  return host;
}
