// Command palette (Ctrl/Cmd+K), keyboard shortcut help (?) and "g then letter" page jumps. Pure UI: lists pages, the datasets you
// loaded, analyses and saved items reported by the API; nothing here is data.
import { getJSON } from "./api.js";
import { store } from "./store.js";
import { el } from "./ui.js";
import { openDialog } from "./save.js";

const PAGES = [
  ["data", "Data", "D"], ["chart", "Chart", "C"], ["compare", "Compare", "P"], ["multi", "Layout (multi-chart)", "M"],
  ["analyses", "Analyses", "A"], ["lab", "Simulation Lab", "L"], ["saved", "Saved and reports", "S"], ["about", "About / Provenance", "B"],
];

export const SHORTCUTS = [
  ["Everywhere", [["Ctrl/Cmd + K", "Command palette: jump to pages, datasets, analyses, saved items"], ["?", "This shortcut list"], ["g then d / c / p / m / a / l / s / b", "Go to Data, Chart, Compare, Layout, Analyses, Lab, Saved, About"], ["Esc", "Close a dialog or palette"]]],
  ["Chart (focus the chart)", [["Left / Right", "Move the crosshair one bar (Shift: ten bars)"], ["+ / -", "Zoom in / out"], ["Page Up / Page Down", "Pan"], ["Home / End", "Jump to the first / last bar"], ["0", "Reset the view"]]],
  ["Drawing tools (focus the chart)", [["T", "Trendline"], ["H / V", "Horizontal / vertical line"], ["R", "Rectangle"], ["F", "Fibonacci retracement"], ["M", "Measure (bars, % and price change)"], ["N", "Text note"], ["S or Esc", "Select tool / cancel"], ["Delete", "Delete the selected drawing"], ["Ctrl/Cmd + Z, Shift + Z", "Undo, redo"], ["G", "Toggle snap to open/high/low/close (Shift while placing = free)"], ["Double-click a note", "Edit its text"]]],
  ["Replay", [["Space", "Play / pause"], [".", "Step one bar"]]],
];

let cache = { analyses: null, saves: null };

function openShortcuts() {
  const body = el("div", { "data-testid": "shortcuts" });
  for (const [grp, rows] of SHORTCUTS) {
    body.append(el("h3", { style: "margin-top:12px" }, grp), el("dl", { class: "kv" }, rows.flatMap(([k, d]) => [el("dt", { class: "mono" }, k), el("dd", { style: "font-family:var(--sans)" }, d)])));
  }
  const close = el("button", { class: "btn primary", type: "button", "data-testid": "shortcuts-close" }, "Close");
  const dlg = openDialog({ title: "Keyboard shortcuts", body, actions: el("div", { class: "row end", style: "margin-top:12px" }, close), labelId: "sc-title" });
  dlg.modal.classList.add("wide");
  close.addEventListener("click", dlg.close);
}

async function items() {
  const out = [];
  for (const [r, label, key] of PAGES) out.push({ group: "Page", label, hint: "g " + key.toLowerCase(), run: () => { location.hash = "#/" + r; } });
  for (const d of store.datasets) {
    out.push({ group: "Dataset", label: "Chart: " + d.label, hint: d.id, run: () => { location.hash = "#/chart?ds=" + encodeURIComponent(d.id); } });
    out.push({ group: "Dataset", label: "Full Tearsheet: " + d.label, hint: "bundle", run: () => { location.hash = "#/analyses?ds=" + encodeURIComponent(d.id) + "&bundle=1"; } });
    out.push({ group: "Dataset", label: "Replay: " + d.label, hint: d.id, run: () => { location.hash = "#/chart?ds=" + encodeURIComponent(d.id) + "&replay=1"; } });
  }
  try { cache.analyses = cache.analyses || (await getJSON("/api/analyses")); } catch (_) { cache.analyses = cache.analyses || []; }
  const dsSuffix = store.activeDatasetId ? "&ds=" + encodeURIComponent(store.activeDatasetId) : "";
  for (const a of cache.analyses) out.push({ group: "Analysis", label: a.title, hint: a.id, run: () => { location.hash = "#/analyses?a=" + encodeURIComponent(a.id) + dsSuffix; } });
  try { cache.saves = await getJSON("/api/saves"); } catch (_) { cache.saves = []; }
  for (const s of cache.saves) out.push({ group: "Saved", label: s.title || s.save_id, hint: s.kind, run: () => { location.hash = "#/saved?id=" + encodeURIComponent(s.save_id); } });
  out.push({ group: "Action", label: "Toggle light / dark theme", hint: "", run: () => document.getElementById("theme-toggle").click() });
  out.push({ group: "Action", label: "Show keyboard shortcuts", hint: "?", run: () => setTimeout(openShortcuts, 0) });
  return out;
}

export async function openPalette() {
  const overlay = document.getElementById("overlay");
  if (overlay && overlay.childElementCount) return; // another dialog (e.g. the Simulation Lab notice) is open
  const all = await items();
  const input = el("input", { type: "text", role: "combobox", "aria-expanded": "true", "aria-controls": "pal-list", "aria-autocomplete": "list", autocomplete: "off", spellcheck: "false", placeholder: "Type a page, dataset, analysis or saved item", "data-testid": "palette-input", id: "pal-input" });
  const list = el("ul", { role: "listbox", id: "pal-list", class: "pal-list", "data-testid": "palette-list", "aria-label": "Results" });
  const count = el("div", { class: "hint muted", "data-testid": "palette-count", role: "status" });
  let shown = [];
  let at = 0;
  function paint() {
    const q = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const hits = all.filter((it) => q.every((w) => (it.group + " " + it.label + " " + it.hint).toLowerCase().includes(w)));
    shown = hits.slice(0, 14);
    at = Math.min(at, Math.max(0, shown.length - 1));
    list.replaceChildren();
    shown.forEach((it, k) => {
      const li = el("li", { role: "option", id: "pal-" + k, "aria-selected": String(k === at), class: "pal-item", "data-testid": "palette-item" },
        el("span", { class: "pal-grp" }, it.group), el("span", { class: "pal-lbl" }, it.label), el("span", { class: "pal-hint mono" }, it.hint));
      li.addEventListener("mousemove", () => { at = k; mark(); });
      li.addEventListener("click", () => run(k));
      list.append(li);
    });
    count.textContent = hits.length > shown.length ? "Showing " + shown.length + " of " + hits.length + " results; type to narrow." : "";
    if (!shown.length) list.append(el("li", { class: "pal-empty muted", "data-testid": "palette-empty" }, "No match."));
    input.setAttribute("aria-activedescendant", shown.length ? "pal-" + at : "");
  }
  function mark() {
    [...list.children].forEach((li, k) => li.setAttribute("aria-selected", String(k === at)));
    input.setAttribute("aria-activedescendant", "pal-" + at);
    list.children[at] && list.children[at].scrollIntoView({ block: "nearest" });
  }
  let dlg;
  function run(k) {
    const it = shown[k];
    if (!it) return;
    dlg.close();
    it.run();
  }
  input.addEventListener("input", () => { at = 0; paint(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); at = Math.min(shown.length - 1, at + 1); mark(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); at = Math.max(0, at - 1); mark(); }
    else if (e.key === "Enter") { e.preventDefault(); run(at); }
  });
  dlg = openDialog({ title: "Command palette", body: el("div", null, input, list, count), actions: null, labelId: "pal-title" });
  dlg.modal.classList.add("pal");
  paint();
  input.focus();
}

export function initPalette() {
  let chord = 0;
  document.addEventListener("keydown", (e) => {
    const typing = e.target && e.target.closest && e.target.closest("input,textarea,select,[contenteditable]");
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === "k" || e.key === "K")) { e.preventDefault(); openPalette(); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    const ov = document.getElementById("overlay");
    if (ov && ov.childElementCount) return;
    if (e.key === "?") { e.preventDefault(); openShortcuts(); return; }
    if (chord && Date.now() - chord < 1200) {
      const hit = PAGES.find((p) => p[2].toLowerCase() === e.key.toLowerCase());
      chord = 0;
      if (hit) { e.preventDefault(); location.hash = "#/" + hit[0]; }
      return;
    }
    chord = e.key === "g" && !e.target.closest(".pc-holder, .dwrap") ? Date.now() : 0;
  });
  document.getElementById("palette-btn")?.addEventListener("click", openPalette);
  document.getElementById("help-btn")?.addEventListener("click", openShortcuts);
}
