// Research report builder UI: choose saved items -> one combined report (table of contents, provenance and watermarks per section).
import { api, getJSON, sendJSON } from "./api.js";
import { el, clear, errorBox, field, uid, provenanceBlock } from "./ui.js";
import { renderResult } from "./results.js";
import { renderStrategy } from "./strategy.js";
import { openDialog } from "./save.js";

const SIM_MARK = "SIMULATION - not market data";
const REAL_MARK = "SIMULATED ON REAL DATA - no real orders";

function marks(sec) {
  const m = [sec.watermark || SIM_MARK];
  const prov = [].concat(sec.provenance || []);
  const real = !!sec.watermark_secondary || sec.kind === "strategy_test" || prov.some((p) => p && p.kind === "simulation" && p.on_real_data);
  if (real && !m.includes(REAL_MARK)) m.push(REAL_MARK);
  return m;
}

// ---- "Build a report" bar for the Saved list: needs the checkbox column of the table (data-testid=pick-save)
export function buildBar(root) {
  const tId = uid("rpt");
  const title = el("input", { id: tId, type: "text", maxlength: "200", autocomplete: "off", placeholder: "Report title", "data-testid": "report-title", value: "Research report - " + new Date().toISOString().slice(0, 10) });
  const btn = el("button", { class: "btn primary", type: "button", "data-testid": "report-build", disabled: true }, "Build report");
  const out = el("div", { "aria-live": "polite" });
  const count = el("span", { class: "muted", "data-testid": "report-count" }, "Select saved items below.");
  const bar = el("section", { class: "card", "aria-label": "Build a report", "data-testid": "report-bar" },
    el("h2", null, "Research report"),
    el("p", { class: "muted" }, "Tick several saved items, then build ONE document with a table of contents. Simulation sections keep their watermark; no raw provider rows are included."),
    el("div", { class: "row" }, field("Title", title, tId), el("div", { style: "align-self:flex-end" }, btn)), count, out);
  const picked = () => [...root.querySelectorAll("[data-testid=pick-save]:checked")].map((c) => c.value);
  function sync() {
    const n = picked().length;
    btn.disabled = n < 1;
    count.textContent = n ? n + " saved item(s) selected." : "Select saved items below.";
  }
  root.addEventListener("change", (e) => { if (e.target.matches("[data-testid=pick-save]")) sync(); });
  btn.addEventListener("click", async () => {
    clear(out);
    if (!title.value.trim()) { out.append(errorBox({ type: "ValidationError", message: "a report title is required" })); return; }
    btn.disabled = true;
    try {
      const r = await sendJSON("/api/reports", "POST", { title: title.value.trim(), save_ids: picked() });
      location.hash = "#/saved?report=" + encodeURIComponent(r.report_id);
    } catch (e) {
      out.append(errorBox(e));
      sync();
    }
  });
  return bar;
}

function confirmDelete(rp, done) {
  const yes = el("button", { class: "btn danger", type: "button", "data-testid": "confirm-delete-report" }, "Delete permanently");
  const no = el("button", { class: "btn", type: "button" }, "Keep");
  const out = el("div", { "aria-live": "polite" });
  const dlg = openDialog({ title: "Delete report?", labelId: "delrp-title",
    body: el("div", null, el("p", null, "\"" + (rp.title || rp.report_id) + "\" will be removed from this computer (your saved items stay)."), out), actions: el("div", { class: "row end" }, no, yes) });
  no.addEventListener("click", dlg.close);
  yes.addEventListener("click", async () => {
    yes.disabled = true;
    try { await api("/api/reports/" + encodeURIComponent(rp.report_id), { method: "DELETE" }); dlg.close(); done(); } catch (e) { out.append(errorBox(e)); yes.disabled = false; }
  });
}

export async function reportsList(rerender) {
  const wrap = el("section", { "aria-label": "Reports", "data-testid": "reports-section" }, el("h3", { style: "margin-top:24px" }, "Reports"));
  let list;
  try { list = await getJSON("/api/reports"); } catch (e) { wrap.append(errorBox(e)); return wrap; }
  if (!list.length) { wrap.append(el("p", { class: "muted", "data-testid": "reports-empty" }, "No reports yet.")); return wrap; }
  const tb = el("tbody");
  for (const r of list) {
    tb.append(el("tr", { "data-report": r.report_id },
      el("td", { "data-label": "Title" }, el("a", { href: "#/saved?report=" + encodeURIComponent(r.report_id), "data-testid": "open-report" }, r.title)),
      el("td", { "data-label": "Sections", class: "mono" }, String(r.sections)),
      el("td", { "data-label": "Created", class: "mono" }, String(r.created_at || "")),
      el("td", { "data-label": "Kind" }, r.contains_simulation ? el("span", { class: "badge simulation" }, "contains SIMULATION") : el("span", { class: "badge provider" }, "analysis only")),
      el("td", { "data-label": "Actions" }, el("div", { class: "row" },
        el("a", { class: "btn small", href: "#/saved?report=" + encodeURIComponent(r.report_id) }, "Open"),
        el("button", { class: "btn small danger", type: "button", "data-testid": "report-row-delete", onclick: () => confirmDelete(r, rerender) }, "Delete")))));
  }
  wrap.append(el("div", { class: "tablewrap" }, el("table", { class: "stack-sm", "data-testid": "reports-table" },
    el("thead", null, el("tr", null, ["Title", "Sections", "Created", "Kind", "Actions"].map((h) => el("th", { scope: "col" }, h)))), tb)));
  return wrap;
}

export async function openReport(root, id) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Report"))));
  let rp;
  try { rp = await getJSON("/api/reports/" + encodeURIComponent(id)); } catch (e) { root.append(errorBox(e), el("p", null, el("a", { href: "#/saved" }, "Back to Saved"))); return; }
  const view = el("article", { class: "card report-view", "data-testid": "report-view" });
  root.append(el("p", null, el("a", { href: "#/saved" }, "< All saved")), view);
  view.append(el("div", { class: "brandline mono", "data-testid": "report-header" }, rp.header || "AXIOM by kivitas"), el("h2", { style: "font-size:20px" }, rp.title),
    el("p", { class: "muted mono", style: "font-size:12px" }, "id " + rp.report_id + " | created " + rp.created_at + " | " + rp.sections.length + " section(s)"));
  if (rp.contains_simulation) {
    view.append(el("div", { class: "sim-banner", role: "status", "data-testid": "report-banner", style: "position:static" }, SIM_MARK + " / " + REAL_MARK,
      el("small", null, "Sections " + rp.simulation_sections.join(", ") + " are simulation output; each one carries its own watermark.")));
  }
  for (const n of rp.notices || []) view.append(el("div", { class: "notice" }, n));
  if (rp.notes) view.append(el("div", { class: "notice", style: "white-space:pre-wrap" }, rp.notes));
  const toc = el("ol", { class: "toc", "data-testid": "report-toc" });
  view.append(el("h3", { style: "margin-top:16px" }, "Table of contents"), toc);
  for (const s of rp.sections) {
    const target = el("section", { class: "rsec", id: "rsec-" + s.index, "data-testid": "report-section", "data-kind": s.kind, "data-sim": String(!!s.simulation) });
    toc.append(el("li", null, el("button", { class: "linkbtn", type: "button", "data-testid": "toc-link", onclick: () => target.scrollIntoView({ block: "start" }) }, s.title || "(untitled)"),
      " ", el("span", { class: "badge " + (s.simulation ? "simulation" : "provider") }, s.kind + (s.simulation ? " | SIMULATION" : ""))));
    target.append(el("h2", { style: "font-size:17px;margin-top:20px" }, s.index + ". " + (s.title || "(untitled)")),
      el("p", { class: "muted mono", style: "font-size:12px" }, "save " + s.save_id + " | saved " + s.saved_at + (s.code_version ? " | code " + s.code_version : "")));
    if (s.simulation) {
      target.append(el("div", { class: "sim-banner", "data-testid": "section-banner", style: "position:static" }, s.banner || SIM_MARK,
        el("small", null, "Simulation output. Not provider or uploaded data.")));
    }
    if (s.notes) target.append(el("div", { class: "notice", style: "white-space:pre-wrap" }, s.notes));
    for (const n of s.notices || []) target.append(el("div", { class: "notice" }, n));
    const body = el("div");
    target.append(body);
    try {
      if (s.kind === "strategy_test") renderStrategy(body, s.result || {}, { watermark: marks(s) });
      else renderResult(body, s.result || {}, { watermark: s.simulation ? marks(s) : null });
    } catch (e) { body.append(errorBox(e)); }
    target.append(provenanceBlock(s.provenance || [], { open: false }));
    if (s.simulation) target.append(el("div", { class: "sim-banner", style: "position:static" }, s.banner || SIM_MARK));
    view.append(target);
  }
  const base = "/api/reports/" + encodeURIComponent(rp.report_id) + "/export?format=";
  const del = el("button", { class: "btn danger", type: "button", "data-testid": "delete-report" }, "Delete");
  del.addEventListener("click", () => confirmDelete(rp, () => { location.hash = "#/saved"; }));
  view.append(el("div", { class: "row", style: "margin-top:16px" }, el("strong", null, "Export:"),
    ["html", "md", "json"].map((f) => el("a", { class: "btn small", href: base + f, download: "", "data-export": f }, f.toUpperCase())), el("div", { class: "spacer" }), del));
}
