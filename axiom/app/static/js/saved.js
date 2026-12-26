import { api, getJSON } from "./api.js";
import { el, append, clear, errorBox, provenanceBlock, shortTime, sectionIndex } from "./ui.js";
import { renderResult } from "./results.js";
import { renderStrategy } from "./strategy.js";
import { openDialog } from "./save.js";
import { rerunSection } from "./rerun.js";
import { buildBar, reportsList, openReport } from "./reports.js";

export const SIM_MARK = "SIMULATION - not market data";
export const REAL_MARK = "SIMULATED ON REAL DATA - no real orders";
const KIND = { analysis: "Analysis", simulation: "Simulation", strategy_test: "Strategy test", research_bundle: "Research bundle" };
const isSim = (k) => k === "simulation" || k === "strategy_test";

function kindBadge(kind, watermark) {
  const sim = isSim(kind) || !!watermark;
  return el("span", { class: "badge " + (sim ? "simulation" : "provider"), "data-kind": kind },
    (KIND[kind] || kind) + (sim ? " | SIMULATION" : ""));
}

function params() {
  const q = location.hash.split("?")[1] || "";
  return new URLSearchParams(q);
}

export function marksFor(save) {
  const resp = save.response || {};
  const prov = [].concat(save.provenance || resp.provenance || []);
  const real = save.kind === "strategy_test" || prov.some((p) => p && p.kind === "simulation" && p.on_real_data);
  const marks = [];
  const base = save.watermark || resp.watermark || SIM_MARK;
  marks.push(base);
  if (real && base !== REAL_MARK) marks.push(REAL_MARK);
  return marks;
}

// One saved or repeated response, drawn by kind. `save` needs kind and response (and any stored watermark / provenance).
function renderSaved(body, save) {
  const resp = save.response || {};
  const sim = isSim(save.kind) || !!save.watermark;
  if (save.kind === "strategy_test") renderStrategy(body, resp.result || {}, { watermark: marksFor(save) });
  else if (save.kind === "research_bundle" && Array.isArray(resp.sections)) {
    const jump = [];
    for (const sec of resp.sections) {
      const det = el("details", { class: "card section", open: sec.status === "ok" },
        el("summary", null, (sec.title || sec.id || sec.analysis_id || "section") + " (" + (sec.status || "unknown") + ")"));
      if (sec.status === "ok" && sec.result) renderResult(det, sec.result, { watermark: (sim || sec.watermark || sec.result.watermark) ? marksFor(save) : null });
      else if (sec.reason) det.append(el("p", { class: "muted", style: "margin:6px 0" }, String(sec.reason)));
      body.append(det);
      jump.push([sec.title || sec.id || sec.analysis_id || "section", det]);
    }
    const nav = sectionIndex(jump);
    if (nav) body.prepend(nav);
  } else renderResult(body, resp.result || {}, { watermark: sim ? marksFor(save) : null });
}

async function openSave(root, id, ctx) {
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Saved research"))));
  let sv;
  try {
    sv = await getJSON("/api/saves/" + encodeURIComponent(id));
  } catch (e) {
    root.append(errorBox(e), el("p", null, el("a", { href: "#/saved" }, "Back to Saved")));
    return;
  }
  const sim = isSim(sv.kind) || !!sv.watermark;
  const resp = sv.response || {};
  const view = el("article", { class: "card saved-view", "data-testid": "saved-view", "data-kind": sv.kind, "aria-label": "Saved result" });
  root.append(el("p", null, el("a", { href: "#/saved" }, "< All saved")), view);
  if (sim) {
    view.append(el("div", { class: "sim-banner", role: "status", "data-testid": "saved-banner", style: "position:static" },
      sv.banner || resp.banner || (sv.kind === "strategy_test" ? REAL_MARK : SIM_MARK),
      el("small", null, "Saved simulation output. Read-only. Not provider or uploaded data and cannot be loaded as a dataset.")));
  }
  append(view, [
    el("div", { class: "brandline mono" }, "AXIOM by kivitas"),
    el("div", { class: "row", style: "justify-content:space-between" }, el("h2", { style: "font-size:18px" }, sv.title || "(untitled)"), kindBadge(sv.kind, sv.watermark)),
    el("p", { class: "muted mono", style: "font-size:12px" }, "id " + sv.save_id + " | saved " + shortTime(sv.saved_at) + (sv.code_version ? " | code " + sv.code_version : "")),
    sv.notes ? el("div", { class: "notice", "data-testid": "saved-notes", style: "white-space:pre-wrap" }, sv.notes) : null,
  ]);
  const notices = Array.isArray(sv.notices) && sv.notices.length ? sv.notices : (sv.provider_notice || sv.notice ? [sv.provider_notice || sv.notice] : []);
  for (const n of notices) view.append(el("div", { class: "notice" }, n));
  view.append(rerunSection(sv, (host, response) => {
    if (sim) host.append(el("div", { class: "sim-banner static" }, response.banner || (sv.kind === "strategy_test" ? REAL_MARK : SIM_MARK)));
    renderSaved(host, { kind: sv.kind, watermark: response.watermark || sv.watermark, response });
    host.append(provenanceBlock(response.provenance, { open: false }));
  }));
  const body = el("div", { "data-testid": "saved-result", style: "margin-top:12px" }, el("h3", null, "Saved result"));
  view.append(body);
  try {
    renderSaved(body, sv);
  } catch (e) {
    body.append(errorBox(e));
  }
  const prov = sv.provenance || resp.provenance;
  if (prov) view.append(provenanceBlock(prov));

  const base = "/api/saves/" + encodeURIComponent(sv.save_id) + "/export?format=";
  const del = el("button", { class: "btn danger", type: "button", "data-testid": "delete-save" }, "Delete");
  del.addEventListener("click", () => confirmDelete(sv, () => { location.hash = "#/saved"; }));
  view.append(el("div", { class: "row", style: "margin-top:16px" },
    el("strong", null, "Export:"),
    ["json", "md", "html"].map((f) => el("a", { class: "btn small", href: base + f, download: "", "data-export": f }, f.toUpperCase())),
    el("div", { class: "spacer" }), del));
}

function confirmDelete(sv, done) {
  const yes = el("button", { class: "btn danger", type: "button", "data-testid": "confirm-delete" }, "Delete permanently");
  const no = el("button", { class: "btn", type: "button" }, "Keep");
  const out = el("div", { "aria-live": "polite" });
  const dlg = openDialog({
    title: "Delete saved research?", labelId: "del-title",
    body: el("div", null, el("p", null, "\"" + (sv.title || sv.save_id) + "\" will be removed from this computer."), out),
    actions: el("div", { class: "row end" }, no, yes),
  });
  no.addEventListener("click", dlg.close);
  yes.addEventListener("click", async () => {
    yes.disabled = true;
    try {
      await api("/api/saves/" + encodeURIComponent(sv.save_id), { method: "DELETE" });
      dlg.close();
      done();
    } catch (e) {
      out.replaceChildren(errorBox(e));
      yes.disabled = false;
    }
  });
}

export async function render(root, ctx) {
  const id = params().get("id");
  if (id) return openSave(root, id, ctx);
  const rid = params().get("report");
  if (rid) return openReport(root, rid);
  clear(root);
  root.append(el("div", { class: "page-head" }, el("div", null, el("h1", null, "Saved research"),
    el("p", null, "Results you saved on this computer. Provider rows are not stored; simulations stay marked."))));
  let list;
  try {
    list = await getJSON("/api/saves");
  } catch (e) {
    root.append(errorBox(e));
    return;
  }
  if (!list.length) {
    root.append(el("div", { class: "empty", "data-testid": "saved-empty" }, el("h2", null, "Nothing saved yet"),
      el("p", null, "Use Save on an analysis or simulation result to keep it here.")));
    root.append(await reportsList(() => render(root, ctx)));
    return;
  }
  const tb = el("tbody");
  for (const it of list) {
    tb.append(el("tr", { "data-save": it.save_id, "data-kind": it.kind },
      el("td", { "data-label": "Pick" }, el("input", { type: "checkbox", value: it.save_id, "data-testid": "pick-save", "aria-label": "Select " + (it.title || it.save_id) + " for a report" })),
      el("td", { "data-label": "Title" }, el("a", { href: "#/saved?id=" + encodeURIComponent(it.save_id), "data-testid": "open-save" }, it.title || "(untitled)")),
      el("td", { "data-label": "Kind" }, kindBadge(it.kind, it.watermark)),
      el("td", { "data-label": "Saved", class: "mono" }, shortTime(it.saved_at)),
      el("td", { "data-label": "Actions" }, el("div", { class: "row" },
        el("a", { class: "btn small", href: "#/saved?id=" + encodeURIComponent(it.save_id) }, "Open"),
        el("button", { class: "btn small danger", type: "button", "data-testid": "row-delete", onclick: () => confirmDelete(it, () => render(root, ctx)) }, "Delete")))));
  }
  root.append(el("div", { class: "tablewrap" }, el("table", { class: "stack-sm", "data-testid": "saved-table" },
    el("thead", null, el("tr", null, ["", "Title", "Kind", "Saved", "Actions"].map((h) => el("th", { scope: "col" }, h)))), tb)));
  root.children[0].after(buildBar(root));
  root.append(await reportsList(() => render(root, ctx)));
}
