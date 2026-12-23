import { sendJSON } from "./api.js";
import { el, errorBox, field, uid } from "./ui.js";
import { store } from "./store.js";

// Modal dialog helper (blocks the shell, traps focus, Escape closes, focus returns to the opener).
export function openDialog({ title, body, actions, labelId = "dlg-title" }) {
  const overlay = document.getElementById("overlay");
  const shell = document.getElementById("shell");
  const opener = document.activeElement;
  const modal = el("div", { class: "modal dlg", role: "dialog", "aria-modal": "true", "aria-labelledby": labelId },
    el("h2", { id: labelId }, title), body, actions);
  overlay.replaceChildren(el("div", { class: "modal-backdrop" }, modal));
  shell.setAttribute("inert", "");
  shell.setAttribute("aria-hidden", "true");
  function close() {
    overlay.replaceChildren();
    shell.removeAttribute("inert");
    shell.removeAttribute("aria-hidden");
    if (opener && opener.focus && opener.isConnected) opener.focus();
  }
  modal.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); close(); return; }
    if (e.key !== "Tab") return;
    const f = [...modal.querySelectorAll("input,textarea,button:not(:disabled),select,a[href]")];
    const first = f[0];
    const last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  const first = modal.querySelector("input,textarea,button");
  if (first) first.focus();
  return { close, modal };
}

// Confirmation for destructive actions. onConfirm may throw: the error is shown and the dialog stays open.
export function confirmAction({ title, message, confirmLabel = "Delete", onConfirm }) {
  const yes = el("button", { class: "btn danger", type: "button", "data-testid": "confirm-yes" }, confirmLabel);
  const no = el("button", { class: "btn", type: "button", "data-testid": "confirm-no" }, "Cancel");
  const out = el("div", { "aria-live": "polite" });
  const dlg = openDialog({ title, labelId: "confirm-title", body: el("div", null, el("p", null, message), out), actions: el("div", { class: "row end" }, no, yes) });
  no.addEventListener("click", dlg.close);
  no.focus();
  yes.addEventListener("click", async () => {
    yes.disabled = true;
    try {
      await onConfirm();
      dlg.close();
    } catch (e) {
      out.replaceChildren(errorBox(e));
      yes.disabled = false;
    }
  });
}

// A "Save" control for any analysis / simulation result. kind: analysis | simulation | strategy_test.
export function saveControl({ kind, request, response, name = "", onSaved = null }) {
  const status = el("span", { class: "muted", role: "status", "data-testid": "save-status" });
  const btn = el("button", { class: "btn", type: "button", "data-testid": "save-btn" }, "Save");
  btn.addEventListener("click", () => {
    const tId = uid("save-title");
    const nId = uid("save-notes");
    const titleIn = el("input", { id: tId, type: "text", required: true, maxlength: "200", autocomplete: "off", "data-testid": "save-title" });
    const ds = store.datasets.find((d) => d.id === (request.dataset_id || (request.datasets && request.datasets[0] && request.datasets[0].dataset_id)));
    titleIn.value = [name || request.analysis || request.simulator || (request.preset ? "tearsheet " + request.preset : kind.replace("_", " ")), ds && ds.label, new Date().toISOString().slice(0, 10)].filter(Boolean).join(" - ").slice(0, 200);
    const notes = el("textarea", { id: nId, rows: "4", "data-testid": "save-notes" });
    const err = el("div", { "aria-live": "polite" });
    const cancel = el("button", { class: "btn", type: "button" }, "Cancel");
    const ok = el("button", { class: "btn primary", type: "submit", "data-testid": "save-confirm" }, "Save research");
    const form = el("form", { novalidate: true },
      (kind === "simulation" || kind === "strategy_test") ? el("div", { class: "sim-banner", style: "position:static" }, "Simulation result. It is saved with its watermark and banner and is never loadable as data.") : null,
      el("p", { class: "muted" }, "Saved to this computer only (local file). Raw provider rows are not saved."),
      field("Title", titleIn, tId), el("div", { style: "height:8px" }), field("Notes (optional)", notes, nId), err,
      el("div", { class: "row end", style: "margin-top:12px" }, cancel, ok));
    const dlg = openDialog({ title: "Save this result", body: form, actions: null, labelId: "save-dlg-title" });
    titleIn.focus();
    titleIn.select();
    cancel.addEventListener("click", dlg.close);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const t = titleIn.value.trim();
      if (!t) { err.replaceChildren(errorBox({ type: "ValidationError", message: "a title is required" })); return; }
      ok.disabled = true;
      err.replaceChildren();
      try {
        const body = { kind, title: t, request, response };
        if (notes.value.trim()) body.notes = notes.value.trim();
        const r = await sendJSON("/api/saves", "POST", body);
        dlg.close();
        if (onSaved) onSaved();
        status.replaceChildren("Saved as " + r.save_id + ". ", el("a", { href: "#/saved?id=" + encodeURIComponent(r.save_id) }, "Open in Saved"));
      } catch (e2) {
        err.replaceChildren(errorBox(e2));
        ok.disabled = false;
      }
    });
  });
  return el("div", { class: "row save-row" }, btn, status);
}
