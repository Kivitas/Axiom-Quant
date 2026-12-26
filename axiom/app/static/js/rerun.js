// "Run again" for a saved result: the server repeats the saved request and compares. The wording follows one rule: only an identical
// result on the same data is called a reproduction, and a run on other data never is.
import { sendJSON } from "./api.js";
import { store } from "./store.js";
import { el, clear, errorBox, errorHint, field, uid, dsLabel, focusResult } from "./ui.js";
import { runWithProgress } from "./run.js";

const MAX_ROWS = 50;

function usesData(sv) {
  const r = sv.request || {};
  return !!(r.dataset_id || r.dataset_ids || r.datasets);
}

// -> [title, explanation, tone]
export function verdict(cmp, withData = true) {
  const n = cmp.n_differences || 0;
  const partly = cmp.n_not_compared ? " Raw data that the save did not keep could not be compared." : "";
  const values = n + (n === 1 ? " value differs" : " values differ");
  if (withData && cmp.dataset_checked === false)
    return ["Data not checked: this is not counted as a reproduction",
      "The save records no hash of its table, so it is not known whether this is the same data. " + (cmp.identical ? "The numbers came out the same." : values + "."), "bad"];
  if (withData && cmp.dataset_match !== true)
    return ["Run on different data: this is not a reproduction",
      cmp.identical ? "The numbers came out the same, but the dataset is not the one this result was saved from."
        : "The dataset is not the one this result was saved from, so " + (n ? values + ", and " : "") + "the comparison says nothing about whether the saved result can be repeated.", "bad"];
  if (cmp.identical)
    return cmp.code_match ? ["Reproduced", (withData ? "Same data, same code version" : "Same settings, same code version") + ", identical results." + partly, "good"]
      : ["Reproduced with a different code version", (withData ? "Same data" : "Same settings") + " and identical results, although the code has changed since the save." + partly, "good"];
  return ["Not reproduced: the results differ", (withData ? "The data is the same, but " : "The settings are the same, but ") + values
    + (cmp.code_match ? " even though the code version is the same." : ". The code version also differs, which may be the reason."), "bad"];
}

function check(label, ok, yes, no) {
  return el("tr", null, el("th", { scope: "row" }, label), el("td", { class: ok ? "ok" : "bad" }, ok ? yes : no));
}

// Full precision: two numbers that differ in the 12th digit must not look the same.
const show = (v) => (v === undefined ? "(absent)" : v === null ? "NA" : typeof v === "object" ? JSON.stringify(v) : String(v));

export function comparisonPanel(cmp, withData = true) {
  const [title, text, tone] = verdict(cmp, withData);
  const n = cmp.n_differences || 0;
  const diffs = cmp.differences || [];
  const panel = el("div", { class: "comparison " + tone, "data-testid": "comparison" },
    el("h3", { class: "verdict", "data-testid": "rerun-verdict" }, title), el("p", null, text),
    el("table", { class: "checks" }, el("tbody", null,
      withData ? check("Dataset", cmp.dataset_match === true, "Same (hash matches the save)", cmp.dataset_checked === false ? "Not checked (the save has no table hash)" : "Different (hash does not match the save)") : null,
      check("Code version", !!cmp.code_match, "Same", "Different"),
      check("Results", !!cmp.identical, cmp.n_not_compared ? "Identical in everything the save kept; " + cmp.n_not_compared + " raw item(s) not compared" : "Identical", n + " difference(s)"))));
  const notes = (cmp.notes || []).filter((x) => typeof x === "string");
  if (notes.length) panel.append(el("ul", { class: "hint muted", "data-testid": "rerun-notes" }, notes.map((x) => el("li", null, x))));
  if (diffs.length) {
    const shown = diffs.slice(0, MAX_ROWS);
    panel.append(el("details", { open: tone === "bad" && cmp.dataset_match !== false }, el("summary", null, "Differences (" + (shown.length < n ? "first " + shown.length + " of " + n : n) + ")"),
      el("div", { class: "tablewrap", tabindex: 0, role: "region", "aria-label": "Differences" }, el("table", { class: "stack-sm", "data-testid": "differences" },
        el("thead", null, el("tr", null, ["Where", "Saved", "Now"].map((h) => el("th", { scope: "col" }, h)))),
        el("tbody", null, shown.map((d) => el("tr", null, el("td", { class: "mono", "data-label": "Where" }, String(d.path)), el("td", { class: "mono", "data-label": "Saved" }, show(d.saved)), el("td", { class: "mono", "data-label": "Now" }, show(d.now)))))))));
  }
  return panel;
}

// renderBody(host, response) draws the new response the way the saved one is drawn.
export function rerunSection(sv, renderBody) {
  const withData = usesData(sv);
  const replaceable = !!(sv.request && sv.request.dataset_id); // a comparison of several datasets has no single one to replace
  const out = el("div", { "data-testid": "rerun-output" });
  const btn = el("button", { class: "btn primary", type: "button", "data-testid": "rerun" }, "Run again");
  const id = uid("rerun-ds");
  const sel = replaceable ? el("select", { id, "data-testid": "rerun-dataset" }, el("option", { value: "" }, "The saved dataset (found by its hash)"),
    store.datasets.map((d) => el("option", { value: d.id }, dsLabel(d)))) : null;
  btn.addEventListener("click", async () => {
    const body = sel && sel.value ? { dataset_id: sel.value } : {};
    try {
      const r = await runWithProgress(out, btn, "the saved request again", "", (signal, job) =>
        sendJSON("/api/saves/" + encodeURIComponent(sv.save_id) + "/rerun", "POST", body, signal, job));
      clear(out);
      const cmp = r.comparison || {};
      const panel = comparisonPanel(cmp, withData);
      const fresh = el("details", { class: "section fresh", "data-testid": "rerun-result", open: !cmp.identical }, el("summary", null, "New result (computed now)"));
      out.append(panel, fresh);
      renderBody(fresh, r.response || {});
      focusResult(panel.querySelector("h3"), btn);
    } catch (e) {
      clear(out);
      out.append(errorBox(e), errorHint(e) || "");
      if (e.type === "DatasetMissing") {
        out.append(el("p", { class: "hint", "data-testid": "rerun-missing" }, "Load the same file or series again on the ", el("a", { href: "#/data" }, "Data page"),
          ", then press Run again. " + (replaceable ? "You can also pick another loaded dataset above, but a run on other data is not a reproduction." : "")));
      } else if (e.status === 404 || e.status === 405) out.append(el("p", { class: "hint" }, "This server may not support running saved results again."));
    }
  });
  return el("section", { class: "rerun", "aria-label": "Run again" },
    el("div", { class: "row" }, sel ? field("Data to use", sel, id) : null, btn),
    el("p", { class: "hint muted" }, "Repeats the saved request and compares the outcome with this save. The save itself is not changed."), out);
}
