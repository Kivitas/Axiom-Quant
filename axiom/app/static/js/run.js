// Long-run feedback: elapsed time, a slow-tool hint and Cancel.
import { el, clear, announce } from "./ui.js";

export async function runWithProgress(out, button, what, hint, fn) {
  const ctl = new AbortController();
  const t0 = Date.now();
  const clock = el("span", { class: "mono", "data-testid": "elapsed" }, "0 s");
  const cancel = el("button", { class: "btn small", type: "button", "data-testid": "cancel-run", onclick: () => ctl.abort() }, "Cancel");
  clear(out);
  out.append(el("div", { class: "notice progress", "data-testid": "progress" },
    el("span", { class: "spin", "aria-hidden": "true" }), el("span", null, "Running " + what + "... "), clock, cancel,
    hint ? el("div", { class: "hint muted" }, hint) : null));
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  announce("Running " + what);
  const timer = setInterval(() => { clock.textContent = Math.round((Date.now() - t0) / 1000) + " s"; }, 500);
  try {
    const r = await fn(ctl.signal);
    announce(what + " finished");
    return r;
  } catch (e) {
    announce(what + " did not complete");
    throw e;
  } finally {
    clearInterval(timer);
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}
