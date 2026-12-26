// Long-run feedback: elapsed time, a slow-tool hint and a Cancel that asks the server to stop the computation.
import { el, clear, announce } from "./ui.js";
import { api, ApiError } from "./api.js";
import { warningCount } from "./results.js";

const RETRY_MS = 500; // a cancel sent just before the server registered the run, or as it finishes, is asked again
const TRIES = 4;
const REPLY_MS = 10000; // longest wait for the answer to the cancel request
const END_MS = 3000; // after a confirmed cancel, longest wait for the run request itself to end

const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

export function newJobId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

// -> { ok: true } only when the server says it stopped the run; otherwise { ok: false, why }.
async function askCancel(job, finished) {
  for (let i = 0; i < TRIES && !finished(); i++) {
    if (i) await sleep(RETRY_MS);
    if (finished()) break;
    try {
      const r = await api("/api/jobs/" + encodeURIComponent(job), { method: "DELETE", signal: AbortSignal.timeout(REPLY_MS) });
      if (r && r.cancelled === true) return { ok: true };
    } catch (e) {
      return { ok: false, why: e.status ? "the server refused the cancel request (" + e.type + ")" : "the server did not answer the cancel request" };
    }
  }
  return { ok: false, why: "the server reports that it could not cancel this run" };
}

// fn(signal, job) sends the request; `job` goes in its X-Axiom-Job header (see sendJSON).
export async function runWithProgress(out, button, what, hint, fn) {
  const ctl = new AbortController();
  const job = newJobId();
  const t0 = Date.now();
  let finished = false;
  let verdict = null; // error to show when this page stops waiting by itself
  const clock = el("span", { class: "mono", "data-testid": "elapsed" }, "0 s");
  const state = el("span", null, "Running " + what + "... ");
  const cancel = el("button", { class: "btn small", type: "button", "data-testid": "cancel-run" }, "Cancel");
  let asked = false;
  cancel.addEventListener("click", async () => {
    if (asked) return;
    asked = true;
    cancel.setAttribute("aria-disabled", "true"); // stays focusable, so keyboard focus is not lost
    cancel.textContent = "Cancelling...";
    announce("Asking the server to cancel " + what);
    const r = await askCancel(job, () => finished);
    if (finished) return;
    if (r.ok) {
      state.textContent = "The server is stopping " + what + "... ";
      const until = Date.now() + END_MS;
      while (!finished && Date.now() < until) await sleep(50);
      verdict = new ApiError(0, "Cancelled", "the server confirmed that it stopped this run");
    } else {
      verdict = new ApiError(0, "NotCancelled", r.why + ". It may still be computing, or may have just finished. This page has stopped waiting for the result.");
    }
    if (!finished) ctl.abort();
  });
  clear(out);
  out.append(el("div", { class: "notice progress", "data-testid": "progress" },
    el("span", { class: "spin", "aria-hidden": "true" }), state, clock, cancel,
    hint ? el("div", { class: "hint muted" }, hint) : null));
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  announce("Running " + what);
  const timer = setInterval(() => { clock.textContent = Math.round((Date.now() - t0) / 1000) + " s"; }, 500);
  try {
    const r = await fn(ctl.signal, job);
    const n = warningCount(r);
    announce(what + " finished" + (n ? " with " + n + " warning(s), shown above the result" : ""));
    return r;
  } catch (e) {
    const err = verdict || e;
    announce(err.type === "Cancelled" ? what + " cancelled" : what + " did not complete");
    throw err;
  } finally {
    finished = true;
    clearInterval(timer);
    const hadFocus = document.activeElement === cancel;
    button.disabled = false;
    button.removeAttribute("aria-busy");
    if (hadFocus) button.focus();
  }
}
