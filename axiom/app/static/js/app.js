import { refresh, store, setStatus, subscribe } from "./store.js";
import { clear } from "./ui.js";
import { initPalette } from "./palette.js";

const pages = {
  data: () => import("./data.js"),
  chart: () => import("./chartpage.js"),
  compare: () => import("./compare.js"),
  multi: () => import("./multi.js"),
  analyses: () => import("./analyses.js"),
  lab: () => import("./lab.js"),
  saved: () => import("./saved.js"),
  about: () => import("./about.js"),
};
const main = document.getElementById("main");
let leaveHooks = [];
let token = 0;

function applyTheme(t) {
  if (t) document.documentElement.setAttribute("data-theme", t);
  else document.documentElement.removeAttribute("data-theme");
}
try {
  applyTheme(localStorage.getItem("axiom.theme"));
} catch (_) {}
document.getElementById("theme-toggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = cur === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("axiom.theme", next); } catch (_) {}
});

async function route() {
  const name = (location.hash.replace(/^#\//, "") || "data").split("?")[0];
  const key = pages[name] ? name : "data";
  const mine = ++token;
  leaveHooks.forEach((f) => f());
  leaveHooks = [];
  document.querySelectorAll("a.navlink").forEach((a) => {
    if (a.dataset.route === key) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  setStatus(null);
  await refresh();
  if (mine !== token) return;
  const wantDs = new URLSearchParams(location.hash.split("?")[1] || "").get("ds");
  if (wantDs && typeof setActiveDataset === "function") {
    setActiveDataset(wantDs);
  }
  clear(main);
  const mod = await pages[key]();
  if (mine !== token) return;
  await mod.render(main, { onLeave: (f) => leaveHooks.push(f) });
  main.dataset.page = key;
  paintStatus();
}
window.addEventListener("hashchange", route);
route();

// ---- compact status bar: active dataset, quick jump links, last bar time, bar count
const bar = document.getElementById("statusbar");
function fmtTime(t) {
  return t ? String(t).replace("T", " ").replace(/(\+00:00|Z)$/, "").slice(0, 16).replace(/ 00:00$/, "") : "";
}
function paintStatus() {
  if (!bar) return;
  const activeDs = store.datasets.find((d) => d.id === store.activeDatasetId) || store.datasets[store.datasets.length - 1] || null;
  const st = store.status || (activeDs ? { label: activeDs.label, last: activeDs.last_bar, bars: activeDs.rows } : null);
  bar.replaceChildren();
  const add = (k, v, id) => {
    const s = document.createElement("span");
    s.className = "sb-item";
    const kk = document.createElement("span");
    kk.className = "muted";
    kk.textContent = k + " ";
    const vv = document.createElement("span");
    vv.className = "mono";
    vv.textContent = v;
    if (id) vv.dataset.testid = id;
    s.append(kk, vv);
    bar.append(s);
  };
  if (!st) {
    const s = document.createElement("span");
    s.className = "muted";
    s.dataset.testid = "status-empty";
    s.textContent = "No dataset loaded";
    bar.append(s);
  } else {
    add("Dataset", st.label || "", "status-dataset");
    add("Last bar", fmtTime(st.last) || "n/a", "status-last");
    add("Bars", st.bars === undefined || st.bars === null ? "n/a" : String(st.bars), "status-bars");
    if (activeDs) {
      const q = encodeURIComponent(activeDs.id);
      const links = [
        ["Chart", "#/chart?ds=" + q],
        ["Analyses", "#/analyses?ds=" + q],
        ["Tearsheet", "#/analyses?ds=" + q + "&bundle=1"],
      ];
      for (const [lbl, href] of links) {
        const a = document.createElement("a");
        a.href = href;
        a.className = "sb-item muted";
        a.style.textDecoration = "underline";
        a.textContent = lbl;
        bar.append(a);
      }
    }
  }
  const sp = document.createElement("span");
  sp.className = "sb-spacer";
  bar.append(sp);
  const hint = document.createElement("span");
  hint.className = "muted sb-hint";
  hint.textContent = "Ctrl+K commands | ? shortcuts";
  bar.append(hint);
}
subscribe(paintStatus);
paintStatus();
initPalette();
