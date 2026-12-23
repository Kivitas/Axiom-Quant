import { refresh, store, setStatus, subscribe, setActiveDataset } from "./store.js";
import { el, clear, focusData } from "./ui.js";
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

const TITLES = { data: "Data", chart: "Chart", compare: "Compare", multi: "Layout", analyses: "Analyses", lab: "Simulation Lab", saved: "Saved", about: "About" };

// Theme: System (follow the OS) -> explicit opposite -> explicit same -> System.
const themeBtn = document.getElementById("theme-toggle");
const osDark = () => matchMedia("(prefers-color-scheme: dark)").matches;
function applyTheme(t) {
  if (t) document.documentElement.setAttribute("data-theme", t);
  else document.documentElement.removeAttribute("data-theme");
  const name = t === "dark" ? "Dark" : t === "light" ? "Light" : "System";
  themeBtn.textContent = "Theme: " + name;
  themeBtn.setAttribute("aria-label", "Colour theme: " + name + ". Press to change.");
}
let theme = null;
try {
  theme = localStorage.getItem("axiom.theme");
} catch (_) {}
applyTheme(theme);
themeBtn.addEventListener("click", () => {
  const os = osDark() ? "dark" : "light";
  const other = os === "dark" ? "light" : "dark";
  theme = !theme ? other : theme === other ? os : null;
  applyTheme(theme);
  try {
    if (theme) localStorage.setItem("axiom.theme", theme);
    else localStorage.removeItem("axiom.theme");
  } catch (_) {}
});

// Small screens: the navigation is a menu.
const nav = document.getElementById("nav");
const menuBtn = document.getElementById("menu-btn");
function setMenu(open) {
  nav.classList.toggle("open", open);
  menuBtn.setAttribute("aria-expanded", String(open));
}
menuBtn.addEventListener("click", () => setMenu(!nav.classList.contains("open")));
nav.addEventListener("click", (e) => { if (e.target.closest("a, #palette-btn, #help-btn")) setMenu(false); });
nav.addEventListener("keydown", (e) => { if (e.key === "Escape") { setMenu(false); menuBtn.focus(); } });
document.getElementById("skip").addEventListener("click", (e) => { e.preventDefault(); main.focus(); });

let routed = false;
let leaveGuard = null; // () => message to confirm before the current page is torn down, or ""
let shownHash = location.hash;
async function route() {
  const ask = leaveGuard && leaveGuard();
  if (ask && !window.confirm(ask)) {
    history.replaceState(null, "", shownHash || "#/data");
    return;
  }
  leaveGuard = null;
  shownHash = location.hash;
  const name = (location.hash.replace(/^#\//, "") || "data").split("?")[0];
  const key = pages[name] ? name : "data";
  const mine = ++token;
  leaveHooks.forEach((f) => f());
  leaveHooks = [];
  document.querySelectorAll("a.navlink[data-route]").forEach((a) => {
    if (a.dataset.route === key) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  setMenu(false);
  document.title = TITLES[key] + " - AXIOM by kivitas";
  document.getElementById("page-name").textContent = TITLES[key];
  delete main.dataset.page;
  setStatus(null);
  await refresh();
  if (mine !== token) return;
  const query = new URLSearchParams(location.hash.split("?")[1] || "");
  const wantDs = query.get("ds");
  const missing = wantDs && !store.datasets.some((d) => d.id === wantDs);
  if (wantDs) setActiveDataset(wantDs);
  clear(main);
  const mod = await pages[key]();
  if (mine !== token) return;
  await mod.render(main, { onLeave: (f) => leaveHooks.push(f), setLeaveGuard: (f) => { leaveGuard = f; } });
  if (mine !== token) return;
  if (!pages[name]) {
    main.prepend(el("div", { class: "error", role: "alert", "data-testid": "route-missing" }, "There is no page at " + location.hash + ". Showing Data."));
  }
  if (missing) {
    main.prepend(el("div", { class: "error", role: "alert", "data-testid": "ds-missing" },
      "Dataset " + wantDs + " was not found (datasets are kept in memory; ids reset when the server restarts). The selectors below show a different dataset."));
  }
  main.dataset.page = key;
  paintStatus();
  const focusWant = query.get("focus");
  if (focusWant && focusData(focusWant)) return;
  // On navigation (not first load) move focus to the new page heading, unless a dialog is open or the page took focus itself.
  const overlay = document.getElementById("overlay");
  const h1 = main.querySelector("h1");
  if (routed && h1 && !overlay.childElementCount && !main.contains(document.activeElement)) {
    h1.tabIndex = -1;
    h1.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  routed = true;
}
window.addEventListener("hashchange", route);
window.addEventListener("beforeunload", (e) => { if (leaveGuard && leaveGuard()) e.preventDefault(); });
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
  // Saved and About are not about one "current" dataset: naming one there would mislead.
  const unrelated = ["saved", "about"].includes((location.hash.replace(/^#\//, "") || "data").split("?")[0]);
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
  if (unrelated) {
    // nothing: see above
  } else if (!st) {
    const s = document.createElement("span");
    s.className = "muted";
    s.dataset.testid = "status-empty";
    s.textContent = "No dataset loaded";
    bar.append(s);
  } else {
    add("Dataset", st.label || "", "status-dataset");
    add("Last bar", fmtTime(st.last) || "n/a (undated)", "status-last");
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
