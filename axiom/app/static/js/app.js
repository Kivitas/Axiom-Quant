import { refresh } from "./store.js";
import { clear } from "./ui.js";

const pages = {
  data: () => import("./data.js"),
  chart: () => import("./chartpage.js"),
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
  await refresh();
  if (mine !== token) return;
  clear(main);
  const mod = await pages[key]();
  if (mine !== token) return;
  await mod.render(main, { onLeave: (f) => leaveHooks.push(f) });
  main.dataset.page = key;
}
window.addEventListener("hashchange", route);
route();
