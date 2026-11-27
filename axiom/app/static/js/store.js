import { getJSON } from "./api.js";

export const store = { datasets: [], providers: [], loaded: false, error: null, status: null };
const subs = new Set();

export async function refresh() {
  try {
    const s = await getJSON("/api/state");
    store.datasets = s.datasets || [];
    store.providers = s.providers || [];
    store.error = null;
  } catch (e) {
    store.error = e;
  }
  store.loaded = true;
  subs.forEach((f) => f());
}

export function subscribe(f) {
  subs.add(f);
  return () => subs.delete(f);
}

// Status bar content set by the page showing a dataset (chart page, replay); null = derive from the latest loaded dataset.
export function setStatus(patch) {
  store.status = patch || null;
  subs.forEach((f) => f());
}
