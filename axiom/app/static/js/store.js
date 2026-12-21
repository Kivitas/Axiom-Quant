import { getJSON } from "./api.js";

export const store = { datasets: [], providers: [], loaded: false, error: null, status: null, activeDatasetId: null };
const subs = new Set();

function syncActive() {
  if (!store.datasets.length) {
    store.activeDatasetId = null;
    return;
  }
  if (!store.activeDatasetId || !store.datasets.some((d) => d.id === store.activeDatasetId)) {
    store.activeDatasetId = store.datasets[store.datasets.length - 1].id;
  }
}

export async function refresh() {
  try {
    const s = await getJSON("/api/state");
    store.datasets = s.datasets || [];
    store.providers = s.providers || [];
    store.error = null;
    syncActive();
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

export function setActiveDataset(id) {
  if (id && store.datasets.some((d) => d.id === id)) {
    store.activeDatasetId = id;
    subs.forEach((f) => f());
  }
}

export function activeDataset() {
  syncActive();
  return store.datasets.find((d) => d.id === store.activeDatasetId) || null;
}

// Status bar content set by the page showing a dataset (chart page, replay); null = derive from the active dataset.
export function setStatus(patch) {
  store.status = patch || null;
  subs.forEach((f) => f());
}
