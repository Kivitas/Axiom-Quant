import { el, field, uid } from "./ui.js";

// Builds inputs from API param specs [{name,type,default,min,max}]. Defaults come from the API, never from this file.
export function paramFields(params) {
  const controls = [];
  const nodes = (params || []).map((p) => {
    const id = uid("p");
    const t = String(p.type || "").toLowerCase();
    let input;
    if (t === "bool" || t === "boolean") {
      input = el("input", { id, type: "checkbox", checked: !!p.default });
    } else if (t === "int" || t === "integer" || t === "float" || t === "number") {
      input = el("input", {
        id, type: "number", value: p.default, min: p.min, max: p.max, step: t.startsWith("int") ? "1" : "any", required: true,
      });
    } else {
      input = el("input", { id, type: "text", value: p.default === undefined || p.default === null ? "" : p.default });
    }
    controls.push({ p, t, input });
    return field(p.name, input, id);
  });
  return {
    nodes,
    values() {
      const out = {};
      for (const { p, t, input } of controls) {
        if (t === "bool" || t === "boolean") out[p.name] = input.checked;
        else if (t === "int" || t === "integer") out[p.name] = parseInt(input.value, 10);
        else if (t === "float" || t === "number") out[p.name] = parseFloat(input.value);
        else out[p.name] = input.value;
      }
      return out;
    },
  };
}

const colCache = new Map();
import { getJSON } from "./api.js";
export async function datasetColumns(id) {
  if (!colCache.has(id)) {
    const r = await getJSON("/api/datasets/" + encodeURIComponent(id) + "?limit=1&offset=0");
    colCache.set(id, Object.keys(r.series.columns));
  }
  return colCache.get(id);
}
export function forgetColumns(id) {
  colCache.delete(id);
}

export function datasetSelect(datasets, id) {
  return el("select", { id }, datasets.map((d) => el("option", { value: d.id }, d.label + " (" + d.id + ")")));
}
