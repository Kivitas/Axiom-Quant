import { el, field, uid } from "./ui.js";

// Builds inputs from API param specs [{name,type,default,min,max}]. Defaults come from the API, never from this file.
export function paramFields(params) {
  const controls = [];
  const nodes = (params || []).map((p) => {
    const id = uid("p");
    const t = String(p.type || "").toLowerCase();
    let input;
    const nullable = p.default === null || !!p.nullable;
    const hasChoices = Array.isArray(p.choices) && p.choices.length > 0;
    if (t === "list" && hasChoices) {
      const defSet = new Set(Array.isArray(p.default) ? p.default.map(String) : []);
      input = el("select", { id, multiple: true, size: String(Math.min(Math.max(p.choices.length, 2), 6)) },
        p.choices.map((c) => el("option", { value: String(c), selected: defSet.has(String(c)) }, String(c))));
    } else if (hasChoices) {
      input = el("select", { id, required: !nullable },
        p.choices.map((c) => el("option", { value: String(c), selected: c === p.default }, String(c))));
    } else if (t === "bool" || t === "boolean") {
      input = el("input", { id, type: "checkbox", checked: !!p.default });
    } else if (t === "int" || t === "integer" || t === "float" || t === "number") {
      input = el("input", {
        id, type: "number", value: p.default === null || p.default === undefined ? "" : p.default, min: p.min, max: p.max, step: t.startsWith("int") ? "1" : "any", required: !nullable,
      });
    } else if (t === "list") {
      const val = Array.isArray(p.default) ? p.default.join(", ") : (p.default === undefined || p.default === null ? "" : String(p.default));
      input = el("input", { id, type: "text", value: val, placeholder: "comma-separated" });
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
        const hasChoices = Array.isArray(p.choices) && p.choices.length > 0;
        if (t === "list" && hasChoices) {
          out[p.name] = Array.from(input.selectedOptions || [], (o) => o.value);
        } else if (hasChoices) {
          if (t === "int" || t === "integer") out[p.name] = input.value.trim() === "" ? null : parseInt(input.value, 10);
          else if (t === "float" || t === "number") out[p.name] = input.value.trim() === "" ? null : parseFloat(input.value);
          else out[p.name] = input.value;
        } else if (t === "bool" || t === "boolean") out[p.name] = input.checked;
        else if (t === "int" || t === "integer") out[p.name] = input.value.trim() === "" ? null : parseInt(input.value, 10);
        else if (t === "float" || t === "number") out[p.name] = input.value.trim() === "" ? null : parseFloat(input.value);
        else if (t === "list") {
          const items = input.value.split(",").map((s) => s.trim()).filter(Boolean);
          out[p.name] = items.length ? items : [];
        } else out[p.name] = input.value;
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
