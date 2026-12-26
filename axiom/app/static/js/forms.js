import { el, field, uid } from "./ui.js";
import { datasetInfo, forgetDataset } from "./columns.js";
import { paramLabel, niceName, jsonExample, JSON_PARAMS } from "./meta.js";
import { dsLabel } from "./ui.js";

const isInt = (t) => t === "int" || t === "integer";
const isNumType = (t) => isInt(t) || t === "float" || t === "number";

// Help text under a field. The API's own parameter name stays available: as a tooltip, and to assistive technology.
export function describeParam(node, input, p, range = "") {
  node.title = p.name + (p.description || range ? ": " + [p.description, range].filter(Boolean).join(" ") : "");
  const h = input.id + "-h";
  node.append(el("div", { class: "help", id: h }, p.description || "", el("span", { class: "sr-only" }, " Parameter name: " + p.name + ".")));
  input.setAttribute("aria-describedby", h);
}

// Builds inputs from API param specs [{name,type,default,min,max,description}]. Defaults come from the API, never from this file.
export function paramFields(params, { cols = [] } = {}) {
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
        p.choices.map((c) => el("option", { value: String(c), selected: c === p.default }, p.name === "rule" ? niceName(String(c)) : String(c))));
    } else if (t === "bool" || t === "boolean") {
      input = el("input", { id, type: "checkbox", checked: !!p.default });
    } else if (isNumType(t)) {
      input = el("input", {
        id, type: "number", value: p.default === null || p.default === undefined ? "" : p.default, min: p.min, max: p.max, step: isInt(t) ? "1" : "any", required: !nullable,
        placeholder: p.default === null ? "optional" : null,
      });
    } else if (t === "list") {
      const val = Array.isArray(p.default) ? p.default.join(", ") : (p.default === undefined || p.default === null ? "" : String(p.default));
      input = el("input", { id, type: "text", value: val, placeholder: "comma-separated" });
    } else {
      input = el("input", { id, type: "text", value: p.default === undefined || p.default === null ? "" : p.default, autocomplete: "off",
        placeholder: jsonExample(p.name, cols) || null, class: JSON_PARAMS.has(p.name) ? "wide-input" : null });
    }
    input.dataset.param = p.name;
    controls.push({ p, t, input });
    const range = isNumType(t) && (p.min !== null && p.min !== undefined) && (p.max !== null && p.max !== undefined) ? "Range " + p.min + " to " + p.max + ". " : "";
    const node = field(paramLabel(p), input, id);
    node.dataset.param = p.name;
    describeParam(node, input, p, range);
    const bad = el("div", { class: "field-error", role: "alert" });
    node.append(bad);
    const check = () => {
      let msg = input.validity && !input.validity.valid ? input.validationMessage : "";
      if (!msg && JSON_PARAMS.has(p.name) && input.value.trim()) {
        try { JSON.parse(input.value); } catch (_) { msg = "Not valid JSON. " + jsonExample(p.name, cols); }
      }
      bad.textContent = msg;
      input.setAttribute("aria-invalid", String(!!msg));
      return !msg;
    };
    input.addEventListener("input", check);
    input.addEventListener("change", check);
    controls[controls.length - 1].check = check;
    controls[controls.length - 1].node = node;
    return node;
  });
  return {
    nodes,
    control: (name) => controls.find((c) => c.p.name === name),
    // -> first invalid input, or null
    invalid() {
      for (const c of controls) if (!c.node.hidden && !c.check()) return c.input;
      return null;
    },
    values() {
      const out = {};
      for (const { p, t, input } of controls) {
        const hasChoices = Array.isArray(p.choices) && p.choices.length > 0;
        if (t === "list" && hasChoices) {
          out[p.name] = Array.from(input.selectedOptions || [], (o) => o.value);
        } else if (hasChoices) {
          if (isInt(t)) out[p.name] = input.value.trim() === "" ? null : parseInt(input.value, 10);
          else if (t === "float" || t === "number") out[p.name] = input.value.trim() === "" ? null : parseFloat(input.value);
          else out[p.name] = input.value;
        } else if (t === "bool" || t === "boolean") out[p.name] = input.checked;
        else if (isInt(t)) out[p.name] = input.value.trim() === "" ? null : parseInt(input.value, 10);
        else if (t === "float" || t === "number") out[p.name] = input.value.trim() === "" ? null : parseFloat(input.value);
        else if (t === "list") {
          out[p.name] = input.value.split(",").map((s) => s.trim()).filter(Boolean);
        } else out[p.name] = input.value;
      }
      return out;
    },
  };
}

export async function datasetColumns(id) {
  return (await datasetInfo(id)).all;
}
export function forgetColumns(id) {
  forgetDataset(id);
}

export function datasetSelect(datasets, id) {
  return el("select", { id }, datasets.map((d) => el("option", { value: d.id }, dsLabel(d))));
}
