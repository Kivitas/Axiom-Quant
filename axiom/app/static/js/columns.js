// Column semantics. Nothing here guesses silently: when no column is clearly the right one, the caller gets null / [] and
// the person has to choose.
import { getJSON } from "./api.js";

const cache = new Map();
const SAMPLE = 200;

export async function datasetInfo(id) {
  if (!cache.has(id)) {
    const r = await getJSON("/api/datasets/" + encodeURIComponent(id) + "?limit=" + SAMPLE + "&offset=0");
    const cols = r.series.columns;
    const all = Object.keys(cols);
    const numeric = all.filter((c) => {
      const seen = cols[c].filter((v) => v !== null && v !== undefined);
      return seen.length > 0 && seen.every((v) => typeof v === "number");
    });
    cache.set(id, { all, numeric, bad: badCells(cols), dated: !!(r.dataset && r.dataset.first_bar) });
  }
  return cache.get(id);
}
export function forgetDataset(id) {
  cache.delete(id);
}

export const low = (c) => String(c).trim().toLowerCase();

export function findCol(cols, ...names) {
  for (const n of names) {
    const hit = cols.find((c) => low(c) === n);
    if (hit !== undefined) return hit;
  }
  return null;
}

// The column a price series input should use: close, then adjusted close, then value/price, then the only numeric column.
export function pickPriceColumn(numeric) {
  return findCol(numeric, "close", "adj_close", "adj close", "adjclose", "adjusted_close", "value", "price") ||
    (numeric.length === 1 ? numeric[0] : null);
}

export function isOhlcv(cols) {
  return !!findCol(cols, "close") && !!findCol(cols, "open", "high", "low");
}

const PAIR = new Set(["lead_lag", "granger", "kalman_hedge", "pairs_spread", "st_tail_dependence"]);
const SMALL_PANEL = new Set(["cointegration", "johansen_vecm"]);
const ROLES = {
  factor_grs_fmb: "Column order matters: the last n_factors selected columns (file order) are the factors, the others are the assets.",
  iv_gmm_reg: "Column order matters (file order): y, then the endogenous columns, then instruments, then exogenous controls.",
  macro_recession_rules: "Column order matters (file order): the first selected column is the dependent variable (probit needs 0/1).",
};
const MICRO = ["price", "volume", "side", "signed_volume", "bid", "ask", "high", "low"];

// What data an analysis reads: series | panel | ohlc | chain. Servers without `shape` give the input kind only.
export const shapeOf = (a) => a.shape || ((a.inputs || [])[0] || {}).kind || "series";

// Which columns to tick at first. The shape comes from the server; the sets above only refine the starting choice and the hint.
// -> { selected: [..], hint: string, blocked: string }
export function panelDefault(analysisId, numeric, shape) {
  const out = { selected: [], hint: "", blocked: "" };
  if (shape === "ohlc" && analysisId !== "microstructure") {
    const ohlc = ["open", "high", "low", "close"].map((n) => findCol(numeric, n));
    if (ohlc.some((c) => !c)) out.blocked = "Needs open, high, low and close columns; this dataset does not have all four.";
    else out.selected = ohlc;
    return out;
  }
  if (analysisId === "microstructure") {
    out.selected = MICRO.map((n) => findCol(numeric, n)).filter(Boolean);
    if (!findCol(numeric, "price") && !findCol(numeric, "high")) out.blocked = "Needs a 'price' column (or 'high' and 'low').";
    out.hint = "Columns are recognised by name (price, volume, side, signed_volume, bid, ask, high, low). 'close' is not read as a trade price.";
    return out;
  }
  if (ROLES[analysisId]) {
    out.hint = ROLES[analysisId];
    return out;
  }
  const ohlcv = isOhlcv(numeric);
  const assets = numeric.filter((c) => low(c) !== "volume");
  if (PAIR.has(analysisId) || SMALL_PANEL.has(analysisId)) {
    const max = SMALL_PANEL.has(analysisId) ? 4 : 2;
    if (!ohlcv && assets.length >= 2 && assets.length <= max) out.selected = assets;
    else out.hint = "Choose " + (max === 2 ? "the two columns to compare." : "2 to 4 columns to test.");
    return out;
  }
  if (ohlcv) out.hint = "This looks like one instrument's OHLCV bars. A multi-asset analysis needs one column per asset: choose columns, or load a price panel.";
  else out.selected = assets;
  return out;
}

export const CHAIN_ALIASES = {
  expiry: ["expiry", "expiration", "expiration_date", "maturity"],
  tau: ["tau", "ttm", "years_to_expiry"],
  dte: ["dte", "days_to_expiry"],
  strike: ["strike", "k", "strike_price"],
  type: ["type", "cp", "call_put", "right", "option_type"],
  bid: ["bid"],
  ask: ["ask"],
  last: ["last", "last_price", "lastprice"],
  underlying: ["underlying", "underlying_price", "spot", "s"],
  rate: ["rate", "r", "risk_free_rate"],
  dividend: ["dividend", "q", "div_yield", "dividend_yield"],
  valuation_date: ["valuation_date", "asof", "as_of", "quote_date"],
};

export function chainMapping(all) {
  const map = {};
  for (const [role, names] of Object.entries(CHAIN_ALIASES)) map[role] = findCol(all, ...names);
  let blocked = "";
  if (!map.strike || !map.type || !(map.expiry || map.tau || map.dte))
    blocked = "Not an option chain: needs strike, type (call/put) and expiry, tau or dte columns.";
  else if (!(map.last || (map.bid && map.ask))) blocked = "Not an option chain: needs bid and ask, or last.";
  return { map, blocked };
}

// Why this dataset cannot be used for an analysis: null when it can, else { short (catalogue mark), text (full reason) }.
export function whyNot(a, info, rows) {
  const shape = shapeOf(a);
  const inp = (a.inputs || [])[0] || {};
  if (!info.numeric.length) return { short: "needs numbers", text: NO_NUMERIC };
  if (shape === "chain") {
    const { blocked } = chainMapping(info.all);
    if (blocked) return { short: "needs an option chain", text: blocked };
  } else if (inp.kind === "panel") {
    const { blocked } = panelDefault(a.id, info.numeric, shape);
    if (blocked) return { short: a.id === "microstructure" ? "needs trade prices" : "needs OHLC bars", text: blocked };
    if (info.numeric.length < 2) return { short: "needs 2+ columns", text: "This dataset has one numeric column; the analysis needs at least two." };
  }
  if (inp.min_rows && rows < inp.min_rows)
    return { short: "needs " + inp.min_rows + " rows", text: "This dataset has " + rows + " rows; the analysis needs " + inp.min_rows + "." };
  return null;
}

export const NO_NUMERIC = "This dataset has no numeric column, so there is nothing to compute or plot. A column counts as numeric only if every filled cell is a plain number (no thousands separators or text).";

// Shown beside a column choice when an adjusted close exists but the unadjusted close is in use.
export function adjNote(numeric, chosen) {
  const adj = findCol(numeric, "adj_close", "adj close", "adjclose", "adjusted_close");
  return adj && chosen && low(chosen) === "close"
    ? "This dataset also has '" + adj + "'. 'close' is not adjusted for splits or dividends, so returns can be wrong across them."
    : "";
}

// For each non-numeric column: the first cells that are not plain numbers (from the sampled rows).
export function badCells(columns) {
  const out = [];
  for (const [name, values] of Object.entries(columns)) {
    const hits = [];
    let filled = 0;
    let numberLike = 0;
    values.forEach((v, i) => {
      if (v === null || v === undefined) return;
      filled += 1;
      if (typeof v === "number" || String(v).trim() !== "" && Number.isFinite(Number(v))) numberLike += 1;
      else if (hits.length < 3) hits.push({ row: i + 1, value: String(v) });
    });
    // Mostly-text columns (tickers, labels) are just text; only call out cells that spoil a number column.
    const separators = hits.filter((h) => /^\s*-?\d{1,3}(,\d{3})+(\.\d+)?\s*$/.test(h.value));
    if (hits.length && (numberLike * 2 >= filled || separators.length)) out.push({ name, hits, separators: separators.length > 0 });
  }
  return out;
}
