"""Deterministic, auditable pre-trade RISK GATE.

The gate sits AFTER any decision engine and cannot be overridden by it: it takes the engine's proposed target portfolio
and the current account state and returns an allowed (possibly clipped) target together with machine-readable reasons.
Pure numpy/Python, no I/O, no global state, no randomness, no clock.

Representation
--------------
Positions are *weights* ``w_i`` = signed notional of asset ``i`` / equity ``E`` (``state_from_shares`` / ``shares_from_weights``
convert from/to share counts). Cash weight is ``c = 1 - sum_i w_i`` (short proceeds are held as cash).

Rules (exact math; ``tol`` is the float slack below)
----------------------------------------------------
Let ``a`` be the *anchor* (see below) and ``p`` the proposal.

R1  input validation   Any NaN/inf/non-positive price or equity/HWM, malformed shapes, inconsistent limits, returns <= -1,
                       too little history for the VaR window -> REJECT: ``accepted=False``, ``target=None``, reason given.
                       Nothing is ever propagated (never an output with NaN).
R2  short permission   if not allow_short:  w_i <- max(w_i, 0).
R3  per-asset cap      w_i <- clip(w_i, -m_i, m_i)   (lower bound 0 when shorts are banned).  |w_i| only shrinks.
R4  gross / leverage   G = min(gross_cap, leverage_cap).  If S = sum|w_i| > G:  w <- w * G / S.   (leverage = gross/equity
                       because weights are fractions of equity, so both caps are the same linear constraint).
R5  net / cash floor   cash floor f (f := max(f,0) unless allow_margin).  Net upper bound U = min(net_cap, 1 - f)
                       (cash = 1 - net >= f).  With P = sum of positive parts and M = sum of |negative parts|, net = P - M:
                       if net > U: scale the long book by (U+M)/P  (=> net = U);
                       if net < -net_cap: scale the short book by (P+net_cap)/M (=> net = -net_cap).
                       U >= 0 is a validated precondition, so the scale factors lie in [0,1).
R6  circuit breaker    dd = max(0, 1 - E/HWM).  If dd > dd_limit the book may only be REDUCED: the anchor becomes
                       a = breaker_derisk * clip_linear(w_current) (breaker_derisk=1: freeze, <1: forced de-risking) and the
                       proposal is projected per asset onto the segment [0, a_i] (no new risk, no sign flip, no increase).
R7  post-trade risk    VaR/ES of the portfolio return over the trailing window (<= var_window rows), expressed as a loss
                       fraction of equity per period.  hist_var: empirical quantile ('higher' interpolation, conservative);
                       hist_es: mean loss beyond that quantile; param_var / param_es: Gaussian  z_p*sigma_w - mu.w,
                       resp. phi(z_p)/(1-p)*sigma_w - mu.w  with sample mean/covariance.  All four are positively homogeneous
                       of degree 1 in w.  Step A (anchor): if risk(a) > L, a <- beta*a with beta = L/risk(a) (EXACT, by
                       homogeneity).  Step B: if risk(w1) > L for the limit-compliant proposal w1, scale the CHANGE
                       w(alpha) = a + alpha*(w1 - a), alpha in [0,1], by bisection to tolerance ``alpha_tol`` (returns the
                       feasible end, so the result is conservative).  For convex risk measures (ES, parametric) the feasible
                       set in alpha is an interval and the result is within alpha_tol of the largest feasible alpha; for
                       historical VaR (not convex) it is *a* feasible alpha, not necessarily the largest.
R8  fat finger         (a) order size: if any |final w_i - w_current_i| > max_order_frac the WHOLE proposal is rejected and
                       the gate HOLDS at the anchor; (b) price collar: if any |price_i/ref_price_i - 1| > price_collar
                       (bad tick) the gate HOLDS at the anchor.  Holds are compliant outputs (``kind='hold'``).
R9  failsafe           the final vector is re-checked by ``violations``; if anything is violated (should never happen: this is
                       defence in depth, and tests assert it is never used) the output is flattened to zero.

Guarantees, with "tol" = 1e-9 * max(1, |limit|) of float slack: every ACCEPTED output satisfies R2-R6 and the risk limit R7
(``violations_remaining`` is False), is a no-op on compliant proposals (returned bit-identical), and is idempotent
(gate(state, gate(state, x).target) == gate(state, x).target).  Not covered: gap risk inside a bar, VaR estimation error,
the fact that a historical window under-predicts regime changes.  The exact-arithmetic linear core (R2-R6) is verified
with Z3 in ``axiom.risk.gate_smt``; R7/R8 and floating-point behaviour are tested (hypothesis), not proven.

Anchor note: if the CURRENT position is itself non-compliant (limits tightened, VaR rose), the gate forces it down first
(anchor), so "risk-reducing" is measured against the forced-de-risked position; for a compliant current position the
anchor equals the current position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

BIG = 1.0e6  # numeric stand-in for "no limit"; larger finite limits and positions are rejected
TOL = 1.0e-9
MUTATIONS = ("drop_cash_floor", "breaker_ge", "gross_offbyone", "short_sign", "net_lower_missing", "cap_pos_only")
VAR_METHODS = ("hist_var", "hist_es", "param_var", "param_es")


def _tol(x: float) -> float:
    return TOL * max(1.0, abs(x))


@dataclass(frozen=True)
class Limits:
    max_weight: float | tuple = 1.0  # per-asset |w_i| cap (scalar or one per asset), fraction of equity
    gross_cap: float = 1.0  # sum |w_i|
    net_cap: float = 1.0  # |sum w_i|
    leverage_cap: float = 1.0  # gross notional / equity
    cash_floor: float = 0.0  # cash/equity >= floor; floored at 0 unless allow_margin
    allow_short: bool = False
    allow_margin: bool = False
    dd_limit: float = 0.20  # circuit breaker threshold on drawdown from the high-water mark
    breaker_derisk: float = 1.0  # 1 = freeze (no increases), <1 = scale the anchor down while the breaker is active
    var_limit: float | None = None  # max post-trade loss fraction per period (None = rule off)
    var_method: str = "hist_es"
    var_p: float = 0.975
    var_window: int = 250
    var_min_obs: int = 60
    alpha_tol: float = 1.0e-6
    max_order_frac: float | None = None  # max |change in any weight| per decision (None = off)
    price_collar: float | None = None  # max |price/ref_price - 1| (None = off)


@dataclass(frozen=True)
class AccountState:
    weights: object  # current position weights (array-like, length n)
    equity: float
    hwm: float  # high-water mark of equity
    prices: object  # current prices (array-like, length n), must be finite and > 0
    ref_prices: object | None = None  # reference prices for the collar (e.g. last accepted close)
    returns: object | None = None  # trailing window of asset simple returns, shape (T, n), rows <= decision time ONLY


@dataclass
class GateResult:
    target: np.ndarray | None
    accepted: bool
    kind: str  # 'pass' | 'clipped' | 'hold' | 'invalid'
    rules: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    violations_remaining: bool = False
    breaker_active: bool = False
    drawdown: float = 0.0
    alpha: float = 1.0  # fraction of the (limit-compliant) change kept by the VaR step
    beta: float = 1.0  # anchor scaling by the VaR step
    risk_before: float | None = None  # risk of the raw proposal (after nothing)
    risk_after: float | None = None
    failsafe: bool = False

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["target"] = None if self.target is None else [float(x) for x in self.target]
        return d


# --------------------------------------------------------------------------------------------- helpers
def _arr(x, name, errs):
    try:
        a = np.array(x, dtype=float, copy=True)
    except (TypeError, ValueError):
        errs.append(f"{name}: not numeric")
        return None
    return a


def _caps(lim: Limits, n: int, errs: list):
    try:
        m = np.broadcast_to(np.asarray(lim.max_weight, dtype=float), (n,)).copy()
    except (TypeError, ValueError):
        errs.append("limits.max_weight: bad shape")
        return None
    if np.isnan(m).any() or (m < 0).any():
        errs.append("limits.max_weight: NaN or negative")
        return None
    return np.minimum(m, BIG)


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def validate_limits(lim: Limits, n: int) -> list:
    errs: list = []
    if _caps(lim, n, errs) is None:
        return errs
    for nm in ("gross_cap", "net_cap", "leverage_cap"):
        v = _num(getattr(lim, nm))
        if math.isnan(v) or v < 0:
            errs.append(f"limits.{nm}: NaN or negative")
    cf = _num(lim.cash_floor)
    if math.isnan(cf) or cf > 1.0 or cf < -BIG:
        errs.append("limits.cash_floor: NaN or > 1 (a floor above 100% of equity is infeasible)")
    dl = _num(lim.dd_limit)
    if not (0.0 < dl <= 1.0):
        errs.append("limits.dd_limit: must be in (0, 1]")
    bd = _num(lim.breaker_derisk)
    if not (0.0 <= bd <= 1.0):
        errs.append("limits.breaker_derisk: must be in [0, 1]")
    if lim.var_limit is not None:
        vl = _num(lim.var_limit)
        if math.isnan(vl) or vl < 0:
            errs.append("limits.var_limit: NaN or negative")
        if lim.var_method not in VAR_METHODS:
            errs.append(f"limits.var_method: must be one of {VAR_METHODS}")
        if not (0.5 < _num(lim.var_p) < 1.0):
            errs.append("limits.var_p: must be in (0.5, 1)")
        if not (int(lim.var_min_obs) >= 2 and int(lim.var_window) >= int(lim.var_min_obs)):
            errs.append("limits: need 2 <= var_min_obs <= var_window")
        if not (0.0 < _num(lim.alpha_tol) < 0.5):
            errs.append("limits.alpha_tol: must be in (0, 0.5)")
    for nm in ("max_order_frac", "price_collar"):
        v = getattr(lim, nm)
        if v is not None and not (_num(v) > 0):
            errs.append(f"limits.{nm}: must be > 0 or None")
    if not errs and min(_num(lim.net_cap), 1.0 - (cf if lim.allow_margin else max(cf, 0.0))) < 0:
        errs.append("limits: infeasible net bound (U < 0)")
    return errs


def _bounds(lim: Limits, n: int):
    caps = np.minimum(np.broadcast_to(np.asarray(lim.max_weight, dtype=float), (n,)), BIG).astype(float)
    gmax = min(float(lim.gross_cap), float(lim.leverage_cap), BIG)
    nmax = min(float(lim.net_cap), BIG)
    floor = float(lim.cash_floor) if lim.allow_margin else max(float(lim.cash_floor), 0.0)
    U = min(nmax, 1.0 - floor)
    gname = "leverage" if float(lim.leverage_cap) <= float(lim.gross_cap) else "gross"
    nname = "cash_floor" if (1.0 - floor) < nmax else "net"
    return caps, gmax, nmax, U, floor, gname, nname


def portfolio_risk(R: np.ndarray, w: np.ndarray, method: str, p: float) -> float:
    """Loss-fraction VaR/ES of ``R @ w`` (see module docstring). Positively homogeneous of degree 1 in ``w``."""
    if method.startswith("hist"):
        with np.errstate(over="ignore", invalid="ignore"):
            loss = -(R @ w)
        if not np.isfinite(loss).all():
            return float("inf")
        var = float(np.quantile(loss, p, method="higher"))
        if method == "hist_var":
            return var
        tail = loss[loss >= var]
        return float(tail.mean())
    mu = R.mean(axis=0)
    S = np.atleast_2d(np.cov(R, rowvar=False))
    with np.errstate(over="ignore", invalid="ignore"):
        q, m = float(w @ S @ w), float(w @ mu)
    z = float(norm.ppf(p))
    k = z if method == "param_var" else float(norm.pdf(z)) / (1.0 - p)
    out = k * math.sqrt(max(q, 0.0)) - m if math.isfinite(q) and math.isfinite(m) else float("inf")  # overflow -> infinitely risky
    return out if not math.isnan(out) else float("inf")


def clip_linear(p, caps, allow_short, gmax, nmax, U, mutation=None):
    """The linear core R2-R5 (see module docstring). Returns (w, flags). ``mutation`` injects a deliberate bug (testing only)."""
    w = np.array(p, dtype=float, copy=True)
    flags = {"short": False, "per_asset": False, "gross": False, "net": False}
    if mutation == "drop_cash_floor":
        U = nmax
    if not allow_short:
        bad = (w > TOL) if mutation == "short_sign" else (w < -TOL)
        if bad.any():
            flags["short"] = True
            w[bad] = 0.0
    lo = np.zeros_like(caps) if not allow_short else (np.full_like(caps, -BIG) if mutation == "cap_pos_only" else -caps)
    hi = caps
    over = (w > hi + TOL * np.maximum(1.0, hi)) | (w < lo - TOL * np.maximum(1.0, np.abs(lo)))
    if over.any():
        flags["per_asset"] = True
        w = np.where(over, np.minimum(np.maximum(w, lo), hi), w)
    gross = float(np.abs(w[:-1]).sum()) if mutation == "gross_offbyone" else float(np.abs(w).sum())
    if gross > gmax + _tol(gmax):
        flags["gross"] = True
        w = w * (gmax / gross)
    pos = np.where(w > 0, w, 0.0)
    neg = np.where(w < 0, -w, 0.0)
    P, M = float(pos.sum()), float(neg.sum())
    net = P - M
    if net > U + _tol(U):
        flags["net"] = True
        s = min(max((U + M) / P, 0.0), 1.0)
        w = np.where(w > 0, w * s, w)
    elif net < -nmax - _tol(nmax) and mutation != "net_lower_missing":
        flags["net"] = True
        s = min(max((P + nmax) / M, 0.0), 1.0)
        w = np.where(w < 0, w * s, w)
    return w, flags


def violations(w, w_cur, lim: Limits, R=None, dd: float = 0.0) -> list:
    """Independent compliance check of a target ``w`` against every limit; returns the names of violated rules (empty = ok)."""
    w = np.asarray(w, dtype=float)
    n = w.size
    caps, gmax, nmax, U, floor, _, _ = _bounds(lim, n)
    out = []
    if not np.isfinite(w).all():
        return ["finite"]
    if not lim.allow_short and (w < -TOL).any():
        out.append("short")
    if (np.abs(w) > caps + TOL * np.maximum(1.0, caps)).any():
        out.append("per_asset")
    gross = float(np.abs(w).sum())
    if gross > gmax + _tol(gmax):
        out.append("gross")
    net = float(w.sum())
    if net > nmax + _tol(nmax) or net < -nmax - _tol(nmax):
        out.append("net")
    if 1.0 - net < floor - _tol(floor):
        out.append("cash_floor")
    if dd > lim.dd_limit:
        wc = np.asarray(w_cur, dtype=float)
        s = float(lim.breaker_derisk)
        lo, hi = np.minimum(0.0, s * wc), np.maximum(0.0, s * wc)
        if (w < lo - TOL * np.maximum(1.0, np.abs(lo))).any() or (w > hi + TOL * np.maximum(1.0, np.abs(hi))).any():
            out.append("breaker")
    if lim.var_limit is not None and R is not None:
        Rw = np.asarray(R, dtype=float)[-int(lim.var_window):]
        if portfolio_risk(Rw, w, lim.var_method, lim.var_p) > _var_ok(lim.var_limit):
            out.append("var")
    return out


def _var_ok(L: float) -> float:
    return L * (1.0 + TOL) + 1e-12


def _validate_state(state: AccountState, lim: Limits, proposal):
    errs: list = []
    w_cur = _arr(state.weights, "state.weights", errs)
    prices = _arr(state.prices, "state.prices", errs)
    p = _arr(proposal, "proposal", errs)
    if errs or w_cur is None or prices is None or p is None:
        return None, errs
    if w_cur.ndim != 1 or w_cur.size == 0:
        return None, ["state.weights: must be a non-empty 1-D array"]
    n = w_cur.size
    if prices.shape != (n,) or p.shape != (n,):
        return None, ["shape mismatch between weights, prices and proposal"]
    if not np.isfinite(w_cur).all() or (np.abs(w_cur) > BIG).any():
        errs.append("state.weights: NaN/inf or |w| > 1e6")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        errs.append("state.prices: NaN/inf/non-positive price")
    if not np.isfinite(p).all():
        errs.append("proposal: NaN/inf")
    eq, hwm = _num(state.equity), _num(state.hwm)
    if not (math.isfinite(eq) and eq > 0):
        errs.append("state.equity: must be finite and > 0")
    if not (math.isfinite(hwm) and hwm > 0):
        errs.append("state.hwm: must be finite and > 0")
    errs += validate_limits(lim, n)
    ref = None
    if state.ref_prices is not None:
        ref = _arr(state.ref_prices, "state.ref_prices", errs)
        if ref is not None and (ref.shape != (n,) or not np.isfinite(ref).all() or (ref <= 0).any()):
            errs.append("state.ref_prices: bad shape or NaN/inf/non-positive")
    R = None
    if lim.var_limit is not None and not errs:
        if state.returns is None:
            errs.append("state.returns: required when var_limit is set")
        else:
            R = _arr(state.returns, "state.returns", errs)
            if R is not None:
                if R.ndim != 2 or R.shape[1] != n:
                    errs.append("state.returns: must have shape (T, n)")
                elif not np.isfinite(R).all() or (R <= -1.0).any() or (R > BIG).any():
                    errs.append("state.returns: NaN/inf or a return <= -100%")
                elif R.shape[0] < int(lim.var_min_obs):
                    errs.append(f"state.returns: only {R.shape[0]} rows < var_min_obs={lim.var_min_obs} (VaR not assessable)")
                else:
                    R = R[-int(lim.var_window):]
    if errs:
        return None, errs
    return (w_cur, p, prices, ref, R, eq, hwm), []


# --------------------------------------------------------------------------------------------- the gate
def gate(state: AccountState, limits: Limits, proposal, *, _mutation: str | None = None) -> GateResult:
    """Apply the risk gate. Pure function of its arguments. ``_mutation`` is for mutation testing only."""
    if _mutation is not None and _mutation not in MUTATIONS:
        raise ValueError(f"unknown mutation {_mutation!r}")
    parsed, errs = _validate_state(state, limits, proposal)
    if parsed is None:
        return GateResult(None, False, "invalid", {"input_validation": "rejected"}, list(errs), violations_remaining=False)
    w_cur, p, prices, ref, R, eq, hwm = parsed
    lim = limits
    n = w_cur.size
    caps, gmax, nmax, U, floor, gname, nname = _bounds(lim, n)
    rules = {"input_validation": "pass", "short": "pass", "per_asset": "pass", gname: "pass", nname: "pass", "breaker": "inactive",
             "var": "off" if lim.var_limit is None else "pass", "order_size": "off" if lim.max_order_frac is None else "pass",
             "price_collar": "off" if lim.price_collar is None else "pass"}
    reasons: list = []

    def note(flags, prefix=""):
        for k, nm in (("short", "short"), ("per_asset", "per_asset"), ("gross", gname), ("net", nname)):
            if flags[k]:
                rules[nm] = "clipped"
                reasons.append(f"{prefix}{nm}: proposal clipped")

    dd = max(0.0, 1.0 - eq / hwm)
    breaker = dd >= lim.dd_limit if _mutation == "breaker_ge" else dd > lim.dd_limit
    # anchor: the current position after forced de-risking
    a, fl_a = clip_linear(w_cur, caps, lim.allow_short, gmax, nmax, U, _mutation)
    if any(fl_a.values()):
        reasons.append("current position violates the limits: forced down to the compliant anchor")
    if breaker:
        a = a * float(lim.breaker_derisk)
        rules["breaker"] = "active"
        reasons.append(f"circuit breaker: drawdown {dd:.4f} > {lim.dd_limit:.4f}: only risk-reducing changes")
    beta = 1.0
    L = lim.var_limit
    risk_before = risk_after = None
    if L is not None:
        risk_before = portfolio_risk(R, p, lim.var_method, lim.var_p)
        ra = portfolio_risk(R, a, lim.var_method, lim.var_p)
        if ra > _var_ok(L):
            beta = L / ra
            for _ in range(8):  # exact by homogeneity; the loop only absorbs float rounding
                if portfolio_risk(R, a * beta, lim.var_method, lim.var_p) <= _var_ok(L):
                    break
                beta *= 1.0 - 1e-9
            a = a * beta
            rules["var"] = "clipped"
            reasons.append(f"var: current/anchor risk {ra:.5g} > limit {L:.5g}: anchor scaled by {beta:.5g}")

    kind = "clipped"
    out = None
    if lim.price_collar is not None and ref is not None and (np.abs(prices / ref - 1.0) > lim.price_collar).any():
        rules["price_collar"] = "rejected"
        reasons.append("price collar: price moved more than the collar from the reference price: HOLD")
        out, kind = a.copy(), "hold"
    alpha = 1.0
    if out is None:
        q = p
        if breaker:
            blo, bhi = np.minimum(0.0, a), np.maximum(0.0, a)
            bad = (p < blo - TOL * np.maximum(1.0, np.abs(blo))) | (p > bhi + TOL * np.maximum(1.0, np.abs(bhi)))
            q = np.where(bad, np.minimum(np.maximum(p, blo), bhi), p)
        w1, fl = clip_linear(q, caps, lim.allow_short, gmax, nmax, U, _mutation)
        note(fl)
        if breaker and not np.array_equal(q, p):
            reasons.append("breaker: increase/flip of risk removed")
        out = w1
        if L is not None and portfolio_risk(R, w1, lim.var_method, lim.var_p) > _var_ok(L):
            d = w1 - a
            lo, hi = 0.0, 1.0
            for _ in range(80):
                if hi - lo <= lim.alpha_tol:
                    break
                mid = 0.5 * (lo + hi)
                if portfolio_risk(R, a + mid * d, lim.var_method, lim.var_p) <= _var_ok(L):
                    lo = mid
                else:
                    hi = mid
            alpha = lo
            out = a + alpha * d
            rules["var"] = "clipped"
            reasons.append(f"var: change scaled by alpha={alpha:.6g} (tol {lim.alpha_tol:g}) to meet {lim.var_method} <= {L:.5g}")
        if lim.max_order_frac is not None and (np.abs(out - w_cur) > lim.max_order_frac + TOL).any():
            rules["order_size"] = "rejected"
            reasons.append(f"order size: a weight change exceeds {lim.max_order_frac:g} of equity: proposal rejected, HOLD")
            out, kind, alpha = a.copy(), "hold", 0.0
    if L is not None:
        risk_after = portfolio_risk(R, out, lim.var_method, lim.var_p)
    viol = violations(out, w_cur, lim, R, dd)
    failsafe = False
    if viol and _mutation is None:
        failsafe = True
        out = np.zeros(n)
        kind = "hold"
        reasons.append(f"FAILSAFE: internal check found {viol}; flattened to zero")
        viol = violations(out, w_cur, lim, R, dd)
    if kind != "hold":
        kind = "pass" if np.array_equal(out, p) else "clipped"
    return GateResult(out, True, kind, rules, reasons, violations_remaining=bool(viol), breaker_active=bool(breaker), drawdown=dd,
                      alpha=alpha, beta=beta, risk_before=risk_before, risk_after=risk_after, failsafe=failsafe)


# --------------------------------------------------------------------------------------------- share-count / order helpers
def state_from_shares(shares, prices, cash, hwm, ref_prices=None, returns=None) -> AccountState:
    """Build an ``AccountState`` from share counts: equity = cash + shares.prices, weights = shares*prices/equity.

    Malformed numbers are passed through as NaN so that ``gate`` rejects them with a reason (no exception).
    """
    errs: list = []
    s, pr = _arr(shares, "shares", errs), _arr(prices, "prices", errs)
    if errs or s is None or pr is None or s.shape != pr.shape or s.ndim != 1:
        return AccountState(np.array([np.nan]), float("nan"), _num(hwm), np.array([np.nan]), ref_prices, returns)
    eq = _num(cash) + float(np.sum(s * pr))
    w = s * pr / eq if math.isfinite(eq) and eq > 0 else np.full_like(s, np.nan)
    return AccountState(w, eq, _num(hwm), pr, ref_prices, returns)


def shares_from_weights(w, equity: float, prices) -> np.ndarray:
    """Target shares = w * equity / price (fractional shares; rounding to lots is the broker layer's job)."""
    return np.asarray(w, dtype=float) * float(equity) / np.asarray(prices, dtype=float)


def gate_order(state: AccountState, limits: Limits, asset: int, target_shares: float, limit_price: float | None = None) -> GateResult:
    """Gate a single order 'set asset ``asset`` to ``target_shares``' (all other positions unchanged).

    Fat-finger checks: ``limit_price`` must be finite, > 0 and within ``limits.price_collar`` of the current price, else the
    order is rejected and the gate holds (kind 'hold'); order size is checked by ``limits.max_order_frac``.
    """
    errs: list = []
    w = _arr(state.weights, "state.weights", errs)
    pr = _arr(state.prices, "state.prices", errs)
    if errs or w is None or pr is None or w.ndim != 1 or not (0 <= int(asset) < w.size) or pr.shape != w.shape:
        return GateResult(None, False, "invalid", {"input_validation": "rejected"}, errs or ["bad asset index/shape"])
    ts = _num(target_shares)
    if not math.isfinite(ts):
        return GateResult(None, False, "invalid", {"input_validation": "rejected"}, ["target_shares: NaN/inf"])
    eq = _num(state.equity)
    p = w.copy()
    if math.isfinite(eq) and eq > 0 and np.isfinite(pr).all() and (pr > 0).all():
        p[int(asset)] = ts * pr[int(asset)] / eq
    res = gate(state, limits, p)
    if limit_price is not None and res.accepted:
        lp = _num(limit_price)
        bad = not math.isfinite(lp) or lp <= 0
        if not bad and limits.price_collar is not None:
            bad = abs(lp / pr[int(asset)] - 1.0) > limits.price_collar
        if bad:
            hold = gate(state, limits, w)
            hold.rules["price_collar"] = "rejected"
            hold.reasons.append("order limit price missing/invalid or outside the collar: order rejected, HOLD")
            hold.kind = "hold" if hold.accepted else hold.kind
            return hold
    return res
