"""Z3 verification of the LINEAR CORE of the risk gate (``axiom.risk.gate.clip_linear`` + the breaker projection).

What is modelled (exact real arithmetic, no tolerance, n assets, n fixed per solver call; the proofs are run for n = 3 (headline)
and n = 2..6 (scaling study)):

  inputs   p_i (proposal), a_i (anchor = current position after forced de-risking), caps m_i >= 0, G >= 0 (min of gross and
           leverage caps), N >= 0 (net cap), f <= 1 (effective cash floor), allow_short (bool), dd, lim (drawdown, threshold).
           Precondition PRE:  m_i >= 0, G >= 0, N >= 0, f <= 1 and U := min(N, 1 - f) >= 0.
  function out = core(p) = [breaker projection onto [min(0,a_i), max(0,a_i)] if dd > lim]
                           -> short ban -> per-asset clip -> gross scale G/S -> net/cash scale (exactly the Python code).
  proved   (each as "negation is UNSAT" under PRE):
    POST_short   not allow_short  =>  out_i >= 0
    POST_cap     |out_i| <= m_i
    POST_gross   sum |out_i| <= G          (this includes the leverage cap: leverage = gross / equity)
    POST_net     |sum out_i| <= N
    POST_cash    1 - sum out_i >= f        (cash floor)
    POST_breaker dd > lim  =>  out_i between 0 and a_i  (no new risk, no sign flip)
    SHRINK       |out_i| <= |p_i| and out_i * p_i >= 0   (clipping only shrinks, never flips)
    IDEMPOT      core(core(p)) = core(p), proved DIRECTLY (nested query) for n <= 2 in the benchmark (n=3 takes 39 s unloaded and timed out at 60 s under CPU contention); for larger n idempotence follows
                 logically from the conjunction of the POST_* properties (= compliance of core(p)) + EXACT (core(p) is compliant, and core is the identity on compliant inputs)
    EXACT        (p satisfies every limit and the breaker condition)  =>  core(p) = p   (no-op on compliant proposals)
  The gross and net steps multiply by ratios of sums (G/S, (U+M)/P), so the model is in nonlinear real arithmetic (QF_NRA,
  decided by Z3's nlsat); every proof below still terminates with a definite answer.  "Linear" refers to the constraint set
  (a convex polytope), not to the solver theory.

What is NOT covered (and is not proven anywhere): the post-trade VaR/ES scaling (R7: a quantile / sqrt nonlinear step, tested by
hypothesis only); the order-size and price-collar holds (R8); the failsafe (R9); input validation (R1); IEEE-754 floating-point
rounding (the Python code uses a 1e-9 relative tolerance, the model has none, and the link between model and code is by
construction + test, NOT by a verified compiler); the number of assets other than the n instantiated; share-count integrality.

MUTANTS: ``build(..., mutation=...)`` builds deliberately broken variants (the same names as ``axiom.risk.gate.MUTATIONS``);
``prove_all`` must find a counterexample for each (a model of inputs violating a property).
"""

from __future__ import annotations

import time

import z3

MUTATIONS = ("drop_cash_floor", "breaker_ge", "gross_offbyone", "short_sign", "net_lower_missing", "cap_pos_only")
PROPERTIES = ("POST_short", "POST_cap", "POST_gross", "POST_net", "POST_cash", "POST_breaker", "SHRINK", "EXACT", "IDEMPOT")
DIRECT_IDEMPOT_MAX_N = 2  # direct IDEMPOT is a nested (core o core) NRA query: seconds at n=2, 39-60+ s at n=3 (load dependent), worse beyond
BIGM = z3.RealVal(1000000)


def _abs(x):
    return z3.If(x >= 0, x, -x)


def _min(x, y):
    return z3.If(x <= y, x, y)


def _max(x, y):
    return z3.If(x >= y, x, y)


class Model:
    def __init__(self, n: int, mutation: str | None = None):
        if mutation is not None and mutation not in MUTATIONS:
            raise ValueError(mutation)
        self.n, self.mut = n, mutation
        R = z3.Real
        self.p = [R(f"p{i}") for i in range(n)]
        self.a = [R(f"a{i}") for i in range(n)]
        self.m = [R(f"m{i}") for i in range(n)]
        self.G, self.N, self.f = R("G"), R("N"), R("f")
        self.dd, self.lim = R("dd"), R("lim")
        self.short = z3.Bool("allow_short")
        self.U = _min(self.N, 1 - self.f)
        self.pre = z3.And(*[mi >= 0 for mi in self.m], self.G >= 0, self.N >= 0, self.f <= 1, self.U >= 0, self.dd >= 0, self.lim > 0)

    def breaker(self):
        return self.dd >= self.lim if self.mut == "breaker_ge" else self.dd > self.lim

    def core(self, p):
        n, mut = self.n, self.mut
        U = self.N if mut == "drop_cash_floor" else self.U
        w = [z3.If(self.breaker(), _min(_max(p[i], _min(z3.RealVal(0), self.a[i])), _max(z3.RealVal(0), self.a[i])), p[i]) for i in range(n)]
        if mut == "short_sign":
            w = [z3.If(self.short, x, z3.If(x > 0, z3.RealVal(0), x)) for x in w]
        else:
            w = [z3.If(self.short, x, z3.If(x < 0, z3.RealVal(0), x)) for x in w]
        lo = [z3.If(self.short, (-BIGM if mut == "cap_pos_only" else -self.m[i]), z3.RealVal(0)) for i in range(n)]
        w = [_min(_max(w[i], lo[i]), self.m[i]) for i in range(n)]
        S = sum((_abs(x) for x in (w[:-1] if mut == "gross_offbyone" else w)), z3.RealVal(0))
        sc = z3.If(S > self.G, self.G / S, z3.RealVal(1))
        w = [x * sc for x in w]
        P = sum((z3.If(x > 0, x, z3.RealVal(0)) for x in w), z3.RealVal(0))
        M = sum((z3.If(x < 0, -x, z3.RealVal(0)) for x in w), z3.RealVal(0))
        net = P - M
        up = z3.If(P > 0, (U + M) / P, z3.RealVal(1))
        dn = z3.If(M > 0, (P + self.N) / M, z3.RealVal(1))
        lower = z3.BoolVal(False) if mut == "net_lower_missing" else net < -self.N
        return [z3.If(net > U, z3.If(x > 0, x * up, x), z3.If(lower, z3.If(x < 0, x * dn, x), x)) for x in w]

    def compliant(self, p):
        """Specification-level compliance of a proposal (independent of the implementation's control flow)."""
        n = self.n
        parts = [z3.Implies(z3.Not(self.short), p[i] >= 0) for i in range(n)]
        parts += [_abs(p[i]) <= self.m[i] for i in range(n)]
        parts += [sum((_abs(x) for x in p), z3.RealVal(0)) <= self.G, _abs(sum(p, z3.RealVal(0))) <= self.N, 1 - sum(p, z3.RealVal(0)) >= self.f]
        parts += [z3.Implies(self.dd > self.lim, z3.And(_min(z3.RealVal(0), self.a[i]) <= p[i], p[i] <= _max(z3.RealVal(0), self.a[i])))
                  for i in range(n)]
        return z3.And(*parts)

    def prop(self, name: str):
        """Return the formula whose NEGATION is checked (the property must hold under ``pre``)."""
        n, p = self.n, self.p
        o = self.core(p)
        so = sum(o, z3.RealVal(0))
        if name == "POST_short":
            return z3.Implies(z3.Not(self.short), z3.And(*[x >= 0 for x in o]))
        if name == "POST_cap":
            return z3.And(*[_abs(o[i]) <= self.m[i] for i in range(n)])
        if name == "POST_gross":
            return sum((_abs(x) for x in o), z3.RealVal(0)) <= self.G
        if name == "POST_net":
            return _abs(so) <= self.N
        if name == "POST_cash":
            return 1 - so >= self.f
        if name == "POST_breaker":
            return z3.Implies(self.dd > self.lim, z3.And(*[z3.And(_min(z3.RealVal(0), self.a[i]) <= o[i], o[i] <= _max(z3.RealVal(0), self.a[i]))
                                                          for i in range(n)]))
        if name == "SHRINK":
            return z3.And(*[z3.And(_abs(o[i]) <= _abs(p[i]), o[i] * p[i] >= 0) for i in range(n)])
        if name == "IDEMPOT":
            o2 = self.core(o)
            return z3.And(*[o2[i] == o[i] for i in range(n)])
        if name == "EXACT":
            return z3.Implies(self.compliant(p), z3.And(*[o[i] == p[i] for i in range(n)]))
        raise KeyError(name)


def check(n: int, name: str, mutation: str | None = None, timeout_ms: int = 120000) -> dict:
    """Prove ``name`` for n assets: asserts PRE and NOT(prop); 'proved' iff UNSAT, 'counterexample' iff SAT."""
    mdl = Model(n, mutation)
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(mdl.pre, z3.Not(mdl.prop(name)))
    t0 = time.perf_counter()
    r = s.check()
    dt = time.perf_counter() - t0
    out = {"n": n, "property": name, "mutation": mutation, "seconds": dt, "n_assertions": len(s.assertions())}
    if r == z3.unsat:
        out["result"] = "proved"
    elif r == z3.sat:
        out["result"] = "counterexample"
        m = s.model()
        out["model"] = {str(d): str(m[d]) for d in m.decls()}
    else:
        out["result"] = "unknown"
        out["reason"] = s.reason_unknown()
    return out


def model_size(n: int) -> dict:
    """Size of the formula for the whole property set (number of AST nodes of the conjunction of all properties + variables)."""
    mdl = Model(n)
    seen: set = set()
    stack = [z3.And(mdl.pre, *[z3.Not(mdl.prop(k)) for k in PROPERTIES])]
    nodes = 0
    while stack:
        e = stack.pop()
        if e.get_id() in seen:
            continue
        seen.add(e.get_id())
        nodes += 1
        stack.extend(e.children())
    return {"n": n, "dag_nodes": nodes, "real_vars": 3 * n + 5, "bool_vars": 1}


def prove_all(n: int = 3, mutation: str | None = None, timeout_ms: int = 120000, direct_idempotence: bool | None = None) -> list:
    """Check every property (direct IDEMPOT only for n <= DIRECT_IDEMPOT_MAX_N unless forced)."""
    direct = (n <= DIRECT_IDEMPOT_MAX_N) if direct_idempotence is None else direct_idempotence
    return [check(n, k, mutation, timeout_ms) for k in PROPERTIES if k != "IDEMPOT" or direct]
