"""No-U-Turn Sampler with MULTINOMIAL trajectory sampling (not slice sampling).

Implementation notes (own code, following the structure of Betancourt 2017 and the Stan implementation):

* Trajectories are built by iterative doubling.  Each node has weight w = exp(H0 - H) where H0 is the energy of
  the initial point; the next state is drawn from the multinomial over all nodes of the trajectory.  Inside a
  sub-tree the draw is uniform-multinomial; at the top level progressive sampling is *biased* towards the new
  sub-tree (accept it with probability min(1, W_new / W_old)).  Slice sampling (Hoffman & Gelman) is not
  implemented.
* Termination uses the generalised no-U-turn criterion on the summed momentum rho of a (sub)tree:
  rho . M^{-1} p_end > 0 at both ends, plus the two "extended" checks across the merge of two sub-trees.
* A transition is divergent if H - H0 > 1000 or non-finite; the sub-tree is discarded and the draw stays valid.
* Per-transition statistics: mean Metropolis acceptance over trajectory nodes (used by dual averaging), number of
  leapfrog steps, tree depth, divergence flag, and the Hamiltonian at the drawn state (for E-BFMI).

Warmup (dual-averaging step size, windowed diagonal or dense metric) is shared with :mod:`axiom.bayes.hmc`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .hmc import DIVERGENCE_THRESHOLD, Metric, SampleResult, adaptive_driver


@dataclass
class _Node:
    q: np.ndarray
    p: np.ndarray
    lp: float
    grad: np.ndarray


@dataclass
class _Tree:
    left: _Node
    right: _Node
    sample: _Node
    sample_H: float
    logw: float
    rho: np.ndarray
    p_left: np.ndarray
    p_right: np.ndarray
    ps_left: np.ndarray  # M^{-1} p at left end
    ps_right: np.ndarray
    n: int
    ok: bool
    diverged: bool
    sum_accept: float


def _no_uturn(ps_l, ps_r, rho) -> bool:
    return bool(ps_r @ rho > 0.0 and ps_l @ rho > 0.0)


def _logaddexp(a: float, b: float) -> float:
    return float(np.logaddexp(a, b))


def _merge(L: _Tree, R: _Tree, rng) -> _Tree:
    """Merge a left tree and an adjacent right tree (R follows L in forward time)."""
    logw = _logaddexp(L.logw, R.logw)
    take_R = rng.random() < math.exp(R.logw - logw)
    sample, sH = (R.sample, R.sample_H) if take_R else (L.sample, L.sample_H)
    rho = L.rho + R.rho
    ok = L.ok and R.ok
    if ok:
        ok = _no_uturn(L.ps_left, R.ps_right, rho)
        ok = ok and _no_uturn(L.ps_left, R.ps_left, L.rho + R.p_left)
        ok = ok and _no_uturn(L.ps_right, R.ps_right, R.rho + L.p_right)
    return _Tree(
        L.left, R.right, sample, sH, logw, rho, L.p_left, R.p_right, L.ps_left, R.ps_right,
        L.n + R.n, ok, L.diverged or R.diverged, L.sum_accept + R.sum_accept,
    )  # fmt: skip


class _Builder:
    def __init__(self, target, metric: Metric, rng, H0: float):
        self.target, self.metric, self.rng, self.H0 = target, metric, rng, H0

    def leaf(self, node: _Node, eps: float) -> _Tree:
        m = self.metric
        p = node.p + 0.5 * eps * node.grad
        q = node.q + eps * m.velocity(p)
        lp, g = self.target(q)
        p = p + 0.5 * eps * g
        H = -lp + m.kinetic(p)
        new = _Node(q, p, lp, g)
        if not np.isfinite(H) or H - self.H0 > DIVERGENCE_THRESHOLD:
            ps = m.velocity(p)
            return _Tree(new, new, new, np.inf, -np.inf, p.copy(), p, p, ps, ps, 1, False, True, 0.0)
        ps = m.velocity(p)
        acc = min(1.0, math.exp(min(0.0, self.H0 - H)))
        return _Tree(new, new, new, H, self.H0 - H, p.copy(), p, p, ps, ps, 1, True, False, acc)

    def build(self, start: _Node, depth: int, direction: int, eps: float) -> _Tree:
        """Sub-tree of 2^depth nodes grown from ``start`` in the given time direction (+1 / -1)."""
        if depth == 0:
            return self.leaf(start, direction * eps)
        t1 = self.build(start, depth - 1, direction, eps)
        if not t1.ok:
            return t1
        t2 = self.build(t1.right if direction > 0 else t1.left, depth - 1, direction, eps)
        if direction > 0:
            return _merge(t1, t2, self.rng)
        return _merge(t2, t1, self.rng)  # backward: the later-built tree lies to the left in time


def nuts_transition_factory(target, max_depth: int = 10):
    def transition(q, lp, g, eps, met: Metric, rng):
        p0 = met.draw_momentum(rng)
        H0 = -lp + met.kinetic(p0)
        root = _Node(q.copy(), p0, lp, g)
        b = _Builder(target, met, rng, H0)
        ps0 = met.velocity(p0)
        tree = _Tree(root, root, root, H0, 0.0, p0.copy(), p0, p0, ps0, ps0, 1, True, False, 0.0)
        depth = 0
        while depth < max_depth:
            direction = 1 if rng.random() < 0.5 else -1
            start = tree.right if direction > 0 else tree.left
            sub = b.build(start, depth, direction, eps)
            if sub.diverged or not sub.ok:
                tree.sum_accept += sub.sum_accept
                tree.n += sub.n
                tree.diverged = tree.diverged or sub.diverged
                depth += 1
                break
            # biased progressive sampling at the top level
            if sub.logw > tree.logw or rng.random() < math.exp(sub.logw - tree.logw):
                new_sample, new_H = sub.sample, sub.sample_H
            else:
                new_sample, new_H = tree.sample, tree.sample_H
            if direction > 0:
                merged = _merge(tree, sub, rng)
            else:
                merged = _merge(sub, tree, rng)
            merged.sample, merged.sample_H = new_sample, new_H
            tree = merged
            depth += 1
            if not tree.ok:
                break
        n_steps = tree.n - 1
        acc = tree.sum_accept / max(n_steps, 1)
        s = tree.sample
        return (
            s.q,
            s.lp,
            s.grad,
            dict(accept=acc, n_leapfrog=n_steps, divergent=tree.diverged, energy=tree.sample_H, depth=depth),
        )

    return transition


def nuts(
    target,
    q0: np.ndarray,
    n_samples: int,
    n_warmup: int = 500,
    seed: int = 0,
    metric: str = "diag",
    delta: float = 0.8,
    max_depth: int = 10,
    init_eps: float | None = None,
    init_inv_metric: np.ndarray | None = None,
) -> SampleResult:
    """NUTS (multinomial sampling) with dual-averaging step size and windowed diag/dense metric adaptation."""
    rng = np.random.default_rng(seed)
    r = adaptive_driver(
        nuts_transition_factory(target, max_depth),
        target,
        q0,
        n_samples,
        n_warmup,
        rng,
        metric,
        delta,
        init_eps,
        name=f"nuts_{metric}",
        init_inv_metric=init_inv_metric,
    )
    r.extra["max_depth"] = max_depth
    r.extra["n_max_depth_hits"] = int(np.sum(r.treedepth >= max_depth))
    return r
