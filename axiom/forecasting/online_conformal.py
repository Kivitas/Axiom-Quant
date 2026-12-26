"""Online conformal thresholds for a stream of scores: quantile tracking with an integrator, and decaying steps.

For scores s_t (for example ``|y_t - forecast_t|``, larger is worse) both rules issue a threshold q_t before s_t is seen, aim
at P(s_t > q_t) = alpha, and learn from err_t = 1{s_t > q_t}. The coverage statements below hold for every sequence of scores,
with no assumption of exchangeability. They concern the long-run average only, not coverage conditional on the present state.

References: Angelopoulos, Candes, Tibshirani, "Conformal PID Control" (arXiv 2307.16895); Angelopoulos, Barber, Bates, "Online
conformal prediction with decaying step sizes" (arXiv 2402.01139). There is no scorecaster (the D term of the PID paper).
"""

from __future__ import annotations

import math

import numpy as np

from .conformal import conformal_quantile


def _check(scores, alpha: float) -> np.ndarray:
    s = np.asarray(scores, float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return s


def tan_integrator(x: float, t: int, k_i: float, c_sat: float) -> float:
    """``k_i tan(x log(t) / (t c_sat))``; sign(x) inf once the argument reaches +-pi/2, and 0 when ``k_i`` is 0."""
    if k_i == 0.0:
        return 0.0
    arg = x * math.log(t) / (t * c_sat)
    if abs(arg) >= math.pi / 2:
        return math.copysign(math.inf, arg)
    return k_i * math.tan(arg)


def default_c_sat(horizon: int, delta: float = 0.01) -> float:
    """The paper's heuristic (2/pi)(ceil(log(T) delta) - 1/log T), positive for T >= 3."""
    if horizon < 3:
        raise ValueError("the c_sat heuristic needs a horizon of at least 3")
    lt = math.log(horizon)
    return (2.0 / math.pi) * (math.ceil(lt * delta) - 1.0 / lt)


def _pack(s: np.ndarray, q: np.ndarray, start: int, alpha: float, bound: float) -> dict:
    covered = np.full(s.size, np.nan)
    covered[start:] = s[start:] <= q[start:]
    return {"q": q, "covered": covered, "coverage": float(covered[start:].mean()), "target": 1.0 - alpha, "start": int(start),
            "n_scored": int(s.size - start), "n_infinite": int(np.isinf(q).sum()), "coverage_bound": float(bound)}


def conformal_pi(scores, alpha: float, eta: float | None = None, k_i: float | None = None, c_sat: float | None = None,
                 burn_in: int = 100, q1: float | None = None, horizon: int | None = None) -> dict:
    """Quantile tracking plus a saturating integrator (the PI part of conformal PID control).

        b_{t+1} = b_t + eta_t (err_t - alpha);   q_{t+1} = b_{t+1} + k_i tan(x_t log(t) / (t c_sat)),  x_t = sum_{i<=t}(err_i - alpha)

    t counts from the end of the burn-in. The integrator is added to the tracker b and not accumulated in it, so an infinite
    threshold is a one-step event: +inf covers for certain, -inf misses for certain, and b stays finite. ``n_infinite`` counts
    these steps. ``k_i=0`` switches the integrator off.

    The first ``burn_in`` scores are only used for defaults: ``q1`` = their conformal (1 - alpha) quantile (their maximum if
    there are too few), ``k_i`` = their largest absolute value. ``q`` and ``covered`` are NaN there. With ``burn_in=0``, ``eta``
    and ``k_i`` are required and ``q1`` defaults to 0. ``eta=None`` uses 0.1 times the largest absolute score among the last
    ``burn_in``, updated each step. ``c_sat=None`` uses ``default_c_sat(horizon)``, where ``horizon`` (default: the number of
    scored steps) is a planned length: fix it, or ``c_sat``, when the stream is extended over time.

    ``coverage_bound`` is a deterministic limit on |coverage - (1 - alpha)|: with the integrator (max(2, h) + 1)/T, where
    h = max_{2<=t<T} pi c_sat t / (2 log t), for scores of any size; without it and with a fixed ``eta``,
    (range of scores and q1 + eta)/(eta T); otherwise inf. It is often loose.
    """
    s = _check(scores, alpha)
    if burn_in != int(burn_in) or not 0 <= burn_in < s.size:
        raise ValueError(f"burn_in must be an integer in [0, {s.size})")
    burn_in = int(burn_in)
    if burn_in == 0 and (eta is None or k_i is None):
        raise ValueError("eta and k_i must be given when burn_in is 0")
    if eta is not None and not (math.isfinite(eta) and eta > 0):
        raise ValueError("eta must be positive")
    if k_i is not None and not (math.isfinite(k_i) and k_i >= 0):
        raise ValueError("k_i must be non-negative")
    if q1 is not None and not math.isfinite(q1):
        raise ValueError("q1 must be finite")
    head, n = s[:burn_in], s.size - burn_in
    if q1 is None:
        q1 = 0.0 if burn_in == 0 else min(conformal_quantile(head, 1.0 - alpha), float(head.max()))
    if k_i is None:
        k_i = float(np.abs(head).max())
    if c_sat is None:
        c_sat = 1.0 if k_i == 0 else default_c_sat(n if horizon is None else int(horizon))
    if not (math.isfinite(c_sat) and c_sat > 0):
        raise ValueError("c_sat must be positive")

    q = np.full(s.size, np.nan)
    a = np.abs(s)
    b, x = float(q1), 0.0
    q[burn_in] = b
    for t in range(1, n):  # outcome of scored step t, then the threshold of step t + 1
        i = burn_in + t - 1
        err = float(s[i] > q[i])
        x += err - alpha
        step = eta if eta is not None else 0.1 * float(a[i + 1 - burn_in:i + 1].max())
        b += step * (err - alpha)
        q[i + 1] = b + tan_integrator(x, t, k_i, c_sat)

    if k_i > 0:
        t = np.arange(2, n)
        h = float((math.pi * c_sat * t / (2.0 * np.log(t))).max()) if t.size else 0.0
        bound = (max(2.0, h) + 1.0) / n
    elif eta is not None:
        body = s[burn_in:]
        bound = (max(float(body.max()), q1) - min(float(body.min()), q1) + eta) / (eta * n)
    else:
        bound = math.inf
    return _pack(s, q, burn_in, alpha, bound)


def decaying_step_conformal(scores, alpha: float, eta0: float, epsilon: float = 0.1, q1: float = 0.0) -> dict:
    """Quantile tracking ``q_{t+1} = q_t + eta_t (err_t - alpha)`` with ``eta_t = eta0 t^(-1/2 - epsilon)``, 0 < epsilon < 1/2.

    ``eta0`` is in units of the score. For iid scores q_t converges to the 1 - alpha quantile, which a fixed step does not; the
    price is slower adaptation late in the sample. ``coverage_bound`` is (range of scores and q1 + eta_1)/(eta_T T), a
    deterministic limit on |coverage - (1 - alpha)| for every sequence.
    """
    s = _check(scores, alpha)
    if not (math.isfinite(eta0) and eta0 > 0):
        raise ValueError("eta0 must be positive")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 1/2)")
    if not math.isfinite(q1):
        raise ValueError("q1 must be finite")
    n = s.size
    eta = eta0 * np.arange(1, n + 1, dtype=float) ** (-0.5 - epsilon)
    q = np.empty(n)
    q[0] = q1
    for t in range(n - 1):
        q[t + 1] = q[t] + eta[t] * (float(s[t] > q[t]) - alpha)
    width = max(float(s.max()), q1) - min(float(s.min()), q1)
    return _pack(s, q, 0, alpha, (width + eta[0]) / (eta[-1] * n))
