"""2-D Ising and q-state Potts models on an L x L periodic lattice (J = 1, k_B = 1).

MODEL ANALOGY ONLY.  Spins stand for liquidity providers (-1) vs aggressive takers (+1), the temperature T for a
stand-in of macro uncertainty, the field h for a news / order-flow imbalance.  Nothing here is calibrated to, or
evidence about, real markets.

Math
----
Ising:  H = -J sum_<ij> s_i s_j - h sum_i s_i,  s_i = +-1,  weight exp(-H/T).
Potts:  H = -J sum_<ij> delta(s_i, s_j),         s_i in {0..q-1}.

Algorithms (all vectorised in numpy; arrays have shape (..., L, L) so many independent replicas / temperatures
are updated at once; ``T`` and ``h`` may be scalars or arrays of shape ``batch``):

* ``metropolis_sweep``   checkerboard single-spin Metropolis (exact for even L: same-colour sites do not interact).
* ``metropolis_sweep_sequential``  pure-python lexicographic Metropolis, any L >= 3; slow reference implementation.
* ``sw_sweep``           Swendsen-Wang: bond (i,j) with s_i = s_j is activated with p = 1 - exp(-2J/T) (Ising)
                         or 1 - exp(-J/T) (Potts); clusters = connected components (scipy.sparse.csgraph).
                         Ising with field: each cluster C is set to sigma = +-1 with probability
                         exp(sigma h |C| / T) / (2 cosh(h |C| / T)) (valid heat-bath on cluster variables).
                         Potts (h = 0): each cluster gets a uniformly random colour.

Exact references used for validation: brute-force enumeration (``exact_ising``, ``exact_potts``) and Onsager's
solution (``TC_ISING``, ``onsager_magnetization``, ``onsager_energy``).  Statistical tools: ``tau_int`` (Sokal
windowed integrated autocorrelation time), ``block_stats``/jackknife in ``ising_stats``, ``wls_loglog`` and
``binder_crossings``.

Limits: finite L (rounding of the transition, corrections to scaling); checkerboard needs even L; cluster
dynamics are an *algorithm*, not a physical time evolution; only equilibrium (or Metropolis "dynamics") is modelled.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.special import ellipk, expit

TC_ISING = 2.0 / np.log(1.0 + np.sqrt(2.0))  # Onsager, J = 1, k_B = 1: 2.2691853...
TC_POTTS3 = 1.0 / np.log(1.0 + np.sqrt(3.0))  # exact q=3 Potts critical point (self-duality): 0.99497...
E_CRIT_ISING = -np.sqrt(2.0)  # exact energy per spin of the infinite lattice at Tc


# ----------------------------------------------------------------------------- exact / analytic results
def onsager_magnetization(T):
    """Spontaneous magnetisation per spin of the infinite lattice: (1 - sinh(2/T)^-4)^(1/8) for T<Tc, else 0."""
    T = np.asarray(T, dtype=float)
    if np.any(T <= 0):
        raise ValueError("T must be positive")
    out = np.zeros_like(T)
    low = T < TC_ISING
    if np.any(low):
        two_k = 2.0 / T[low]
        with np.errstate(over="ignore"):
            sinh4_inv = np.where(two_k > 180.0, 0.0, np.sinh(two_k) ** -4)
        out[low] = np.maximum(0.0, 1.0 - sinh4_inv) ** 0.125
    return out if out.ndim else float(out)


def onsager_energy(T):
    """Exact energy per spin (h = 0, infinite lattice): -coth(2K)[1 + (2/pi)(2 tanh^2(2K) - 1) K1(kappa)]."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    if np.any(T <= 0):
        raise ValueError("T must be positive")
    e = np.empty_like(T)
    ultra_low = T < 0.003
    e[ultra_low] = -2.0
    if np.any(~ultra_low):
        Ts = T[~ultra_low]
        K = 1.0 / Ts
        t = np.tanh(2 * K)
        # 2 sinh(2K) / cosh^2(2K) = 2 tanh(2K) / cosh(2K), overflow-safe for large K
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            inv_cosh = np.where(2 * K > 700.0, 0.0, 1.0 / np.cosh(2 * K))
            kappa = 2.0 * t * inv_cosh
            es = -(1.0 / t) * (1.0 + (2.0 / np.pi) * (2 * t**2 - 1.0) * ellipk(kappa**2))
        at_tc = np.isclose(Ts, TC_ISING, rtol=0, atol=1e-12)  # (2t^2-1) K1 -> 0: limit is -sqrt(2)
        es[at_tc] = E_CRIT_ISING
        e[~ultra_low] = es
    return e if e.size > 1 else float(e[0])


def exact_ising(L: int, T: float, h: float = 0.0, J: float = 1.0) -> dict:
    """Brute-force canonical averages for an L x L periodic Ising lattice (L <= 5): per-spin e = <H>/N (field
    term included), <|m|>, <m^2>, <m^4>, specific heat per spin."""
    N = L * L
    if not 2 <= L <= 5:
        raise ValueError("exact enumeration supports 2 <= L <= 5")
    bits = (np.arange(2**N)[:, None] >> np.arange(N)) & 1
    s = (2 * bits - 1).astype(np.int8).reshape(-1, L, L)
    bond = (s * np.roll(s, 1, 1)).sum((1, 2)) + (s * np.roll(s, 1, 2)).sum((1, 2))
    M = s.sum((1, 2)).astype(float)
    E = -J * bond - h * M
    w = np.exp(-(E - E.min()) / T)
    Z = w.sum()
    avg = lambda x: float((w * x).sum() / Z)  # noqa: E731
    m = M / N
    e, e2 = avg(E), avg(E**2)
    return dict(e=e / N, absm=avg(np.abs(m)), m2=avg(m**2), m4=avg(m**4), c=(e2 - e**2) / (T**2 * N))


def exact_potts(L: int, q: int, T: float, J: float = 1.0) -> dict:
    """Brute-force averages for the periodic L x L q-state Potts model (q^(L^2) <= 2e6): per-spin e and <m>,
    with the order parameter m = (q max_k n_k / N - 1)/(q - 1)."""
    N = L * L
    if q**N > 2_000_000:
        raise ValueError("lattice too large for enumeration")
    idx = np.arange(q**N)
    s = ((idx[:, None] // q ** np.arange(N)) % q).astype(np.int8).reshape(-1, L, L)
    nb = (s == np.roll(s, 1, 1)).sum((1, 2)) + (s == np.roll(s, 1, 2)).sum((1, 2))
    E = -J * nb.astype(float)
    counts = np.stack([(s == k).sum((1, 2)) for k in range(q)], 1)
    m = (q * counts.max(1) / N - 1.0) / (q - 1.0)
    w = np.exp(-(E - E.min()) / T)
    Z = w.sum()
    return dict(e=float((w * E).sum() / Z / N), m=float((w * m).sum() / Z), m2=float((w * m**2).sum() / Z))


# ----------------------------------------------------------------------------- state / observables
def _bc(x, ndim: int) -> np.ndarray:
    """Broadcast a scalar or batch array against spins of shape batch + (L, L)."""
    x = np.asarray(x, dtype=float)
    return x.reshape(x.shape + (1, 1)) if x.ndim else x


def init_spins(L: int, batch: int | tuple = 1, q: int = 2, init: str = "hot", rng=None, potts: bool = False) -> np.ndarray:
    """Spins as int8 array (batch..., L, L). Ising (default): +-1; Potts (potts=True): 0..q-1 (q=2 allowed).
    init: 'hot' | 'cold'."""
    ising = not potts
    shape = (batch,) if isinstance(batch, int) else tuple(batch)
    shape = shape + (L, L)
    if init == "cold":
        return np.ones(shape, np.int8) if ising else np.zeros(shape, np.int8)
    if init != "hot":
        raise ValueError("init must be 'hot' or 'cold'")
    rng = rng or np.random.default_rng()
    if ising:
        return (2 * rng.integers(0, 2, shape) - 1).astype(np.int8)
    return rng.integers(0, q, shape).astype(np.int8)


def ising_energy(s: np.ndarray, h=0.0, J: float = 1.0) -> np.ndarray:
    """Energy per spin (field term included) for each lattice in the batch."""
    bond = (s * np.roll(s, 1, -1)).sum((-1, -2), dtype=np.int64) + (s * np.roll(s, 1, -2)).sum((-1, -2), dtype=np.int64)
    n = s.shape[-1] * s.shape[-2]
    M = s.sum((-1, -2), dtype=np.int64)
    return (-J * bond - np.asarray(h, float) * M) / n


def ising_magnetization(s: np.ndarray) -> np.ndarray:
    """Signed magnetisation per spin ('net liquidity imbalance')."""
    return s.mean((-1, -2))


def potts_energy(s: np.ndarray, J: float = 1.0) -> np.ndarray:
    nb = (s == np.roll(s, 1, -1)).sum((-1, -2), dtype=np.int64) + (s == np.roll(s, 1, -2)).sum((-1, -2), dtype=np.int64)
    return -J * nb / (s.shape[-1] * s.shape[-2])


def potts_order(s: np.ndarray, q: int) -> np.ndarray:
    if q < 2:
        raise ValueError("q must be >= 2")
    n = s.shape[-1] * s.shape[-2]
    mx = np.max([(s == k).sum((-1, -2)) for k in range(q)], axis=0)
    return (q * mx / n - 1.0) / (q - 1.0)


# ----------------------------------------------------------------------------- Metropolis
_MASKS: dict[int, np.ndarray] = {}


def _checker(L: int) -> np.ndarray:
    if L not in _MASKS:
        ii, jj = np.indices((L, L))
        _MASKS[L] = ((ii + jj) % 2 == 0)
    return _MASKS[L]


def metropolis_sweep(s: np.ndarray, T, h=0.0, rng=None, J: float = 1.0, update: str = "metropolis") -> None:
    """One checkerboard single-spin sweep (in place; every spin proposed once).

    ``update="metropolis"`` requires an even square lattice with ``L >= 4`` (for ``L == 2``, periodic wrapping makes
    ``dE == 0`` flips deterministic under Metropolis, causing non-ergodic limit cycles); use ``update="glauber"``
    (heat-bath acceptance ``expit(-beta * dE)`` with ``dE == 0`` probability 0.5) for ergodic sampling at ``L == 2``
    or any even ``L >= 2``.
    """
    L = s.shape[-1]
    if L % 2 or s.shape[-2] != L:
        raise ValueError("checkerboard Metropolis needs an even square lattice; use metropolis_sweep_sequential")
    if update not in ("metropolis", "glauber"):
        raise ValueError("update must be 'metropolis' or 'glauber'")
    if update == "metropolis" and L < 4:
        raise ValueError("checkerboard Metropolis requires L >= 4 for ergodicity; use update='glauber' or sw_sweep for L=2")
    Tb = _bc(T, s.ndim)
    if np.any(Tb <= 0):
        raise ValueError("T must be positive")
    rng = rng or np.random.default_rng()
    beta = 1.0 / Tb
    hh = _bc(h, s.ndim)
    even = _checker(L)
    for mask in (even, ~even):
        nn = np.roll(s, 1, -1) + np.roll(s, -1, -1) + np.roll(s, 1, -2) + np.roll(s, -1, -2)
        dE = 2.0 * s * (J * nn + hh)
        if update == "glauber":
            prob = expit(-beta * dE)
        else:
            prob = np.where(dE <= 0.0, 1.0, np.exp(-np.clip(beta * dE, 0.0, 745.0)))
        flip = (rng.random(s.shape) < prob) & mask
        np.negative(s, out=s, where=flip)


def metropolis_sweep_sequential(s: np.ndarray, T: float, h: float = 0.0, rng=None, J: float = 1.0) -> None:
    """Reference single-lattice lexicographic Metropolis sweep (pure python, any L >= 3). In place."""
    if T <= 0:
        raise ValueError("T must be positive")
    rng = rng or np.random.default_rng()
    Lx, Ly = s.shape
    u = rng.random((Lx, Ly)).tolist()
    g = s.tolist()
    for i in range(Lx):
        for j in range(Ly):
            nn = g[(i + 1) % Lx][j] + g[i - 1][j] + g[i][(j + 1) % Ly] + g[i][j - 1]
            dE = 2.0 * g[i][j] * (J * nn + h)
            if dE <= 0 or (dE / T < 745.0 and u[i][j] < math.exp(-dE / T)):
                g[i][j] = -g[i][j]
    s[...] = g


# ----------------------------------------------------------------------------- Swendsen-Wang
def _sw_labels(s: np.ndarray, p, rng) -> tuple[int, np.ndarray]:
    """Activate bonds between equal neighbours with probability p; return (n_clusters, labels of shape s)."""
    n = s.size
    idx = np.arange(n, dtype=np.int32).reshape(s.shape)
    srcs, dsts = [], []
    for ax in (-1, -2):
        act = (s == np.roll(s, -1, ax)) & (rng.random(s.shape) < p)
        srcs.append(idx[act])
        dsts.append(np.roll(idx, -1, ax)[act])
    i, j = np.concatenate(srcs), np.concatenate(dsts)
    g = sparse.coo_matrix((np.ones(i.size, np.int8), (i, j)), shape=(n, n))
    ncl, lab = connected_components(g, directed=False)
    return ncl, lab.reshape(s.shape)


def sw_sweep(s: np.ndarray, T, h=0.0, rng=None, J: float = 1.0, q: int = 2, potts: bool = False) -> None:
    """One Swendsen-Wang update (in place). Default: Ising (+-1 spins, field h allowed); potts=True: q-state
    Potts with spins 0..q-1 (h must be 0)."""
    Tb = _bc(T, s.ndim)
    if np.any(Tb <= 0):
        raise ValueError("T must be positive")
    rng = rng or np.random.default_rng()
    if not potts:
        p = -np.expm1(-2.0 * J / Tb)
        ncl, lab = _sw_labels(s, p, rng)
        flat = lab.ravel()
        if np.any(np.asarray(h) != 0.0):
            size = np.bincount(flat, minlength=ncl)
            bh = np.zeros(ncl)
            bh[flat] = np.broadcast_to(_bc(h, s.ndim) / Tb, s.shape).ravel()
            pup = expit(2.0 * bh * size)
            new = np.where(rng.random(ncl) < pup, 1, -1).astype(np.int8)
        else:
            new = (2 * rng.integers(0, 2, ncl) - 1).astype(np.int8)
        s[...] = new[flat].reshape(s.shape)
    else:
        if np.any(np.asarray(h) != 0.0):
            raise ValueError("Potts cluster update implemented for h = 0 only")
        p = -np.expm1(-J / Tb)
        ncl, lab = _sw_labels(s, p, rng)
        new = rng.integers(0, q, ncl).astype(np.int8)
        s[...] = new[lab.ravel()].reshape(s.shape)


# ----------------------------------------------------------------------------- driver
def simulate(
    model: str,
    L: int,
    T,
    algo: str,
    n_therm: int,
    n_meas: int,
    rng: np.random.Generator,
    h=0.0,
    q: int = 3,
    init: str = "hot",
    J: float = 1.0,
) -> dict:
    """Run one independent chain per entry of T (shape (B,)). Returns time series e, m (signed for Ising,
    Potts order parameter for Potts), each of shape (n_meas, B), measured after every sweep."""
    T = np.atleast_1d(np.asarray(T, float))
    if np.any(T <= 0):
        raise ValueError("T must be positive")
    if model not in ("ising", "potts") or algo not in ("metropolis", "sw"):
        raise ValueError("model in {ising, potts}; algo in {metropolis, sw}")
    if model == "potts" and algo != "sw":
        raise ValueError("Potts is implemented with the cluster algorithm only")
    qq = 2 if model == "ising" else q
    s = init_spins(L, T.size, qq, init, rng, potts=model == "potts")
    hb = np.broadcast_to(np.asarray(h, float), T.shape).copy()

    def sweep():
        if algo == "metropolis":
            metropolis_sweep(s, T, hb, rng, J)
        else:
            sw_sweep(s, T, hb, rng, J, qq, potts=model == "potts")

    for _ in range(n_therm):
        sweep()
    e = np.empty((n_meas, T.size))
    m = np.empty((n_meas, T.size))
    for t in range(n_meas):
        sweep()
        if model == "ising":
            e[t], m[t] = ising_energy(s, hb, J), ising_magnetization(s)
        else:
            e[t], m[t] = potts_energy(s, J), potts_order(s, q)
    return dict(e=e, m=m, T=T, spins=s)


# ----------------------------------------------------------------------------- statistics
def tau_int(x: np.ndarray, c: float = 6.0) -> dict:
    """Sokal-windowed integrated autocorrelation time (in measurement steps) of x with shape (n,) or (n, R).
    The ACF is averaged over the R columns; the window W is the first W >= c * tau(W). ``ok`` is False if no
    such W exists below n/4 (series too short to trust). Per-column estimates give a spread."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n, R = x.shape
    if n < 4:
        return dict(tau=0.5, window=0, ok=False, err=float("nan"), per_replica=[0.5] * R)
    xc = x - x.mean(0)
    f = np.fft.rfft(xc, n=2 * n, axis=0)
    acov = np.fft.irfft(f * np.conj(f), axis=0)[:n] / np.arange(n, 0, -1)[:, None]

    def est(ac):
        if ac[0] == 0.0:
            return 0.5, 0, False
        rho = ac / ac[0]
        tau = 0.5 + np.cumsum(rho[1:])
        w = np.arange(1, n)
        ok = np.nonzero(w >= c * tau)[0]
        if ok.size == 0 or w[ok[0]] > n // 4:
            return float(tau[min(n // 4, n - 2)]), min(n // 4, n - 1), False
        return float(tau[ok[0]]), int(w[ok[0]]), True

    t_all, W, ok = est(acov.mean(1))
    per = [est(acov[:, r])[0] for r in range(R)]
    tau_val = max(t_all, 0.5)
    sem = float(np.std(per, ddof=1) / np.sqrt(R)) if R > 1 else float(tau_val * np.sqrt(2 * (2 * W + 1) / (n * R)))
    return dict(tau=tau_val, window=W, ok=bool(ok), err=sem, per_replica=per)


def block_stats(x: np.ndarray, nblocks: int = 20) -> tuple[float, float]:
    """Mean and blocking standard error (std of block means / sqrt(nblocks)); x of shape (n,)."""
    x = np.asarray(x, float)
    if nblocks < 2 or nblocks > x.size:
        raise ValueError(f"need 2 <= nblocks <= len(x) (got nblocks={nblocks}, len={x.size})")
    k = x.size // nblocks
    bm = x[: k * nblocks].reshape(nblocks, k).mean(1)
    return float(bm.mean()), float(bm.std(ddof=1) / np.sqrt(nblocks))


def ising_stats(m: np.ndarray, e: np.ndarray, T: float, L: int, nblocks: int = 20) -> dict:
    """Averages with jackknife errors from one chain (m, e of shape (n,)):
    <|m|>, <e>, Binder U = 1 - <m^4>/(3<m^2>^2), susceptibility chi = L^2 (<m^2> - <|m|>^2)/T,
    true susceptibility chi_true = L^2 (<m^2> - <m>^2)/T, and specific heat c_v = L^2 (<e^2> - <e>^2)/T^2."""
    if T <= 0:
        raise ValueError("T must be positive")
    n = m.size
    if nblocks < 2 or nblocks > n:
        raise ValueError(f"need 2 <= nblocks <= len(m) (got nblocks={nblocks}, len={n})")
    k = n // nblocks
    ms = m[: k * nblocks].reshape(nblocks, k)
    es = e[: k * nblocks].reshape(nblocks, k)
    m_signed = ms.mean(1)
    a = np.abs(ms).mean(1)
    m2 = (ms**2).mean(1)
    m4 = (ms**4).mean(1)
    ee = es.mean(1)
    e2 = (es**2).mean(1)

    def derived(m_, a_, m2_, m4_, e_, e2_):
        binder = 1.0 - m4_ / (3.0 * m2_**2) if m2_ > 0.0 else float("nan")
        chi = L * L * (m2_ - a_**2) / T
        chi_true = L * L * (m2_ - m_**2) / T
        c_v = L * L * (e2_ - e_**2) / (T * T)
        return binder, chi, chi_true, c_v

    full = derived(m_signed.mean(), a.mean(), m2.mean(), m4.mean(), ee.mean(), e2.mean())
    jk = []
    for i in range(nblocks):
        keep = np.arange(nblocks) != i
        jk.append(
            derived(
                m_signed[keep].mean(),
                a[keep].mean(),
                m2[keep].mean(),
                m4[keep].mean(),
                ee[keep].mean(),
                e2[keep].mean(),
            )
        )
    jk = np.array(jk)
    jerr = np.sqrt((nblocks - 1) / nblocks * ((jk - jk.mean(0)) ** 2).sum(0))
    se = lambda v: float(v.std(ddof=1) / np.sqrt(nblocks))  # noqa: E731
    return dict(
        absm=float(a.mean()),
        absm_err=se(a),
        e=float(ee.mean()),
        e_err=se(ee),
        binder=float(full[0]),
        binder_err=float(jerr[0]),
        chi=float(full[1]),
        chi_err=float(jerr[1]),
        chi_true=float(full[2]),
        chi_true_err=float(jerr[2]),
        c_v=float(full[3]),
        c_v_err=float(jerr[3]),
        m2=float(m2.mean()),
    )


def wls_loglog(L, y, sy) -> dict:
    """Weighted least squares of log y = a + slope log L. Errors on y -> sigma_log = sy/y. The slope error is the
    formal one multiplied by sqrt(max(1, chi2/dof)) so scatter beyond the stated errors inflates it."""
    x = np.log(np.asarray(L, float))
    yy = np.log(np.asarray(y, float))
    sg = np.asarray(sy, float) / np.asarray(y, float)
    W = 1.0 / sg**2
    A = np.stack([np.ones_like(x), x], 1)
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    beta = cov @ (A.T @ (W * yy))
    chi2 = float((W * (yy - A @ beta) ** 2).sum())
    dof = max(len(x) - 2, 1)
    infl = float(np.sqrt(max(1.0, chi2 / dof)))
    return dict(slope=float(beta[1]), slope_err=float(np.sqrt(cov[1, 1]) * infl), intercept=float(beta[0]),
                chi2=chi2, dof=len(x) - 2)


def peak_location(T: np.ndarray, y: np.ndarray, sy: np.ndarray, k: int = 2) -> tuple[float, float, float]:
    """Maximum of a noisy curve: quadratic fit to the 2k+1 points around the sampled maximum.
    Returns (T_peak, y_peak, y_peak_err) with the error from the fit covariance (weights 1/sy)."""
    j = int(np.argmax(y))
    lo, hi = max(0, j - k), min(len(T), j + k + 1)
    t, yy, ss = T[lo:hi], y[lo:hi], sy[lo:hi]
    t0 = t.mean()
    c, cov = np.polyfit(t - t0, yy, 2, w=1.0 / ss, cov="unscaled")
    if c[0] >= 0:  # not concave: fall back to sampled maximum
        return float(T[j]), float(y[j]), float(sy[j])
    tp = -c[1] / (2 * c[0])
    yp = np.polyval(c, tp)
    grad = np.array([tp**2, tp, 1.0])
    return float(tp + t0), float(yp), float(np.sqrt(grad @ cov @ grad))


def binder_crossings(grids: dict, n_boot: int = 300, seed: int = 0) -> list[dict]:
    """Crossing temperature of U_L1(T) and U_L2(T) for consecutive sizes. ``grids[L] = dict(T, binder,
    binder_err)``. Cubic-spline each curve, root of the difference inside the common T interval; the statistical
    error is a parametric bootstrap (U at each grid point redrawn ~ N(U, err)). Correlations are ignored."""
    from scipy.interpolate import CubicSpline

    rng = np.random.default_rng(seed)
    Ls = sorted(grids)
    out = []

    def root(f1, f2, lo, hi):
        t = np.linspace(lo, hi, 400)
        d = f2(t) - f1(t)
        mid = 0.5 * (lo + hi)
        candidates = []
        zeros = np.nonzero(d == 0.0)[0]
        if zeros.size:
            candidates.extend(float(t[z]) for z in zeros)
        sgn = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
        for i in sgn:
            candidates.append(float(brentq(lambda x: f2(x) - f1(x), t[i], t[i + 1])))
        if not candidates:
            return np.nan
        return float(min(candidates, key=lambda x: abs(x - mid)))

    for a, b in zip(Ls[:-1], Ls[1:]):
        ga, gb = grids[a], grids[b]
        Ta, Tb = np.asarray(ga["T"], float), np.asarray(gb["T"], float)
        lo, hi = max(Ta.min(), Tb.min()), min(Ta.max(), Tb.max())
        if lo >= hi:
            raise ValueError(f"no overlapping temperature interval for L={a} and L={b}: [{lo}, {hi}]")
        Ua, Ub = np.asarray(ga["binder"], float), np.asarray(gb["binder"], float)
        r0 = root(CubicSpline(Ta, Ua), CubicSpline(Tb, Ub), lo, hi)
        boots = []
        for _ in range(n_boot):
            ua = Ua + rng.standard_normal(Ua.size) * np.asarray(ga["binder_err"], float)
            ub = Ub + rng.standard_normal(Ub.size) * np.asarray(gb["binder_err"], float)
            r = root(CubicSpline(Ta, ua), CubicSpline(Tb, ub), lo, hi)
            if np.isfinite(r):
                boots.append(r)
        out.append(dict(L1=a, L2=b, Tc=float(r0), err=float(np.std(boots, ddof=1)) if len(boots) > 5 else float("nan"),
                        n_boot_ok=len(boots)))
    return out


# ----------------------------------------------------------------------------- dynamics experiments
def hysteresis_loop(L: int, T: float, h_max: float, n_steps: int, sweeps_per_step: int, replicas: int,
                    rng: np.random.Generator, init_sweeps: int = 100) -> dict:
    """Quasi-static field sweep h_max -> -h_max -> h_max with single-spin Metropolis dynamics, ``sweeps_per_step``
    sweeps at each field value, starting from the all-up state equilibrated at h_max. Returns h (n,) and m (n, R),
    where m is averaged over the sweeps spent at that field value (reduces single-snapshot thermal noise)."""
    s = init_spins(L, replicas, 2, "cold")
    for _ in range(init_sweeps):
        metropolis_sweep(s, T, h_max, rng)
    hs = np.concatenate([np.linspace(h_max, -h_max, n_steps + 1), np.linspace(-h_max, h_max, n_steps + 1)[1:]])
    m = np.empty((hs.size, replicas))
    for k, hv in enumerate(hs):
        acc = np.zeros(replicas)
        for _ in range(sweeps_per_step):
            metropolis_sweep(s, T, hv, rng)
            acc += ising_magnetization(s)
        m[k] = acc / sweeps_per_step
    return dict(h=hs, m=m)


def quench_series(L: int, T0: float, T1: float, n_pre: int, n_post: int, replicas: int, rng: np.random.Generator,
                  h: float = 0.0, init: str = "hot") -> dict:
    """Metropolis time series of m and e: ``n_pre`` sweeps at T0, then T is switched to T1 (sudden quench)."""
    s = init_spins(L, replicas, 2, init, rng)
    n = n_pre + n_post
    m = np.empty((n + 1, replicas))
    e = np.empty((n + 1, replicas))
    m[0], e[0] = ising_magnetization(s), ising_energy(s, h)
    for t in range(n):
        metropolis_sweep(s, T0 if t < n_pre else T1, h, rng)
        m[t + 1], e[t + 1] = ising_magnetization(s), ising_energy(s, h)
    return dict(t=np.arange(n + 1) - n_pre, m=m, e=e)
