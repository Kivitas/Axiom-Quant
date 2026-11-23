"""Phase 4: path signatures. Validation, synthetic model classification, real-data regime classification.

Records: ``sig_validation`` (synthetic), ``sig_synthetic_classification`` (synthetic), ``sig_real_regime`` (REAL).
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import i0
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.signatures import signature as S
from axiom.stochastic.heston import HestonParams
from axiom.stochastic.rough import RoughBergomi

DT = 1.0 / 252.0
SIGMA2_ANN = 0.04  # target annual variance for every generating model (one-step variance matched)

# =============================================================================================== validation


def _rw(B, L, d, seed):
    return np.cumsum(np.random.default_rng(seed).standard_normal((B, L, d)), axis=1)


def _timeit(f, reps=3):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def _time_sig(P, N):
    return _timeit(lambda: S.signature(P, N), 3)


def run_validation(quick: bool) -> dict:
    out: dict = {}
    err: dict[str, float] = {}
    # identity errors (max abs / relative), seeds fixed
    a = np.array([0.7, -1.3, 0.4])
    line = np.stack([np.zeros(3), a])[None]
    want = np.concatenate([S.tensor_exp(a, 4)[k].ravel() for k in range(4)])
    err["line_equals_exp_increment"] = float(np.abs(S.signature(line, 4)[0] - want).max())
    x, y = _rw(20, 30, 3, 1), _rw(20, 25, 3, 2)
    y = y - y[:, :1] + x[:, -1:]
    xy = np.concatenate([x, y[:, 1:]], axis=1)
    A, B, C = (S.signature(p, 4, flatten=False) for p in (x, y, xy))
    err["chen_identity"] = float(max(np.abs(c - p).max() for c, p in zip(C, S.tensor_mul(A, B))))
    n, r = 4000, 1.3
    th = np.linspace(0, 2 * np.pi, n + 1)
    circ = np.stack([r * np.cos(th), r * np.sin(th)], 1)[None]
    s2 = S.signature(circ, 2, flatten=False)[1][0].reshape(2, 2)
    area = 0.5 * (s2[0, 1] - s2[1, 0])
    out["circle"] = {
        "n": n,
        "r": r,
        "levy_area": float(area),
        "pi_r2": math.pi * r * r,
        "rel_err": float(abs(area / (math.pi * r * r) - 1)),
    }
    err["circle_area_rel"] = out["circle"]["rel_err"]
    rep = np.repeat(x, 3, axis=1)
    err["reparametrisation_repeat_points"] = float(np.abs(S.signature(x, 4) - S.signature(rep, 4)).max())
    loop = np.concatenate([x, x[:, -2::-1]], axis=1)
    err["path_then_reverse_is_trivial"] = float(np.abs(S.signature(loop, 4)).max())
    # tree-like excursion
    exc = _rw(20, 7, 3, 9)
    exc = exc - exc[:, :1]
    base = x[:, 10:11]
    y2 = np.concatenate([x[:, :11], base + exc[:, 1:], base + exc[:, -2::-1], x[:, 11:]], axis=1)
    err["tree_like_excursion"] = float(np.abs(S.signature(x, 4) - S.signature(y2, 4)).max())
    # shuffle identity
    lv = S.signature(x, 4, flatten=False)
    worst = 0.0
    for u, v in [((0,), (1,)), ((0, 1), (2,)), ((0, 1), (1, 0)), ((2,), (2, 0, 1)), ((1, 1), (0, 2))]:
        lhs = S.coefficient(lv, u, 3) * S.coefficient(lv, v, 3)
        rhs = sum(S.coefficient(lv, w, 3) for w in S.shuffle(u, v))
        worst = max(worst, float(np.max(np.abs(lhs - rhs) / (1 + np.abs(lhs)))))
    err["shuffle_product_relative"] = worst
    # scaling: S_k(c x) = c^k S_k(x)
    lv2 = S.signature(2.5 * x, 4, flatten=False)
    err["homogeneity_c_pow_k"] = float(
        max(np.abs(lv2[k] - 2.5 ** (k + 1) * lv[k]).max() / (1 + np.abs(lv2[k]).max()) for k in range(4))
    )
    # log-signature of a line
    pl = np.stack([np.zeros(2), a[:2], 2 * a[:2]])[None]
    ll = S.logsignature_levels(pl, 5)
    err["logsig_line_higher_levels"] = float(max(np.abs(l).max() for l in ll[1:]))
    # lyndon dims vs Witt
    out["witt_check"] = {
        f"d{d}N{N}": [len(S.lyndon_words(d, N)), S.logsig_dim(d, N)] for d in (2, 3, 4) for N in (3, 4)
    }
    # factorial decay
    xs = _rw(200, 60, 3, 5) * 0.2
    L = S.path_length(xs)
    nrm = S.level_norms(S.signature(xs, 8, flatten=False))
    bound = np.stack([L**k / math.factorial(k) for k in range(1, 9)], axis=1)
    out["factorial_decay"] = {
        "levels": list(range(1, 9)),
        "mean_norm": nrm.mean(0),
        "mean_bound": bound.mean(0),
        "max_ratio_norm_over_bound": float((nrm / bound).max()),
        "mean_length": float(L.mean()),
    }
    err["factorial_bound_max_ratio_minus_1"] = max(0.0, out["factorial_decay"]["max_ratio_norm_over_bound"] - 1)
    # kernel PDE
    ax = np.array([[0.0, 0.0], [0.6, 0.8]])
    out["kernel_pde_convergence"] = {
        "r": [4, 8, 16, 32],
        "abs_err": [abs(S.sig_kernel_pde(ax, ax, r) - i0(2.0)) for r in (4, 8, 16, 32)],
        "exact_I0_2": float(i0(2.0)),
    }
    xk, yk = _rw(1, 12, 2, 31)[0] * 0.15, _rw(1, 9, 2, 32)[0] * 0.15
    kt = float(S.sig_kernel_truncated(xk[None], yk[None], 12)[0, 0])
    kp = S.sig_kernel_pde(xk, yk, 8)
    out["kernel_pde_vs_truncated"] = {"truncated_depth12": kt, "pde_r8": kp, "rel_diff": abs(kt - kp) / abs(kt)}
    # cross-check with iisignature
    try:
        import iisignature as iis

        xc = _rw(50, 40, 3, 77)
        out["iisignature"] = {
            "version": getattr(iis, "__version__", "unknown"),
            "sig_max_level_scaled_diff": float(
                max(
                    np.abs(S.signature(xc, 5, flatten=False)[k] - S.split_levels(iis.sig(xc, 5), 3, 5)[k]).max()
                    / np.abs(S.split_levels(iis.sig(xc, 5), 3, 5)[k]).max()
                    for k in range(5)
                )
            ),
            "logsig_expanded_max_abs_diff": float(
                np.abs(S.logsignature(xc, 4, basis="expanded") - iis.logsig(xc, iis.prepare(3, 4, "x"), "x")).max()
            ),
            "lyndon_dim_ours_vs_theirs": [int(S.logsignature(xc, 4).shape[1]), int(iis.logsiglength(3, 4))],
        }
    except ImportError:  # pragma: no cover
        out["iisignature"] = None
    out["identity_errors"] = err
    # dims and runtime
    dims = {
        f"d{d}": {
            "depth": list(range(1, 8)),
            "sig_dim": [S.sig_dim(d, N) for N in range(1, 8)],
            "logsig_dim": [S.logsig_dim(d, N) for N in range(1, 8)],
        }
        for d in (2, 3, 4, 7)
    }
    out["dimensions"] = dims
    Bt, Lt = (200, 60) if quick else (1000, 120)
    xt = _rw(Bt, Lt, 3, 3)
    depths = list(range(1, 6 if quick else 7))
    out["runtime"] = {
        "batch": Bt,
        "length": Lt,
        "d": 3,
        "depth": depths,
        "ours_seconds": [_timeit(lambda N=N: S.signature(xt, N), 2) for N in depths],
        "logsig_lyndon_seconds": [_timeit(lambda N=N: S.logsignature(xt, N), 1) for N in depths],
    }
    try:
        import iisignature as iis

        out["runtime"]["iisignature_seconds"] = [_timeit(lambda N=N: iis.sig(xt, N), 2) for N in depths]
    except ImportError:  # pragma: no cover
        pass
    lens = [20, 40, 80, 160, 320] if not quick else [20, 40, 80]
    out["runtime_vs_length"] = {
        "length": lens,
        "depth": 4,
        "d": 3,
        "batch": Bt,
        "seconds": [_time_sig(_rw(Bt, L_, 3, 3), 4) for L_ in lens],
    }
    # illustration path for the Levy-area figure
    th = np.linspace(0, 2 * np.pi, 9)
    out["illustration"] = {"path": np.stack([np.cos(th) * (1 + 0.3 * np.sin(3 * th)), np.sin(th)], 1)}
    ip = np.array(out["illustration"]["path"])
    s2 = S.signature(ip[None], 2, flatten=False)[1][0].reshape(2, 2)
    out["illustration"]["levy_area"] = float(0.5 * (s2[0, 1] - s2[1, 0]))
    out["illustration"]["polygon_area_shoelace"] = float(
        0.5 * (np.dot(ip[:-1, 0], ip[1:, 1]) - np.dot(ip[1:, 0], ip[:-1, 1]))
    )
    return out


# =============================================================================================== synthetic generators

HESTON = HestonParams(kappa=4.0, theta=SIGMA2_ANN, xi=0.8, rho=-0.7, v0=SIGMA2_ANN)
RBERG = dict(H=0.1, eta=1.0, rho=-0.7, xi0=SIGMA2_ANN)
OU_KAPPA = 25.0
MODELS = ["GBM", "Heston", "rBergomi(H=0.1)", "OU"]


def gen_returns(model: str, n_paths: int, n: int, rng: np.random.Generator, burn: int = 250) -> np.ndarray:
    """Log-return windows (n_paths, n) of a labelled model; burn-in discarded; E[r^2]=SIGMA2_ANN*DT for every model."""
    if model == "GBM":
        return (-0.5 * SIGMA2_ANN * DT) + math.sqrt(SIGMA2_ANN * DT) * rng.standard_normal((n_paths, n))
    if model == "OU":  # exact OU discretisation of the log price, calibrated so that Var(one-step increment)=SIGMA2*DT
        e = math.exp(-OU_KAPPA * DT)
        sig2 = SIGMA2_ANN * DT * OU_KAPPA / (1 - e)  # Var(increment) = (sig2/kappa)(1-e) = SIGMA2_ANN*DT
        sd_inc = math.sqrt(sig2 * (1 - e * e) / (2 * OU_KAPPA))
        x = rng.standard_normal(n_paths) * math.sqrt(sig2 / (2 * OU_KAPPA))
        xs = np.empty((n_paths, n + 1))
        for _ in range(burn):
            x = e * x + sd_inc * rng.standard_normal(n_paths)
        xs[:, 0] = x
        for k in range(n):
            x = e * x + sd_inc * rng.standard_normal(n_paths)
            xs[:, k + 1] = x
        return np.diff(xs, axis=1)
    if model == "Heston":  # full-truncation Euler, 4 substeps/day, stationary-gamma initial variance
        p = HESTON
        sub = 4
        h = DT / sub
        shape, scale = 2 * p.kappa * p.theta / p.xi**2, p.xi**2 / (2 * p.kappa)
        v = rng.gamma(shape, scale, n_paths)
        total = burn + n
        r = np.zeros((n_paths, total))
        sq = math.sqrt(h)
        for t in range(total):
            for _ in range(sub):
                z1 = rng.standard_normal(n_paths)
                z2 = p.rho * z1 + math.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)
                vp = np.maximum(v, 0.0)
                r[:, t] += -0.5 * vp * h + np.sqrt(vp) * sq * z1
                v = v + p.kappa * (p.theta - vp) * h + p.xi * np.sqrt(vp) * sq * z2
        return r[:, burn:]
    if model == "rBergomi(H=0.1)":
        total = burn + n
        m = RoughBergomi(total, total * DT, RBERG["H"], RBERG["eta"], RBERG["rho"], RBERG["xi0"])
        S_, _ = m.simulate(n_paths, 1.0, 0.0, rng)
        lr = np.diff(np.log(np.concatenate([np.ones((n_paths, 1)), S_], axis=1)), axis=1)
        return lr[:, burn:]
    raise ValueError(model)


def standard_features(r: np.ndarray) -> np.ndarray:
    """vol, skew, excess kurt, autocorr of r (lags 1-3) and |r| (lags 1-3), leverage corr(r_t, |r_{t+k}|) k=1,2."""
    m = r.mean(1, keepdims=True)
    z = r - m
    sd = z.std(1) + 1e-300

    def ac(u, k):
        uu = u - u.mean(1, keepdims=True)
        return (uu[:, :-k] * uu[:, k:]).mean(1) / (uu.var(1) + 1e-300)

    a = np.abs(r)
    feats = [sd, (z**3).mean(1) / sd**3, (z**4).mean(1) / sd**4 - 3]
    feats += [ac(r, k) for k in (1, 2, 3)] + [ac(a, k) for k in (1, 2, 3)]
    for k in (1, 2):
        u, w = r[:, :-k], a[:, k:]
        uc, wc = u - u.mean(1, keepdims=True), w - w.mean(1, keepdims=True)
        feats.append((uc * wc).mean(1) / (uc.std(1) * wc.std(1) + 1e-300))
    return np.stack(feats, axis=1)


STD_NAMES = ["vol", "skew", "exkurt", "ac_r1", "ac_r2", "ac_r3", "ac_abs1", "ac_abs2", "ac_abs3", "lev1", "lev2"]


def sig_features(r: np.ndarray, depth: int, aug: str, normalise: bool = False) -> np.ndarray:
    """Signature features of the cumulative log-return path (unit-diffusion scaling on [0,1])."""
    n = r.shape[1]
    scale = 1.0 / (math.sqrt(SIGMA2_ANN * DT) * math.sqrt(n))
    if normalise:
        s = r.std(1, keepdims=True) + 1e-300
        rr = r / s / math.sqrt(n)
    else:
        rr = r * scale
    p = S.cumulative_path(rr[:, :, None])
    if aug == "lead_lag":
        p = S.time_augment(S.lead_lag(p))
    elif aug == "time":
        p = S.time_augment(p)
    else:
        raise ValueError(aug)
    return S.signature(p, depth)


def _prep(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    f = lambda X: np.arcsinh((X - mu) / sd)  # noqa: E731  (robustify heavy tails; same map for all feature sets)
    return f(Xtr), f(Xte)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fit_eval(Xtr, ytr, Xte, yte, clf: str, seed: int = 0):
    A, Bm = _prep(Xtr, Xte)
    if clf == "logreg":
        m = LogisticRegression(C=0.05, max_iter=2000)  # L2 (ridge) penalty, fixed a priori (not tuned on test)
    else:
        m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_depth=3, random_state=seed)
    m.fit(A, ytr)
    pred = m.predict(Bm)
    k = int((pred == yte).sum())
    lo, hi = wilson(k, len(yte))
    return {"acc": k / len(yte), "ci": [lo, hi]}, pred


def run_synthetic(quick: bool) -> dict:
    t0 = time.time()
    n_cls = 120 if quick else 600
    windows = [60, 120] if quick else [60, 120, 250]
    depths = [1, 2, 3] if quick else [1, 2, 3, 4, 5]
    nmax = max(windows)
    data = {}
    for split, seed in (("train", 101), ("test", 202)):
        rs, ys = [], []
        for ci, mname in enumerate(MODELS):
            rng = np.random.default_rng(seed * 10 + ci)
            rs.append(gen_returns(mname, n_cls, nmax, rng))
            ys.append(np.full(n_cls, ci))
        data[split] = (np.concatenate(rs), np.concatenate(ys))
    gen_time = time.time() - t0
    # per-model moment diagnostics (checks one-step variance calibration)
    calib = {
        m: float(np.mean(data["train"][0][data["train"][1] == i] ** 2) / (SIGMA2_ANN * DT))
        for i, m in enumerate(MODELS)
    }
    res: list[dict] = []
    conf = {}
    ntry = 0
    for n in windows:
        rtr, ytr = data["train"][0][:, -n:], data["train"][1]
        rte, yte = data["test"][0][:, -n:], data["test"][1]
        sets: dict[str, tuple] = {}
        Ftr, Fte = standard_features(rtr), standard_features(rte)
        sets["baseline_standard"] = (Ftr, Fte)
        for aug in ("time", "lead_lag"):
            for N in depths:
                sets[f"sig_{aug}_d{N}"] = (sig_features(rtr, N, aug), sig_features(rte, N, aug))
        sets["sig_lead_lag_d3+baseline"] = (
            np.hstack([sets["sig_lead_lag_d3"][0], Ftr]),
            np.hstack([sets["sig_lead_lag_d3"][1], Fte]),
        )
        for name, (Xtr, Xte) in sets.items():
            for clf in ("logreg", "gbm"):
                if clf == "gbm" and not (
                    name in ("baseline_standard", "sig_lead_lag_d3+baseline") or name.endswith(("_d3", "_d4"))
                ):
                    continue
                ntry += 1
                m, pred = fit_eval(Xtr, ytr, Xte, yte, clf)
                res.append({"window": n, "features": name, "clf": clf, "dim": int(Xtr.shape[1]), **m})
                if (
                    n == 120
                    and clf == "logreg"
                    and name in ("baseline_standard", "sig_lead_lag_d3", "sig_lead_lag_d3+baseline")
                ):
                    conf[name] = confusion_matrix(yte, pred).tolist()
    # scale invariance at window 120 (train at c=1; test paths rescaled by c)
    n = 120
    rtr, ytr, rte, yte = data["train"][0][:, -n:], data["train"][1], data["test"][0][:, -n:], data["test"][1]
    scale_rows = []
    for c in (0.5, 1.0, 2.0):
        for name, fn in (
            ("sig_lead_lag_d3 (raw path)", lambda r: sig_features(r, 3, "lead_lag")),
            ("sig_lead_lag_d3 (window-std normalised path)", lambda r: sig_features(r, 3, "lead_lag", True)),
            ("baseline_standard (raw)", standard_features),
            ("baseline_standard w/o vol", lambda r: standard_features(r)[:, 1:]),
        ):
            ntry += 1
            m, _ = fit_eval(fn(rtr), ytr, fn(rte * c), yte, "logreg")
            scale_rows.append({"c": c, "features": name, **m})
    return {
        "results": res,
        "confusion": conf,
        "scale": scale_rows,
        "calib_E_r2_over_target": calib,
        "n_tried": ntry,
        "n_cls": n_cls,
        "windows": windows,
        "depths": depths,
        "gen_seconds": gen_time,
        "seconds": time.time() - t0,
    }


# =============================================================================================== real data


def _block_bootstrap_idx(n: int, block: int, B: int, rng: np.random.Generator) -> np.ndarray:
    nb = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return idx


def _auc_rows(score: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.empty(len(idx))
    for i, ix in enumerate(idx):
        yy = y[ix]
        n1 = yy.sum()
        n0 = len(yy) - n1
        if n1 == 0 or n0 == 0:
            out[i] = np.nan
            continue
        rk = rankdata(score[ix])
        out[i] = (rk[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def load_real():
    from axiom.data import french

    pf = french.daily_table("25_Portfolios_5x5_Daily")
    fac = french.daily_factors()
    cols = ["SMALL LoBM", "SMALL HiBM", "ME3 BM3", "BIG LoBM", "BIG HiBM"]
    mkt = (fac["Mkt-RF"] + fac["RF"]).rename("MKT")
    df = pf[cols].join(mkt, how="inner")
    n_raw = len(df)
    df = df.dropna()
    return df, {
        "n_rows_raw": n_raw,
        "n_rows_after_dropna": len(df),
        "n_dropped_nan": n_raw - len(df),
        "columns": list(df.columns),
    }


def run_real(quick: bool) -> dict:
    t0 = time.time()
    df, info = load_real()
    R = df.values  # percent, column -1 = market
    dates = df.index
    H = 20  # label horizon (days) = embargo
    Q = 0.80
    LOOK = 1260  # past window (5y) for the trailing 80th percentile threshold
    mk = R[:, -1]
    n = len(R)
    rv20 = np.full(n, np.nan)
    c = np.cumsum(np.r_[0.0, mk**2])
    rv20[H - 1 :] = np.sqrt((c[H:] - c[:-H]) / H)  # rv20[t] uses r_{t-19..t}: past-only
    fut = np.full(n, np.nan)
    fut[: n - H] = rv20[H:]  # fut[t] = rv over t+1..t+H
    stride = 5
    Wmax = 120
    t_idx = np.arange(max(Wmax, LOOK + H), n - H, stride)
    q80 = np.array([np.quantile(rv20[t - LOOK + 1 : t + 1], Q) for t in t_idx])  # uses rv up to t only
    y = (fut[t_idx] > q80).astype(int)
    dts = dates[t_idx]
    # evaluation blocks: expanding window, ~10-year test blocks starting 1950, embargo H days
    yrs = np.array([d.year for d in dts])
    first_test = 1950 if not quick else 2000
    step = 10 if not quick else 25
    edges = list(range(first_test, 2027 + step, step))
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.where((yrs >= a) & (yrs < b))[0]
        if len(te) == 0:
            continue
        # train: label horizon fully before first test day (embargo = H trading days) and sample index <= te[0]-ceil(H/stride)-1
        tr = np.where(t_idx + H < t_idx[te[0]])[0]  # label horizon of every training sample ends before the test block
        folds.append((tr, te))
    oos = np.concatenate([te for _, te in folds])

    def window_paths(W, assets):
        idx = t_idx[:, None] + np.arange(-W + 1, 1)[None, :]
        return R[idx][:, :, assets]  # (m, W, k) percent returns ending at day t (inclusive)

    def feats_rv(W):
        return np.stack(
            [
                np.log(rv20[t_idx]),
                np.log(np.sqrt(np.convolve(mk**2, np.ones(60) / 60, "full")[:n])[t_idx]),
                np.log(q80),
            ],
            axis=1,
        )

    def feats_std(W):
        w = window_paths(W, list(range(R.shape[1])))
        m = w[:, :, -1]
        f = [standard_features(m)]
        f.append(np.log(w.std(1)))  # per-asset vol (6)
        cm = np.array([np.corrcoef(x.T)[np.triu_indices(x.shape[1], 1)].mean() for x in w])
        f.append(cm[:, None])
        return np.hstack(f + [feats_rv(W)])

    def feats_sig(W, assets, aug, depth, normalise):
        w = window_paths(W, assets)
        if normalise:
            w = w / (w.std(1, keepdims=True) + 1e-12)
        w = w / math.sqrt(W) / (1.0 if normalise else 1.0)  # percent units; sqrt(W) keeps path O(1) on [0,1]
        p = S.cumulative_path(w)
        if aug == "ll":
            p = S.time_augment(S.lead_lag(p))
        else:
            p = S.time_augment(p)
        return S.signature(p, depth)

    allcols = list(range(R.shape[1]))
    mcol = [R.shape[1] - 1]
    sig_defs = [
        ("mkt_time_d3", mcol, "t", 3),
        ("mkt_ll_d3", mcol, "ll", 3),
        ("mkt_ll_d4", mcol, "ll", 4),
        ("all6_time_d2", allcols, "t", 2),
        ("all6_time_d3", allcols, "t", 3),
        ("all6_ll_d2", allcols, "ll", 2),
    ]
    Ws = [20, 60, 120] if not quick else [60]
    if quick:
        sig_defs = [sig_defs[1], sig_defs[3]]
    sets: dict[str, np.ndarray] = {}
    rvf = feats_rv(0)
    sets["rv_only"] = rvf

    # stronger multi-scale (HAR-style) trailing-vol baseline: log rv over 1, 5, 10, 20, 60, 120 days + trailing q80
    def _trail(k):
        cs = np.cumsum(np.r_[0.0, mk**2])
        out = np.full(n, np.nan)
        out[k - 1 :] = np.sqrt((cs[k:] - cs[:-k]) / k)
        return out[t_idx]

    sets["rv_har"] = np.column_stack([np.log(_trail(k) + 1e-6) for k in (1, 5, 10, 20, 60, 120)] + [np.log(q80)])
    sets["rv_only[log rv20 only]"] = rvf[:, :1]
    for W in Ws:
        sets[f"standard_W{W}"] = feats_std(W)
        for nm, assets, aug, dep in sig_defs:
            fr = feats_sig(W, assets, aug, dep, False)
            fn = feats_sig(W, assets, aug, dep, True)
            sets[f"sig_{nm}_W{W}"] = fr
            sets[f"sig_{nm}_W{W}+rv"] = np.hstack([fr, rvf])
            sets[f"signorm_{nm}_W{W}+rv"] = np.hstack([fn, rvf])
    preds: dict[str, np.ndarray] = {}
    for name, X in sets.items():
        sc = np.full(len(y), np.nan)
        for tr, te in folds:
            A, Bm = _prep(X[tr], X[te])
            m = LogisticRegression(C=0.05, max_iter=3000)
            m.fit(A, y[tr])
            sc[te] = m.decision_function(Bm)
        preds[name] = sc
    # gradient boosting for a few key sets (rv_only, standard_W60, sig mkt_ll_d3 W60 +rv)
    gb_names = ["rv_only", "standard_W60", "sig_mkt_ll_d3_W60+rv"] if not quick else ["rv_only"]
    for name in gb_names:
        if name not in sets:
            continue
        sc = np.full(len(y), np.nan)
        for tr, te in folds:
            m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3, random_state=0)
            m.fit(sets[name][tr], y[tr])
            sc[te] = m.predict_proba(sets[name][te])[:, 1]
        preds[name + " [gbm]"] = sc
    # naive rule: rank of current rv20 within trailing 5y window
    sc = np.array([np.mean(rv20[t - LOOK + 1 : t + 1] <= rv20[t]) for t in t_idx])
    preds["rule: trailing percentile of rv20"] = sc
    rng = np.random.default_rng(2026)
    B = 300 if quick else 1000
    block = 40  # samples (= 200 trading days) per bootstrap block: >> label overlap (H/stride=4 samples)
    yo = y[oos]
    bidx = _block_bootstrap_idx(len(oos), block, B, rng)
    base = preds["rv_only"][oos]
    base_boot = _auc_rows(base, yo, bidx)
    har = preds["rv_har"][oos]
    har_boot = _auc_rows(har, yo, bidx)
    results = []
    for name, sc in preds.items():
        so = sc[oos]
        auc = float(roc_auc_score(yo, so))
        boot = _auc_rows(so, yo, bidx)
        d = boot - base_boot
        base_name = name.replace(" [gbm]", "")
        results.append(
            {
                "features": name,
                "dim": int(sets[base_name].shape[1]) if base_name in sets else 1,
                "auc": auc,
                "ci": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
                "auc_minus_rv_only": float(auc - roc_auc_score(yo, base)),
                "diff_ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                "auc_minus_rv_har": float(auc - roc_auc_score(yo, har)),
                "diff_har_ci": [
                    float(np.nanpercentile(boot - har_boot, 2.5)),
                    float(np.nanpercentile(boot - har_boot, 97.5)),
                ],
            }
        )
    # per-fold AUC for the strongest-signature-vs-rv comparison, and confusion at prevalence-matched threshold
    best_sig = max((r for r in results if r["features"].startswith(("sig", "signorm"))), key=lambda r: r["auc"])
    fold_auc = {}
    for nm in ("rv_only", best_sig["features"]):
        sc = preds[nm]
        fold_auc[nm] = [float(roc_auc_score(y[te], sc[te])) if 0 < y[te].sum() < len(te) else None for _, te in folds]
    conf = {}
    for nm in ("rv_only", "standard_W60" if "standard_W60" in preds else "rv_only", best_sig["features"]):
        so = preds[nm][oos]
        thr = np.quantile(so, 1 - yo.mean())
        conf[nm] = confusion_matrix(yo, (so >= thr).astype(int)).tolist()
    n_sig_sets = sum(1 for k in sets if k.startswith(("sig", "signorm")))
    return {
        "results": results,
        "fold_auc": fold_auc,
        "confusion": conf,
        "best_sig": best_sig["features"],
        "folds": [
            [
                dts[tr[0]].strftime("%Y-%m-%d"),
                dts[tr[-1]].strftime("%Y-%m-%d"),
                dts[te[0]].strftime("%Y-%m-%d"),
                dts[te[-1]].strftime("%Y-%m-%d"),
                int(len(tr)),
                int(len(te)),
            ]
            for tr, te in folds
        ],
        "n_oos": int(len(oos)),
        "oos_prevalence": float(yo.mean()),
        "n_feature_sets": len(sets),
        "n_signature_sets": n_sig_sets,
        "n_models_scored": len(preds),
        "windows": Ws,
        "sig_defs": [list(map(str, s_)) for s_ in sig_defs],
        "data_info": info,
        "H": H,
        "Q": Q,
        "LOOK": LOOK,
        "stride": stride,
        "block": block,
        "B": B,
        "first_date": str(dates[0].date()),
        "last_date": str(dates[-1].date()),
        "seconds": time.time() - t0,
    }


# =============================================================================================== entry


def run(quick: bool) -> list[dict]:
    # shared 4-core box: BLAS/OpenMP oversubscription made HistGradientBoosting ~100x slower, so pin to 1 thread
    with threadpool_limits(1):
        return _run(quick)


def _run(quick: bool) -> list[dict]:
    recs = []
    v = run_validation(quick)
    recs.append(
        record_run(
            "sig_validation",
            {"quick": quick},
            v,
            Provenance(
                synthetic=True,
                source="AXIOM signatures (numpy), random-walk test paths",
                seed=None,
                note="validation identities on simulated paths; seeds 1-77 fixed in code",
            ),
        )
    )
    s = run_synthetic(quick)
    cfg = {
        "quick": quick,
        "models": MODELS,
        "sigma2_annual": SIGMA2_ANN,
        "dt": DT,
        "heston": HESTON.__dict__,
        "rbergomi": RBERG,
        "ou_kappa": OU_KAPPA,
        "windows": s["windows"],
        "depths": s["depths"],
        "n_per_class_per_split": s["n_cls"],
        "split": "train seed 101*10+class, test seed 202*10+class (independent simulations)",
    }
    recs.append(
        record_run(
            "sig_synthetic_classification",
            cfg,
            s,
            Provenance(
                synthetic=True,
                source="AXIOM simulators (numpy/scipy): GBM, Heston, rough Bergomi, OU",
                seed=101,
                note="train/test independent seeds 101/202",
            ),
        )
    )
    try:
        r = run_real(quick)
    except Exception as e:  # report rather than hide: data unavailable
        if type(e).__name__ in ("DataUnavailableError", "DataIntegrityError", "KeyError"):
            r = {"error": f"{type(e).__name__}: {e}"}
            recs.append(
                record_run(
                    "sig_real_regime",
                    {"quick": quick},
                    r,
                    Provenance(synthetic=True, source="unavailable", note=r["error"]),
                )
            )
            return recs
        raise
    prov = None
    from axiom.data.store import provenance_for

    prov = provenance_for(
        ["french_25_Portfolios_5x5_Daily.zip", "french_F-F_Research_Data_Factors_daily.zip"],
        note="Kenneth French daily 25 (5x5) value-weighted portfolios and Mkt-RF+RF; returns in percent",
    )
    cfg = {
        "quick": quick,
        "sample": [r["first_date"], r["last_date"]],
        "label": "next-20d market realised vol > trailing 5y 80th pct of past rv20 (past-only)",
        "embargo_days": r["H"],
        "features_past_only": True,
        "evaluation": "expanding window, ~10y test blocks from 1950, embargo=20d",
        "bootstrap": "moving block, 1000 resamples",
        "leakage_risk": "French library revised upstream (pinned SHA); portfolio sorts use look-ahead-free annual rebalancing "
        "but constituents of historical portfolios are as published today; label overlap handled by embargo",
    }
    recs.append(record_run("sig_real_regime", cfg, r, prov))
    return recs


if __name__ == "__main__":
    import sys

    t = time.time()
    run("--quick" in sys.argv)
    print("done", time.time() - t)
