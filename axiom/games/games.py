"""Classical game theory and market-microstructure games with exact / simulation-verified answers.

Everything here is a MODEL ANALOGY.  Nothing is estimated from, or says anything about, real markets.

Contents
--------
* ``support_enumeration`` / ``lemke_howson``: Nash equilibria of bimatrix games (two independent algorithms, cross-checked in tests).
* ``replicator_trajectory``: replicator dynamics x_i' = x_i ((A x)_i - x'Ax) for a symmetric game.
* Kyle (1985) single-period: v ~ N(p0, S0), noise u ~ N(0, su^2), informed x = beta (v - p0), price p = p0 + lam (x + u).
  Closed forms: beta = su / sqrt(S0), lam = sqrt(S0) / (2 su), E[informed profit] = su sqrt(S0) / 2, posterior variance S0 / 2.
* Glosten-Milgrom (1985) sequential trade: ask = E[V | buy], bid = E[V | sell] (Bayes), zero expected profit quotes.
* Auctions with n iid U[0,1] bidders: second-price (bid = value), first-price (bid = (n-1)/(n-1+rho) v for CRRA u(x)=x^rho),
  all-pay (bid = (n-1)/n v^n, risk neutral).  Revenue equivalence (risk neutral): (n-1)/(n+1).
* ``simulate_zi_lob``: a small zero-intelligence limit-order-book market with optional informed traders.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

# ----------------------------------------------------------------------------------------------------------- bimatrix Nash


def _check_game(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError("A and B must be 2-D arrays of the same shape")
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("payoffs must be finite")
    return A, B


def best_response_gap(A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Largest unilateral gain available: 0 (up to rounding) iff (x, y) is a Nash equilibrium."""
    A, B = _check_game(A, B)
    return float(max((A @ y).max() - x @ A @ y, (x @ B).max() - x @ B @ y))


def support_enumeration(A: np.ndarray, B: np.ndarray, tol: float = 1e-9) -> list[tuple[np.ndarray, np.ndarray]]:
    """All Nash equilibria of a NONDEGENERATE bimatrix game by enumerating equal-size supports.

    For supports (I, J) with |I| = |J| = k solve  A[I,J] y_J = v 1,  1'y_J = 1  and  x_I' B[I,J] = w 1',  1'x_I = 1; keep solutions that are
    non-negative and have no profitable deviation outside the support.  Degenerate games (continua of equilibria) are NOT fully enumerated:
    singular indifference systems are skipped (documented limitation); equal-size supports suffice for nondegenerate games.
    """
    A, B = _check_game(A, B)
    m, n = A.shape
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                M = np.zeros((k + 1, k + 1))
                M[:k, :k] = A[np.ix_(I, J)]
                M[:k, k] = -1.0
                M[k, :k] = 1.0
                rhs = np.zeros(k + 1)
                rhs[k] = 1.0
                N = np.zeros((k + 1, k + 1))
                N[:k, :k] = B[np.ix_(I, J)].T
                N[:k, k] = -1.0
                N[k, :k] = 1.0
                if np.linalg.matrix_rank(M) < k + 1 or np.linalg.matrix_rank(N) < k + 1:
                    continue
                sy = np.linalg.solve(M, rhs)
                sx = np.linalg.solve(N, rhs)
                yJ, xI = sy[:k], sx[:k]
                if (yJ < -tol).any() or (xI < -tol).any():
                    continue
                x, y = np.zeros(m), np.zeros(n)
                x[list(I)], y[list(J)] = np.clip(xI, 0, None), np.clip(yJ, 0, None)
                x, y = x / x.sum(), y / y.sum()
                if best_response_gap(A, B, x, y) <= 1e-8:
                    out.append((x, y))
    return out


def lemke_howson(A: np.ndarray, B: np.ndarray, label: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One Nash equilibrium via Lemke-Howson complementary pivoting (von Stengel's tableau form), dropping ``label`` in 0..m+n-1.

    Payoffs are shifted to be positive (does not change equilibria).  Nondegenerate games only (ties in the ratio test are broken by lowest
    row; cycling is not guarded against, which is documented).  Different labels may reach different equilibria.
    """
    A, B = _check_game(A, B)
    m, n = A.shape
    if not 0 <= label < m + n:
        raise ValueError("label out of range")
    shift = min(A.min(), B.min()) - 1.0
    A, B = A - shift, B - shift
    # tableau 1:  r + A y = 1   (columns = labels 0..m-1 for r, m..m+n-1 for y);  tableau 2:  B'x + s = 1  (labels: x = 0..m-1, s = m..)
    T = [np.hstack([np.eye(m), A, np.ones((m, 1))]), np.hstack([B.T, np.eye(n), np.ones((n, 1))])]
    basis = [list(range(m)), list(range(m, m + n))]
    enter = label
    t = 1 if label < m else 0  # tableau in which the dropped label's variable is nonbasic; pivoting alternates tableaus
    for _ in range(10000):
        col = T[t][:, enter]
        rows = np.where(col > 1e-12)[0]
        if rows.size == 0:
            raise RuntimeError("unbounded ray in Lemke-Howson (degenerate game?)")
        ratios = T[t][rows, -1] / col[rows]
        r = rows[int(np.argmin(ratios))]
        T[t][r] /= T[t][r, enter]
        for i in range(T[t].shape[0]):
            if i != r:
                T[t][i] -= T[t][i, enter] * T[t][r]
        leave = basis[t][r]
        basis[t][r] = enter
        enter = leave
        t = 1 - t
        if enter == label:
            break
    else:  # pragma: no cover
        raise RuntimeError("Lemke-Howson did not terminate")
    x, y = np.zeros(m), np.zeros(n)
    for r, lab in enumerate(basis[1]):  # tableau 2 variables: x_i are labels < m
        if lab < m:
            x[lab] = T[1][r, -1]
    for r, lab in enumerate(basis[0]):  # tableau 1 variables: y_j are labels >= m
        if lab >= m:
            y[lab - m] = T[0][r, -1]
    return x / x.sum(), y / y.sum()


# ----------------------------------------------------------------------------------------------------------- replicator dynamics


def replicator_trajectory(A: np.ndarray, x0: np.ndarray, t_end: float, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Integrate x_i' = x_i ((A x)_i - x'A x) (symmetric game, payoff matrix A) with DOP853, rtol 1e-11.  Returns (t, X[n_points, k])."""
    A = np.asarray(A, float)
    x0 = np.asarray(x0, float)
    if A.shape[0] != A.shape[1] or x0.shape != (A.shape[0],) or (x0 < 0).any() or abs(x0.sum() - 1) > 1e-9:
        raise ValueError("A must be square and x0 a probability vector of matching size")

    def f(_t, x):
        u = A @ x
        return x * (u - x @ u)

    t = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(f, (0, t_end), x0, t_eval=t, method="DOP853", rtol=1e-11, atol=1e-13)
    return sol.t, sol.y.T


# ----------------------------------------------------------------------------------------------------------- Kyle (1985)


def kyle_closed_form(sigma0_sq: float, sigma_u: float) -> dict[str, float]:
    """Kyle single-auction equilibrium: beta = su/sqrt(S0), lam = sqrt(S0)/(2 su), E[pi_I] = su sqrt(S0)/2, Var(v | p) = S0/2."""
    if sigma0_sq <= 0 or sigma_u <= 0:
        raise ValueError("variances must be positive")
    s0 = np.sqrt(sigma0_sq)
    return {"beta": sigma_u / s0, "lam": s0 / (2 * sigma_u), "informed_profit": sigma_u * s0 / 2, "post_var": sigma0_sq / 2}


def kyle_fixed_point(sigma0_sq: float, sigma_u: float, iters: int = 200) -> tuple[float, float]:
    """Iterate the two best-response maps beta <- 1/(2 lam) (informed) and lam <- beta S0/(beta^2 S0 + su^2) (market maker, Bayes)."""
    beta = 1.0
    lam = 0.0
    for _ in range(iters):
        lam = beta * sigma0_sq / (beta**2 * sigma0_sq + sigma_u**2)
        beta = 1.0 / (2 * lam)
    return beta, lam


def kyle_simulate(n: int, sigma0_sq: float, sigma_u: float, seed: int, p0: float = 0.0) -> dict[str, float]:
    """Simulate n independent Kyle auctions at the closed-form beta; MEASURE lambda (OLS of v - p0 on order flow), posterior variance,
    informed profit, and the informed trader's best response beta (common random numbers, grid search against the measured lambda)."""
    rng = np.random.default_rng(seed)
    cf = kyle_closed_form(sigma0_sq, sigma_u)
    v = p0 + np.sqrt(sigma0_sq) * rng.standard_normal(n)
    u = sigma_u * rng.standard_normal(n)
    y = cf["beta"] * (v - p0) + u
    yc = y - y.mean()
    lam_hat = float(np.dot(yc, v - v.mean()) / np.dot(yc, yc))
    lam_se = float(np.sqrt(np.var((v - v.mean()) - lam_hat * yc) / np.dot(yc, yc)))
    p = p0 + cf["lam"] * y
    pi = (v - p) * cf["beta"] * (v - p0)
    grid = cf["beta"] * np.linspace(0.3, 1.7, 141)
    prof = np.array([np.mean((v - (p0 + cf["lam"] * (b * (v - p0) + u))) * b * (v - p0)) for b in grid])
    mm_profit = (p - v) * y
    noise_loss = u * (p - v)
    return {
        "lam_hat": lam_hat, "lam_se": lam_se,
        "post_var_hat": float(np.mean((v - p) ** 2)), "post_var_se": float(np.std((v - p) ** 2) / np.sqrt(n)),
        "informed_profit_hat": float(pi.mean()), "informed_profit_se": float(pi.std() / np.sqrt(n)),
        "mm_profit_hat": float(mm_profit.mean()), "mm_profit_se": float(mm_profit.std() / np.sqrt(n)),
        "noise_loss_hat": float(noise_loss.mean()), "noise_loss_se": float(noise_loss.std() / np.sqrt(n)),
        "beta_best_response": float(grid[int(np.argmax(prof))]), "beta_grid_step": float(grid[1] - grid[0]),
        "profit_grid": prof.tolist(), "beta_grid": grid.tolist(),
    }


# ----------------------------------------------------------------------------------------------------------- Glosten-Milgrom


def gm_quotes(theta: float, mu: float, v_low: float, v_high: float) -> tuple[float, float]:
    """Bid and ask from Bayes.  theta = P(V = v_high); a fraction mu of traders is informed (buys iff V high), the rest buy/sell w.p. 1/2.
    ask = E[V | buy], bid = E[V | sell]."""
    if not (0 <= theta <= 1 and 0 <= mu <= 1 and v_high > v_low):
        raise ValueError("need theta, mu in [0,1] and v_high > v_low")
    pb_h, pb_l = mu + (1 - mu) / 2, (1 - mu) / 2
    ps_h, ps_l = (1 - mu) / 2, mu + (1 - mu) / 2
    p_buy = theta * pb_h + (1 - theta) * pb_l
    p_sell = theta * ps_h + (1 - theta) * ps_l
    ask = v_low + (v_high - v_low) * theta * pb_h / p_buy if p_buy > 0.0 else float(v_low)
    bid = v_low + (v_high - v_low) * theta * ps_h / p_sell if p_sell > 0.0 else float(v_high)
    return float(bid), float(ask)


def gm_simulate(n_paths: int, n_steps: int, theta0: float, mu: float, v_low: float, v_high: float, seed: int) -> dict:
    """Sequential trade with Bayesian quote updating.  Returns the simulated zero-profit checks and the belief path summary."""
    rng = np.random.default_rng(seed)
    high = rng.random(n_paths) < theta0
    v = np.where(high, v_high, v_low)
    theta = np.full(n_paths, theta0)
    first_bid, first_ask = gm_quotes(theta0, mu, v_low, v_high)
    buy_profit, sell_profit, n_buy, n_sell = [], [], 0, 0
    incr, theta_hist = [], [theta.copy()]
    informed_draw = rng.random((n_steps, n_paths)) < mu
    coin = rng.random((n_steps, n_paths)) < 0.5  # uninformed: True = buy
    for t in range(n_steps):
        ps_num = theta * (1 - mu) / 2
        ps_den = ps_num + (1 - theta) * (mu + (1 - mu) / 2)
        pb_num = theta * (mu + (1 - mu) / 2)
        pb_den = pb_num + (1 - theta) * (1 - mu) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            bid = v_low + (v_high - v_low) * np.where(ps_den > 0.0, ps_num / np.where(ps_den > 0.0, ps_den, 1.0), 1.0)
            ask = v_low + (v_high - v_low) * np.where(pb_den > 0.0, pb_num / np.where(pb_den > 0.0, pb_den, 1.0), 0.0)
        buy = np.where(informed_draw[t], high, coin[t])
        price = np.where(buy, ask, bid)
        buy_profit.append((price - v)[buy])   # MM profit per unit when customer buys: ask - V
        sell_profit.append((v - price)[~buy])                     # MM profit per unit when customer sells: V - bid
        n_buy += int(buy.sum())
        n_sell += int((~buy).sum())
        like_h = np.where(buy, mu + (1 - mu) / 2, (1 - mu) / 2)
        like_l = np.where(buy, (1 - mu) / 2, mu + (1 - mu) / 2)
        denom = theta * like_h + (1 - theta) * like_l
        new_theta = np.where(denom > 0.0, theta * like_h / np.where(denom > 0.0, denom, 1.0), theta)
        old_mid_price = v_low + (v_high - v_low) * theta
        incr.append((v_low + (v_high - v_low) * new_theta - old_mid_price))
        theta = new_theta
        theta_hist.append(theta.copy())
    bp, sp = np.concatenate(buy_profit), np.concatenate(sell_profit)
    inc = np.concatenate(incr)
    th = np.array(theta_hist)
    return {
        "bid0": first_bid, "ask0": first_ask,
        "mm_profit_on_buys": float(bp.mean()) if bp.size else float("nan"),
        "mm_profit_on_buys_se": float(bp.std() / np.sqrt(bp.size)) if bp.size else float("nan"),
        "mm_profit_on_sells": float(sp.mean()) if sp.size else float("nan"),
        "mm_profit_on_sells_se": float(sp.std() / np.sqrt(sp.size)) if sp.size else float("nan"),
        "price_increment_mean": float(inc.mean()), "price_increment_se": float(inc.std() / np.sqrt(inc.size)),
        "belief_mean_high": float(th[:, high].mean(axis=1)[-1]) if high.any() else float("nan"),
        "belief_mean_low": float(th[:, ~high].mean(axis=1)[-1]) if (~high).any() else float("nan"),
        "belief_path_high": th[:, high].mean(axis=1).tolist() if high.any() else [],
        "belief_path_low": th[:, ~high].mean(axis=1).tolist() if (~high).any() else [],
        "frac_buy": n_buy / (n_buy + n_sell) if (n_buy + n_sell) > 0 else float("nan"),
    }


# ----------------------------------------------------------------------------------------------------------- auctions


def auction_revenue_closed_form(kind: str, n: int, rho: float = 1.0) -> float:
    """Expected revenue, n iid U[0,1] bidders.  CRRA utility u(x) = x^rho only affects first-price (risk-averse: rho < 1)."""
    if n < 2:
        raise ValueError("need n >= 2")
    if rho <= 0:
        raise ValueError("rho must be > 0")
    if kind in ("second", "all_pay"):
        return (n - 1) / (n + 1)
    if kind == "first":
        return (n - 1) / (n - 1 + rho) * n / (n + 1)
    raise ValueError(kind)


def auction_simulate(kind: str, n: int, n_auctions: int, seed: int, rho: float = 1.0) -> dict[str, float]:
    """Monte-Carlo revenue (auctioneer receives the winning bid in first/second price, all bids in all-pay)."""
    if rho <= 0:
        raise ValueError("rho must be > 0")
    rng = np.random.default_rng(seed)
    v = rng.random((n_auctions, n))
    if kind == "second":
        s = np.sort(v, axis=1)
        rev = s[:, -2]
    elif kind == "first":
        rev = (n - 1) / (n - 1 + rho) * v.max(axis=1)
    elif kind == "all_pay":
        rev = ((n - 1) / n * v**n).sum(axis=1)
    else:
        raise ValueError(kind)
    return {"mean": float(rev.mean()), "se": float(rev.std() / np.sqrt(n_auctions)), "closed_form": auction_revenue_closed_form(kind, n, rho)}


def first_price_best_response(n: int, value: float, rho: float, n_draws: int, seed: int, n_grid: int = 201) -> dict[str, float]:
    """Simulate a bidder with ``value`` against n-1 rivals bidding c*v_j (c = (n-1)/(n-1+rho)); return the argmax of simulated expected
    utility (v - b)^rho 1{win} over a bid grid.  Equilibrium requires argmax = c * value."""
    if rho <= 0:
        raise ValueError("rho must be > 0")
    rng = np.random.default_rng(seed)
    c = (n - 1) / (n - 1 + rho)
    rivals = (c * rng.random((n_draws, n - 1))).max(axis=1)
    grid = np.linspace(0.0, value, n_grid)
    util = np.array([np.mean(np.where(b > rivals, (value - b) ** rho, 0.0)) for b in grid])
    return {"argmax_bid": float(grid[int(np.argmax(util))]), "equilibrium_bid": float(c * value), "grid_step": float(grid[1] - grid[0])}


def second_price_best_response(n: int, value: float, n_draws: int, seed: int, n_grid: int = 201) -> dict[str, float]:
    """Truthful bidding is weakly dominant: simulated expected utility vs bid, rivals bid their U[0,1] values."""
    rng = np.random.default_rng(seed)
    rivals = rng.random((n_draws, n - 1)).max(axis=1)
    grid = np.linspace(0.0, 1.0, n_grid)
    util = np.array([np.mean(np.where(b > rivals, value - rivals, 0.0)) for b in grid])
    top = grid[util >= util.max() - 1e-12]
    return {"argmax_bid": float(grid[int(np.argmax(util))]), "value": value, "argmax_range": [float(top.min()), float(top.max())],
            "util_at_truth": float(np.mean(np.where(value > rivals, value - rivals, 0.0))), "util_max": float(util.max())}


# ----------------------------------------------------------------------------------------------------------- zero-intelligence LOB


@dataclass
class ZIConfig:
    n_events: int = 60000
    grid: int = 2000
    p_limit: float = 0.5          # weight of limit-order events
    p_market: float = 0.12        # weight of noise market orders
    cancel_rate: float = 0.002    # per resting order, relative weight
    offset_scale: float = 8.0     # exp. scale of limit-order distance (ticks) behind the opposite best
    informed_frac: float = 0.0    # weight of informed market orders, relative to total event weight
    f_jump_prob: float = 0.01     # per event prob. the fundamental moves one tick
    seed: int = 0


def simulate_zi_lob(cfg: ZIConfig) -> dict:
    """Zero-intelligence order book (Farmer-Patelli-Zovko style placement: limit prices measured from the opposite best quote).

    Events per step: noise limit order (random side, price = opposite best -1 - floor(Exp)), noise market order (random side, size 1),
    cancellation (uniformly chosen resting order, total weight cancel_rate * N_orders), informed market order (buys if fundamental
    f > mid, sells if f < mid; fundamental is a +-1-tick random walk).  Unit sizes.  Returns the mid-quote series, signed market-order
    flow (+1 buy), spread series and depth."""
    rng = np.random.default_rng(cfg.seed)
    G = cfg.grid
    bidq, askq = np.zeros(G, np.int64), np.zeros(G, np.int64)
    mid0 = G // 2
    for k in range(1, 6):
        bidq[mid0 - k] = 3
        askq[mid0 + k] = 3
    bb, ba = mid0 - 1, mid0 + 1
    f = float(mid0)
    nb, na = int(bidq.sum()), int(askq.sum())
    mids = np.empty(cfg.n_events)
    spreads = np.empty(cfg.n_events)
    flow = np.zeros(cfg.n_events)       # signed market order, 0 if no market order that step
    informed_flag = np.zeros(cfg.n_events, bool)
    fpath = np.empty(cfg.n_events)
    u = rng.random((cfg.n_events, 4))
    expo = rng.exponential(cfg.offset_scale, cfg.n_events)
    wl, wm, wi = cfg.p_limit, cfg.p_market, cfg.informed_frac
    for t in range(cfg.n_events):
        if u[t, 3] < cfg.f_jump_prob:
            f += 1.0 if u[t, 2] < 0.5 else -1.0
        wc = cfg.cancel_rate * (nb + na)
        tot = wl + wm + wi + wc
        r = u[t, 0] * tot
        side_buy = u[t, 1] < 0.5
        if r < wl:  # limit order
            k = int(expo[t])
            if side_buy:
                if ba > 1:
                    p = max(0, ba - 1 - k)
                    bidq[p] += 1
                    nb += 1
                    if p > bb:
                        bb = p
            else:
                if bb < G - 2:
                    p = min(G - 1, bb + 1 + k)
                    askq[p] += 1
                    na += 1
                    if p < ba:
                        ba = p
        elif r < wl + wm + wi:  # market order (noise or informed)
            informed = r >= wl + wm
            if informed:
                mid_now = 0.5 * (bb + ba)
                if abs(f - mid_now) < 0.5:
                    side_buy = u[t, 1] < 0.5
                else:
                    side_buy = f > mid_now
                informed_flag[t] = True
            if side_buy and na > 1:
                askq[ba] -= 1
                na -= 1
                flow[t] = 1.0
                while askq[ba] == 0:
                    ba += 1
            elif (not side_buy) and nb > 1:
                bidq[bb] -= 1
                nb -= 1
                flow[t] = -1.0
                while bidq[bb] == 0:
                    bb -= 1
        elif wc > 0.0:  # cancel a uniformly chosen resting order
            j = int(u[t, 1] * (nb + na))
            if j < nb and nb > 1:
                p = int(np.searchsorted(np.cumsum(bidq), j, side="right"))
                bidq[p] -= 1
                nb -= 1
                while bidq[bb] == 0:
                    bb -= 1
            elif j >= nb and na > 1:
                p = int(np.searchsorted(np.cumsum(askq), j - nb, side="right"))
                askq[p] -= 1
                na -= 1
                while askq[ba] == 0:
                    ba += 1
        mids[t] = 0.5 * (bb + ba)
        fpath[t] = f
        spreads[t] = ba - bb
    return {"mid": mids, "spread": spreads, "flow": flow, "informed": informed_flag, "fundamental": fpath, "final_depth": (nb, na)}


def stylized_facts(mid: np.ndarray, flow: np.ndarray, block: int = 50, max_lag: int = 20) -> dict:
    """Measured (not cited) statistics: excess kurtosis of block returns, ACF of returns and |returns|, sign ACF, flow-return correlation."""
    m = mid[: (len(mid) // block) * block].reshape(-1, block)[:, -1]
    r = np.diff(m)

    def acf(x, k):
        x = x - x.mean()
        den = float(np.dot(x, x))
        if den == 0.0:
            return 0.0
        return float(np.dot(x[:-k], x[k:]) / den)

    def safe_corr(a, b):
        if len(a) <= 1 or np.std(a) == 0.0 or np.std(b) == 0.0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    kurt = float(np.mean((r - r.mean()) ** 4) / np.var(r) ** 2 - 3) if r.std() > 0 else float("nan")
    signs = flow[flow != 0]
    n = len(r)
    fb = flow[: n * block + block].reshape(-1, block)[: n + 1].sum(axis=1)
    return {
        "block": block, "n_returns": int(n), "excess_kurtosis": kurt,
        "acf_ret": [acf(r, k) for k in range(1, max_lag + 1)],
        "acf_abs_ret": [acf(np.abs(r), k) for k in range(1, max_lag + 1)],
        "acf_sign": [acf(signs, k) for k in range(1, max_lag + 1)] if len(signs) > max_lag + 2 else [],
        "ret_flow_corr": safe_corr(r, fb[1 : n + 1]) if n > 3 else float("nan"),
        "ret_nextflow_corr": safe_corr(r[:-1], fb[2 : n + 1]) if n > 4 else float("nan"),
        "ret_lead_flow_corr": safe_corr(fb[1:n], r[1:]) if n > 4 else float("nan"),
        "conf95_acf": float(1.96 / np.sqrt(n)) if n > 0 else float("nan"),
    }
