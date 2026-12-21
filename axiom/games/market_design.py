"""Market design and general equilibrium: VCG auctions, Gale-Shapley matching, and Arrow-Debreu.

Pure NumPy/SciPy implementations:
  - ``vcg_auction``: Vickrey-Clarke-Groves combinatorial/multi-unit welfare-maximizing mechanism.
  - ``gale_shapley``: Deferred-acceptance stable matching (proposer-optimal).
  - ``arrow_debreu_cobb_douglas``: Exact Cobb-Douglas pure-exchange competitive equilibrium.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize


def vcg_auction(valuations: np.ndarray, supply: np.ndarray | None = None) -> dict:
    """VCG mechanism for additive/unit-demand multi-item allocation.

    Parameters
    ----------
    valuations : array of shape ``(n_bidders, n_items)``
        ``valuations[i, j]`` is bidder ``i``'s value for item ``j`` (non-negative).
    supply : optional 1-D int array of length ``n_items`` (defaults to 1 unit per item).

    Solves the assignment LP (integrality holds for unit-demand / multi-unit bipartite matching)
    and computes exact Clarke pivot payments.
    """
    V = np.asarray(valuations, dtype=float)
    if V.ndim != 2:
        raise ValueError("valuations must be 2-D (n_bidders, n_items)")
    n, m = V.shape
    cap = np.ones(m, dtype=float) if supply is None else np.asarray(supply, dtype=float).ravel()
    if cap.size != m or np.any(cap < 0):
        raise ValueError("supply must be non-negative array of length n_items")

    def _solve_allocation(val_mat: np.ndarray) -> tuple[float, np.ndarray]:
        nb, ni = val_mat.shape
        if nb == 0 or ni == 0:
            return 0.0, np.zeros((nb, ni), dtype=float)
        # Maximize sum V[i,j] x[i,j] s.t. sum_j x[i,j] <= 1, sum_i x[i,j] <= cap[j], x >= 0
        c = -val_mat.ravel()
        A_ub = np.zeros((nb + ni, nb * ni), dtype=float)
        b_ub = np.concatenate([np.ones(nb), cap])
        for i in range(nb):
            A_ub[i, i * ni : (i + 1) * ni] = 1.0
        for j in range(ni):
            for i in range(nb):
                A_ub[nb + j, i * ni + j] = 1.0
        res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
        if not res.success:
            raise RuntimeError(f"VCG allocation LP failed: {res.message}")
        return float(-res.fun), res.x.reshape(nb, ni)

    total_welfare, alloc = _solve_allocation(V)
    payments = np.zeros(n, dtype=float)
    for i in range(n):
        V_minus = np.delete(V, i, axis=0)
        welfare_without_i, _ = _solve_allocation(V_minus)
        others_welfare_with_i = total_welfare - float(np.sum(V[i] * alloc[i]))
        payments[i] = max(0.0, welfare_without_i - others_welfare_with_i)

    utilities = np.sum(V * alloc, axis=1) - payments
    return {
        "allocation": alloc,
        "payments": payments,
        "utilities": utilities,
        "total_welfare": float(total_welfare),
        "revenue": float(np.sum(payments)),
    }


def gale_shapley(proposer_prefs: list[list[int]], receiver_prefs: list[list[int]]) -> dict:
    """Gale-Shapley deferred acceptance algorithm returning a proposer-optimal stable matching.

    Preferences are strict complete rankings: ``proposer_prefs[p]`` lists receiver indices
    from most to least preferred, and similarly for ``receiver_prefs[r]``.
    """
    n_p = len(proposer_prefs)
    n_r = len(receiver_prefs)
    if n_p == 0 or n_r == 0:
        raise ValueError("Preference lists must be non-empty")

    # Rank lookup: rank[r][p] lower is better
    r_rank = [{p: idx for idx, p in enumerate(prefs)} for prefs in receiver_prefs]
    next_idx = [0] * n_p
    r_match: list[int | None] = [None] * n_r
    p_match: list[int | None] = [None] * n_p
    free = list(range(n_p))

    while free:
        p = free.pop(0)
        if next_idx[p] >= len(proposer_prefs[p]):
            continue
        r = proposer_prefs[p][next_idx[p]]
        next_idx[p] += 1
        cur = r_match[r]
        if cur is None:
            r_match[r] = p
            p_match[p] = r
        elif r_rank[r][p] < r_rank[r][cur]:
            r_match[r] = p
            p_match[p] = r
            p_match[cur] = None
            free.append(cur)
        else:
            free.append(p)

    # Verify stability (no blocking pair)
    p_rank = [{r: idx for idx, r in enumerate(prefs)} for prefs in proposer_prefs]
    stable = True
    for p in range(n_p):
        cur_r = p_match[p]
        for r in proposer_prefs[p]:
            if r == cur_r:
                break
            cur_p = r_match[r]
            if cur_p is None or r_rank[r][p] < r_rank[r][cur_p]:
                if cur_r is None or p_rank[p][r] < p_rank[p][cur_r]:
                    stable = False
                    break
        if not stable:
            break

    return {
        "proposer_match": p_match,
        "receiver_match": r_match,
        "is_stable": stable,
    }


def arrow_debreu_cobb_douglas(alphas: np.ndarray, endowments: np.ndarray) -> dict:
    """Exact competitive equilibrium in a Cobb-Douglas pure-exchange economy.

    Agent ``i`` has utility ``prod_j x_{ij}^{alpha_{ij}}`` with ``sum_j alpha_{ij} = 1``
    and endowment vector ``endowments[i, :] >= 0``.
    Normalized prices satisfy ``sum_j p_j = 1``.
    """
    A = np.asarray(alphas, dtype=float)
    E = np.asarray(endowments, dtype=float)
    if A.ndim != 2 or E.shape != A.shape:
        raise ValueError("alphas and endowments must be 2-D arrays of identical shape (n_agents, n_goods)")
    if np.any(A <= 0) or np.any(E < 0):
        raise ValueError("Require alphas > 0 and endowments >= 0")
    A = A / A.sum(axis=1, keepdims=True)
    n_goods = A.shape[1]
    total_e = E.sum(axis=0)
    if np.any(total_e <= 0):
        raise ValueError("Every good must have strictly positive aggregate endowment")

    # Market clearing: p_j * E_j = sum_i alpha_{ij} * (E_i @ p)  =>  M @ p = p
    # where M = (A.T @ E) / total_e[:, None]
    M = (A.T @ E) / total_e[:, None]
    # Power iteration / eigenvector corresponding to eigenvalue 1 (guaranteed by Walras's Law)
    vals, vecs = np.linalg.eig(M)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    p = np.real(vecs[:, idx])
    if np.sum(p) < 0:
        p = -p
    p = np.maximum(p, 0.0)
    p = p / np.sum(p)

    # Optimal allocations x_{ij} = alpha_{ij} * (E_i @ p) / p_j
    income = E @ p
    alloc = (A * income[:, None]) / p[None, :]
    excess_demand = alloc.sum(axis=0) - total_e
    return {
        "prices": p,
        "allocations": alloc,
        "income": income,
        "excess_demand": excess_demand,
        "market_clearing_error": float(np.max(np.abs(excess_demand))),
        "n_goods": n_goods,
    }
