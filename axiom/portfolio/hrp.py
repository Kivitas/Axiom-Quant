r"""Hierarchical risk parity (HRP) and a HERC-style variant.

The algorithm descriptions are from memory of the literature (Lopez de Prado 2016 for HRP; Raffinot 2017 for HERC) and are
UNVERIFIED against the papers. They are validated here by PROPERTIES (``tests/test_portfolio.py``): weights positive and sum to
one; the quasi-diagonal order groups correlated assets on a block-structured covariance; the inverse-variance limit for a diagonal
covariance; invariance to asset relabelling. This is an implementation of the described procedure, not a claim of equality with
any published code.

HRP steps
---------
1. Correlation distance ``d_ij = sqrt((1 - rho_ij)/2)`` (a metric); the distance between columns of ``d`` (Euclidean) is the
   clustering input, single linkage by default.
2. Quasi-diagonalisation: reorder assets by the leaf order of the dendrogram (recursive expansion of the last merges), so that
   similar assets are adjacent.
3. Recursive bisection: start with all assets weight 1; split each ordered list at its midpoint into halves L, R; with the
   inverse-variance-weighted cluster variances ``V_L, V_R`` set ``alpha = 1 - V_L/(V_L + V_R)``; ``w_L *= alpha``, ``w_R *= 1-alpha``;
   recurse until singletons. With a diagonal covariance this gives weights proportional to the inverse variances.

HERC-style variant (simplified, UNVERIFIED relative to the paper)
-----------------------------------------------------------------
Ward linkage on the same distance; the tree is cut into ``K`` clusters; inside each cluster the weights are equal-risk-contribution
(:func:`axiom.portfolio.optimizers.risk_parity` on the cluster sub-covariance); across clusters the weight of a split is
inversely proportional to the variance of the two child groups (top-down over the tree truncated at ``K`` clusters).
"""

from __future__ import annotations

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from axiom.portfolio.optimizers import risk_parity


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    c = cov / np.outer(d, d)
    return np.clip((c + c.T) / 2.0, -1.0, 1.0)


def corr_distance(corr: np.ndarray) -> np.ndarray:
    """``sqrt((1 - rho)/2)``."""
    return np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, None))


def linkage_from_cov(cov: np.ndarray, method: str = "single") -> np.ndarray:
    """Hierarchical clustering linkage matrix on the Euclidean distance between columns of the correlation distance."""
    D = corr_distance(cov_to_corr(cov))
    E = np.sqrt(((D[:, None, :] - D[None, :, :]) ** 2).sum(-1))
    E = (E + E.T) / 2.0
    np.fill_diagonal(E, 0.0)
    return hierarchy.linkage(squareform(E, checks=False), method=method)


def quasi_diag(link: np.ndarray) -> list[int]:
    """Leaf order from a linkage matrix by recursive expansion of the merge tree (left child first)."""
    n = int(link[-1, 3])

    def expand(node: int) -> list[int]:
        if node < n:
            return [node]
        row = link[node - n]
        return expand(int(row[0])) + expand(int(row[1]))

    return expand(2 * n - 2)


def _ivp(cov: np.ndarray) -> np.ndarray:
    diag = np.diag(cov)
    if np.any(diag <= 0):
        raise ValueError("covariance diagonal variances must be strictly positive")
    iv = 1.0 / diag
    return iv / iv.sum()


def cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    w = _ivp(sub)
    return max(float(w @ sub @ w), 0.0)


def hrp_weights(cov: np.ndarray, method: str = "single") -> dict:
    """HRP weights (original asset order) and the quasi-diagonal ``order``; ``link`` is returned for plotting."""
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    if n == 1:
        return {"w": np.ones(1), "order": [0], "link": None}
    link = linkage_from_cov(cov, method)
    order = quasi_diag(link)
    w = np.ones(n)
    groups = [order]
    while groups:
        nxt = []
        for g in groups:
            if len(g) <= 1:
                continue
            h = len(g) // 2
            left, right = g[:h], g[h:]
            vl, vr = cluster_variance(cov, left), cluster_variance(cov, right)
            alpha = 0.5 if vl + vr <= 0 else 1.0 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            nxt += [left, right]
        groups = nxt
    return {"w": w, "order": order, "link": link}


def herc_weights(cov: np.ndarray, n_clusters: int, method: str = "ward") -> dict:
    """HERC-style weights: tree cut into ``n_clusters`` clusters, ERC within clusters, inverse-variance splits across the tree."""
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    if not 1 <= n_clusters <= n:
        raise ValueError("n_clusters must be in [1, N]")
    if n == 1:
        return {"w": np.ones(1), "link": None, "clusters": [[0]]}
    link = linkage_from_cov(cov, method)

    def leaves(node: int) -> list[int]:
        if node < n:
            return [node]
        r = link[node - n]
        return leaves(int(r[0])) + leaves(int(r[1]))

    # undo the last merges until n_clusters nodes remain: the frontier of the truncated tree
    frontier = [2 * n - 2]
    while len(frontier) < n_clusters:
        j = max((k for k in frontier if k >= n), key=lambda k: link[k - n, 2])
        r = link[j - n]
        frontier[frontier.index(j)] = int(r[0])
        frontier.append(int(r[1]))
    w = np.zeros(n)
    inner = {}
    for node in frontier:
        items = leaves(node)
        sub = cov[np.ix_(items, items)]
        wi = risk_parity(sub) if len(items) > 1 else np.ones(1)
        inner[node] = (items, wi, max(float(wi @ sub @ wi), 0.0))

    def allocate(node: int, weight: float) -> None:
        if node in inner:
            items, wi, _ = inner[node]
            w[items] = weight * wi
            return
        r = link[node - n]
        a, b = int(r[0]), int(r[1])
        va, vb = _subtree_var(a), _subtree_var(b)
        alpha = 0.5 if va + vb <= 0 else 1.0 - va / (va + vb)
        allocate(a, weight * alpha)
        allocate(b, weight * (1.0 - alpha))

    def _subtree_var(node: int) -> float:
        items = leaves(node)
        if node in inner:
            return inner[node][2]
        sub = cov[np.ix_(items, items)]
        wi = _ivp(sub)
        return max(float(wi @ sub @ wi), 0.0)

    allocate(2 * n - 2, 1.0)
    return {"w": w, "link": link, "clusters": [inner[k][0] for k in frontier]}
