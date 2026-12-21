"""Persistent homology of Vietoris-Rips filtrations: own H0/H1 engines, landscapes, diagram distances, Takens embeddings.

Math.  For a finite metric space (X, d) the Vietoris-Rips complex VR_t has a simplex for every vertex set of diameter
<= t.  Filtering by t gives a persistence module; its barcode is a multiset of intervals [b, d).  Here the filtration
parameter is the *distance* (diameter), not the radius (ripser's and gudhi's convention for distance matrices too).

* H0: the death times of the n-1 finite classes are exactly the edge lengths of a minimum spanning tree (Kruskal /
  union-find); one class never dies (essential, d = inf, dropped from the returned finite diagram).
* H1: standard persistence algorithm (column reduction of the boundary matrix over Z/2) on the 2-skeleton.  Every
  H1 class of VR is born and dies within the 2-skeleton (triangles kill all H1 cycles of VR; higher simplices do not
  change H1), so the 2-skeleton gives exact H1.  Cost O(n^3) triangles: intended for clouds of up to ~40 points;
  use ripser for anything larger.  Zero-length intervals are dropped.
* Higher dimensions (H2 of a sphere/torus) are only via ripser.

Landscapes (Bubenik).  For intervals (b_i, d_i) the tents are  f_i(t)=max(0, min(t-b_i, d_i-t));  the k-th landscape
lambda_k(t) is the k-th largest f_i(t).  The L^p norm is  (sum_k int lambda_k^p dt)^(1/p).  Identity used as a test:
sum_k lambda_k = sum_i f_i, so the L^1 norm equals sum_i (d_i-b_i)^2/4 exactly.

Distances.  Bottleneck and p-Wasserstein (ground metric L-infinity, diagonal matching allowed) are computed from an
augmented assignment problem; cross-checked against gudhi / POT in the tests.

Limits.  Rips persistence is sensitive to the sampling density and outliers; ``significant`` classes are defined here
through null calibration only (see ``null_max_lifetime``), never through a universal lifetime cut-off.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import pdist, squareform

# ----------------------------------------------------------------------------------------------- distances / H0


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of the rows of X."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array (points x coordinates)")
    return squareform(pdist(X))


def _check_dm(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be a square distance matrix")
    if not np.allclose(D, D.T):
        raise ValueError("D must be symmetric")
    return D


def mst_edges(D: np.ndarray) -> np.ndarray:
    """Edge lengths of a minimum spanning tree of the complete graph with weights D (Kruskal + union-find), sorted."""
    D = _check_dm(D)
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(D[iu, ju], kind="stable")
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    out = []
    for e in order:
        a, b = find(int(iu[e])), find(int(ju[e]))
        if a != b:
            parent[a] = b
            out.append(D[iu[e], ju[e]])
            if len(out) == n - 1:
                break
    return np.asarray(out, dtype=float)


def h0_persistence(D: np.ndarray) -> np.ndarray:
    """Finite H0 diagram: births 0, deaths = MST edge lengths.  Shape (n-1, 2)."""
    dth = mst_edges(D)
    return np.column_stack([np.zeros_like(dth), dth])


# ----------------------------------------------------------------------------------------------- H1 (own)


def h1_persistence(D: np.ndarray, max_points: int = 60) -> np.ndarray:
    """Exact H1 diagram of the Vietoris-Rips filtration by Z/2 column reduction on the 2-skeleton (own implementation).

    Columns are triangles ordered by filtration value; rows are edges ordered by (length, index).  A reduced triangle
    column with lowest edge e pairs (e, triangle): the class is born at |e| and dies at the triangle's longest edge.
    """
    D = _check_dm(D)
    n = D.shape[0]
    if n > max_points:
        raise ValueError(f"own H1 engine is for small clouds (n={n} > {max_points}); use ripser_diagrams")
    if n < 3:
        return np.zeros((0, 2))
    iu, ju = np.triu_indices(n, 1)
    dv = D[iu, ju]
    order = np.argsort(dv, kind="stable")
    rank = np.empty((n, n), dtype=np.int64)
    rank[iu[order], ju[order]] = np.arange(len(order))
    rank[ju[order], iu[order]] = np.arange(len(order))
    edge_val = dv[order]  # value of the edge with a given rank
    tri = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64)
    r_ab, r_ac, r_bc = rank[tri[:, 0], tri[:, 1]], rank[tri[:, 0], tri[:, 2]], rank[tri[:, 1], tri[:, 2]]
    tmax = np.maximum(np.maximum(r_ab, r_ac), r_bc)
    torder = np.argsort(tmax, kind="stable")
    pivots: dict[int, int] = {}  # lowest edge rank -> reduced column (bitmask int)
    pairs = []
    for t in torder:
        col = (1 << int(r_ab[t])) | (1 << int(r_ac[t])) | (1 << int(r_bc[t]))
        while col:
            low = col.bit_length() - 1
            other = pivots.get(low)
            if other is None:
                pivots[low] = col
                b, d = edge_val[low], edge_val[tmax[t]]
                if d > b:
                    pairs.append((b, d))
                break
            col ^= other
    return np.asarray(sorted(pairs), dtype=float).reshape(-1, 2)


def own_diagrams(D: np.ndarray) -> list[np.ndarray]:
    """[H0, H1] finite diagrams from the own engines (small clouds)."""
    return [h0_persistence(D), h1_persistence(D)]


# ----------------------------------------------------------------------------------------------- ripser / gudhi wrappers


def ripser_diagrams(X_or_D: np.ndarray, maxdim: int = 1, thresh: float = np.inf, distance_matrix: bool = False):
    """Finite persistence diagrams [H0..H_maxdim] via ripser (infinite classes dropped)."""
    from ripser import ripser

    r = ripser(np.asarray(X_or_D, float), maxdim=maxdim, thresh=thresh, distance_matrix=distance_matrix)
    return [d[np.isfinite(d[:, 1])] for d in r["dgms"]]


def gudhi_diagrams(D: np.ndarray, maxdim: int = 1) -> list[np.ndarray]:
    """Finite diagrams via gudhi (cross-check); filtration = distance (max_edge_length unbounded)."""
    import gudhi

    rc = gudhi.RipsComplex(distance_matrix=np.asarray(D, float), max_edge_length=float(np.max(D)) + 1.0)
    st = rc.create_simplex_tree(max_dimension=maxdim + 1)
    st.compute_persistence()
    out = []
    for k in range(maxdim + 1):
        iv = np.asarray(st.persistence_intervals_in_dimension(k), dtype=float).reshape(-1, 2)
        out.append(iv[np.isfinite(iv[:, 1])] if len(iv) else iv)
    return out


def sort_diagram(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d, float).reshape(-1, 2)
    return d[np.lexsort((d[:, 1], d[:, 0]))] if len(d) else d


def lifetimes(dgm: np.ndarray) -> np.ndarray:
    d = np.asarray(dgm, float).reshape(-1, 2)
    return d[:, 1] - d[:, 0]


# ----------------------------------------------------------------------------------------------- summaries


def betti_curve(dgm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """beta(t) = #{i : b_i <= t < d_i} on the grid."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    g = np.asarray(grid, float)
    if len(d) == 0:
        return np.zeros(len(g), dtype=int)
    return ((d[:, 0][:, None] <= g[None, :]) & (g[None, :] < d[:, 1][:, None])).sum(axis=0)


def landscape(dgm: np.ndarray, grid: np.ndarray, kmax: int | None = None) -> np.ndarray:
    """Persistence landscapes lambda_1..lambda_K on the grid (K = number of intervals, or ``kmax``).  Shape (K, G)."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    g = np.asarray(grid, float)
    K = len(d) if kmax is None else kmax
    if len(d) == 0:
        return np.zeros((max(K, 1), len(g)))
    tents = np.maximum(0.0, np.minimum(g[None, :] - d[:, 0][:, None], d[:, 1][:, None] - g[None, :]))
    tents = -np.sort(-tents, axis=0)  # descending along intervals
    if K > len(d):
        tents = np.vstack([tents, np.zeros((K - len(d), len(g)))])
    return tents[:K]


def landscape_norm(dgm: np.ndarray, p: float = 2.0, n_grid: int = 512) -> float:
    """L^p norm (sum_k int lambda_k^p)^(1/p) of the landscape.  p=1 is exact (sum (d-b)^2/4); p>1 by trapezoid rule on
    a grid spanning the diagram (error O(h^2), kinks only)."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    d = d[d[:, 1] > d[:, 0]]
    if len(d) == 0:
        return 0.0
    if p == 1:
        return float(np.sum((d[:, 1] - d[:, 0]) ** 2) / 4.0)
    g = np.linspace(d[:, 0].min(), d[:, 1].max(), n_grid)
    lam = landscape(d, g)
    return float(np.trapezoid((lam**p).sum(axis=0), g) ** (1.0 / p))


def total_persistence(dgm: np.ndarray, p: float = 1.0) -> float:
    return float(np.sum(lifetimes(dgm) ** p) ** (1.0 / p)) if len(np.asarray(dgm).reshape(-1, 2)) else 0.0


# ----------------------------------------------------------------------------------------------- diagram distances


def _augmented_cost(A: np.ndarray, B: np.ndarray, p: float, big: float):
    n, m = len(A), len(B)
    C = np.full((n + m, n + m), big)
    if n and m:
        C[:n, :m] = np.max(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    for i in range(n):
        C[i, m + i] = (A[i, 1] - A[i, 0]) / 2.0
    for j in range(m):
        C[n + j, j] = (B[j, 1] - B[j, 0]) / 2.0
    C[n:, m:] = 0.0
    return C


def bottleneck_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Bottleneck distance (L-infinity ground metric, diagonal allowed) between finite diagrams, own implementation:
    binary search over the candidate costs with a bipartite-matching feasibility test."""
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    if len(A) == 0 and len(B) == 0:
        return 0.0
    C = _augmented_cost(A, B, 1.0, np.inf)
    cand = np.unique(C[np.isfinite(C)])
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        M = csr_matrix(C <= cand[mid])
        if (maximum_bipartite_matching(M, perm_type="column") >= 0).all():
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def wasserstein_distance(A: np.ndarray, B: np.ndarray, p: float = 1.0) -> float:
    """p-Wasserstein distance between finite diagrams (L-infinity ground metric, diagonal allowed), own: exact
    linear assignment on the augmented cost matrix."""
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    if len(A) == 0 and len(B) == 0:
        return 0.0
    C0 = _augmented_cost(A, B, p, np.inf)
    finite = C0[np.isfinite(C0)]
    scale = float(finite.max()) if finite.size else 0.0
    if scale == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        Cs = np.where(np.isfinite(C0), C0 / scale, np.inf)
        big_p = (len(A) + len(B) + 1.0) * 10.0
        Cp = np.where(np.isfinite(Cs), Cs**p, big_p)
    r, c = linear_sum_assignment(Cp)
    return float(scale * (Cp[r, c].sum() ** (1.0 / p)))


# ----------------------------------------------------------------------------------------------- embeddings


def delay_embedding(x: np.ndarray, dim: int, tau: int = 1) -> np.ndarray:
    """Takens delay embedding of a (possibly multivariate) series x (T,) or (T, k): row t = (x_t, x_{t+tau}, ...,
    x_{t+(dim-1) tau}) flattened.  Returns (T-(dim-1) tau, dim*k)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    T = x.shape[0]
    if dim < 1 or tau < 1:
        raise ValueError("dim and tau must be >= 1")
    n = T - (dim - 1) * tau
    if n < 1:
        raise ValueError("series too short for this embedding")
    return np.hstack([x[j * tau : j * tau + n] for j in range(dim)])


def window_clouds(X: np.ndarray, w: int, step: int) -> Iterator[tuple[int, np.ndarray]]:
    """Sliding windows of a multivariate series (T,k): yields (end_index_exclusive-1, window (w,k)); the point cloud is
    the w days as points in R^k (Gidea-Katz construction)."""
    X = np.asarray(X, float)
    for end in range(w - 1, X.shape[0], step):
        yield end, X[end - w + 1 : end + 1]


# ----------------------------------------------------------------------------------------------- window features


def standardise_window(W: np.ndarray) -> np.ndarray:
    """Column-wise z-score inside the window (removes the volatility level of each series)."""
    s = W.std(axis=0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    return (W - W.mean(axis=0)) / s


def corr_features(W: np.ndarray) -> dict[str, float]:
    """Own baselines from the window correlation matrix: largest eigenvalue, mean pairwise correlation."""
    C = np.atleast_2d(np.corrcoef(W, rowvar=False))
    k = C.shape[0]
    lam1 = float(np.linalg.eigvalsh(C)[-1])
    mean_corr = float("nan") if k < 2 else float((C.sum() - k) / (k * (k - 1)))
    return {"lambda1": lam1, "mean_corr": mean_corr}


def tda_features(W: np.ndarray, standardise: bool = True) -> dict[str, float]:
    """H1 landscape L1/L2 norms, H1 and H0 total persistence of the Rips filtration of the window cloud (ripser)."""
    Z = standardise_window(W) if standardise else np.asarray(W, float)
    h0, h1 = ripser_diagrams(Z, maxdim=1)
    return {
        "h1_L1": landscape_norm(h1, 1),
        "h1_L2": landscape_norm(h1, 2),
        "h1_total": total_persistence(h1),
        "h0_total": total_persistence(h0),
        "h1_max_life": float(lifetimes(h1).max()) if len(h1) else 0.0,
    }


# ----------------------------------------------------------------------------------------------- significance


def null_max_lifetime(
    sampler: Callable[[np.random.Generator], np.ndarray], reps: int, alpha: float, rng: np.random.Generator, dim: int = 1
) -> tuple[float, np.ndarray]:
    """Null-calibrated significance threshold: (1-alpha)-quantile of the maximal H_dim lifetime over ``reps`` clouds
    drawn by ``sampler`` (a model of 'no topology').  Returns (threshold, null maxima).  A class is called significant if
    its lifetime exceeds the threshold; the threshold is specific to the sampler, sample size and scale."""
    mx = np.empty(reps)
    for r in range(reps):
        dg = ripser_diagrams(sampler(rng), maxdim=dim)[dim]
        mx[r] = lifetimes(dg).max() if len(dg) else 0.0
    return float(np.quantile(mx, 1 - alpha)), mx


def count_significant(dgm: np.ndarray, threshold: float) -> int:
    return int(np.sum(lifetimes(dgm) > threshold))


# ----------------------------------------------------------------------------------------------- shapes (known topology)


def circle(n: int, r: float = 1.0, noise: float = 0.0, rng: np.random.Generator | None = None, dim: int = 2) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, n)
    X = np.zeros((n, dim))
    X[:, 0], X[:, 1] = r * np.cos(th), r * np.sin(th)
    return X + noise * rng.standard_normal(X.shape)


def two_circles(n: int, r: float = 1.0, gap: float = 4.0, noise: float = 0.0, rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng(0)
    a, b = circle(n // 2, r, 0, rng), circle(n - n // 2, r, 0, rng)
    b[:, 0] += gap * r
    X = np.vstack([a, b])
    return X + noise * rng.standard_normal(X.shape)


def figure_eight(n: int, r: float = 1.0, noise: float = 0.0, rng: np.random.Generator | None = None):
    """Two circles of radius r tangent at the origin (wedge of two circles: H1 = 2)."""
    rng = rng or np.random.default_rng(0)
    a, b = circle(n // 2, r, 0, rng), circle(n - n // 2, r, 0, rng)
    a[:, 0] -= r
    b[:, 0] += r
    X = np.vstack([a, b])
    return X + noise * rng.standard_normal(X.shape)


def sphere(n: int, r: float = 1.0, noise: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    X = rng.standard_normal((n, 3))
    X = r * X / np.linalg.norm(X, axis=1, keepdims=True)
    return X + noise * rng.standard_normal(X.shape)


def torus(n: int, R: float = 2.0, r: float = 1.0, noise: float = 0.0, rng: np.random.Generator | None = None):
    """Torus in R^3, uniformly distributed in AREA (rejection sampling on the tube angle)."""
    rng = rng or np.random.default_rng(0)
    u = rng.uniform(0, 2 * np.pi, 4 * n)
    # accept (u, v) with probability (R + r cos v)/(R + r): the area element of the torus
    v = rng.uniform(0, 2 * np.pi, 4 * n)
    keep = rng.uniform(0, 1, 4 * n) < (R + r * np.cos(v)) / (R + r)
    u, v = u[keep][:n], v[keep][:n]
    X = np.column_stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)])
    return X + noise * rng.standard_normal(X.shape)


def clifford_torus(n: int, noise: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Flat torus S^1 x S^1 in R^4 (each circle radius 1): uniform in angles; easier for H2 than the donut."""
    rng = rng or np.random.default_rng(0)
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    X = np.column_stack([np.cos(u), np.sin(u), np.cos(v), np.sin(v)])
    return X + noise * rng.standard_normal(X.shape)
