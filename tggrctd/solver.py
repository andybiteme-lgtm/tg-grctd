"""Solver of TG-GRCTD.

Model. Each modality p (EEG, BOLD) is a frames x edges matrix X_p, approximated by
    X_p ~ V_p S_p,
where the rows of S_p are networks (edge vectors of symmetric matrices of rank <= `rank`,
unit Euclidean norm) and the columns of V_p are their time courses. The first `n_shared`
time courses are the same in the two modalities.

Objective.
    ||X_e - V_e S_e||^2 + ||X_m - V_m S_m||^2
      + gamma * sum over the other time courses v of modality p of  v' L_p v
      + gamma * sum over the shared time courses v of               v' L_shared v
Both matrices are divided by their Frobenius norm first. In the paper L_shared is the
task graph with gamma = 3 in the simulations and L_p is the data graph of modality p
multiplied by 0.03 / gamma, so the data graphs act with weight 0.03.

Updates. Time courses are updated one at a time in closed form (the Laplacians are
diagonalized once); networks are updated by least squares followed by truncation to the
given rank and normalization.
"""
import numpy as np


def edges_to_matrix(v, n_nodes, iu):
    """Symmetric nodes x nodes matrix from a vector of upper-triangle edges."""
    A = np.zeros((n_nodes, n_nodes))
    A[iu] = v
    return A + A.T


def truncate_rank(v, n_nodes, iu, rank):
    """Keep the `rank` eigenvalues of largest magnitude; return a unit-norm edge vector."""
    A = edges_to_matrix(v, n_nodes, iu)
    w, V = np.linalg.eigh(A)
    o = np.argsort(-np.abs(w))[:rank]
    B = sum(w[i] * np.outer(V[:, i], V[:, i]) for i in o)
    u = B[iu]
    n = np.linalg.norm(u)
    return u / n if n > 1e-12 else u


def _eigh_blocks(lap, groups):
    groups = np.asarray(groups)
    out = []
    for u in np.unique(groups):
        idx = np.flatnonzero(groups == u)
        lam, Q = np.linalg.eigh(lap[np.ix_(idx, idx)])
        out.append((idx, Q, np.maximum(lam, 0.0)))
    return out


def _solve_shift(blocks, rhs, gam, c, T):
    """Solve (gam * L + c * I) v = rhs with L given by its eigendecomposition."""
    v = np.empty(T)
    for idx, Q, lam in blocks:
        v[idx] = Q @ ((Q.T @ rhs[idx]) / (gam * lam + c))
    return v


def fit(Xe, Xm, rank, n_nodes, iu, groups, lap_e, lap_m, lap_shared=None, gamma=0.0,
        n_components=12, n_shared=1, seed=0, max_iter=400, tol=1e-5):
    """One run of the alternating updates from a random start.

    Xe, Xm       frames x edges matrices of the two modalities (same frames)
    rank         largest tensor rank of a network
    n_nodes, iu  number of nodes and np.triu_indices(n_nodes, 1)
    groups       group label per frame (Laplacians are block diagonal over groups)
    lap_e, lap_m Laplacians for the time courses that are not shared
    lap_shared   Laplacian for the shared time courses (default: lap_e + lap_m)
    gamma        weight of the graph terms; 0 switches all graphs off

    Returns a dict with S (two arrays, components x edges), V (two arrays,
    frames x components), obj, iters and converged.
    """
    R, C = n_components, n_shared
    rng = np.random.default_rng(seed)
    T = len(Xe)
    Xe = Xe / np.linalg.norm(Xe)
    Xm = Xm / np.linalg.norm(Xm)
    S = [np.array([truncate_rank(rng.standard_normal(Xe.shape[1]), n_nodes, iu, rank) for _ in range(R)]),
         np.array([truncate_rank(rng.standard_normal(Xm.shape[1]), n_nodes, iu, rank) for _ in range(R)])]
    V = [rng.standard_normal((T, R)) * 0.1, rng.standard_normal((T, R)) * 0.1]
    V[1][:, :C] = V[0][:, :C]
    use = gamma > 0
    LS = (lap_e + lap_m) if lap_shared is None else lap_shared
    be = _eigh_blocks(lap_e, groups) if use else None
    bm = _eigh_blocks(lap_m, groups) if use else None
    bs = _eigh_blocks(LS, groups) if use else None
    X = [Xe, Xm]
    prev = np.inf
    obj = np.inf
    for it in range(max_iter):
        # time courses, one column at a time
        G = [S[p] @ S[p].T for p in range(2)]
        Mx = [X[p] @ S[p].T for p in range(2)]
        for j in range(R):
            if j < C:
                rhs = np.zeros(T)
                cden = 0.0
                for p in range(2):
                    rhs += Mx[p][:, j] - V[p] @ G[p][:, j] + V[p][:, j] * G[p][j, j]
                    cden += G[p][j, j]
                cden = max(cden, 1e-12)
                v = (_solve_shift(bs, rhs, gamma * cden, cden, T) if use else rhs / cden)
                V[0][:, j] = v
                V[1][:, j] = v
            else:
                for p, bp in ((0, be), (1, bm)):
                    r = Mx[p][:, j] - V[p] @ G[p][:, j] + V[p][:, j] * G[p][j, j]
                    c = max(G[p][j, j], 1e-12)
                    V[p][:, j] = (_solve_shift(bp, r, gamma * c, c, T) if use else r / c)
        # networks: least squares, then rank truncation and normalization
        for p in range(2):
            Sp = np.linalg.lstsq(V[p], X[p], rcond=None)[0]
            S[p] = np.array([truncate_rank(Sp[r], n_nodes, iu, rank) for r in range(R)])
        obj = float(np.linalg.norm(Xe - V[0] @ S[0]) ** 2 + np.linalg.norm(Xm - V[1] @ S[1]) ** 2)
        if use:
            for p, Lp in ((0, lap_e), (1, lap_m)):
                Bp = V[p][:, C:]
                obj += float(gamma * np.trace(Bp.T @ Lp @ Bp))
            obj += float(gamma * np.trace(V[0][:, :C].T @ LS @ V[0][:, :C]))
        if it > 5 and prev - obj < tol * max(prev, 1e-12):
            break
        prev = obj
    return dict(S=S, V=V, obj=obj, iters=it + 1, converged=bool(it + 1 < max_iter))


def fit_multistart(Xe, Xm, rank, n_nodes, iu, groups, lap_e, lap_m, lap_shared=None,
                   gamma=0.0, n_starts=5, **kw):
    """Run `fit` from n_starts random starts (seeds 0, 100, 200, ...) and keep the run
    with the lowest objective among those that stopped before max_iter (among all runs
    if none did). Returns (best run, list of all runs)."""
    runs = [fit(Xe, Xm, rank, n_nodes, iu, groups, lap_e, lap_m, lap_shared=lap_shared,
                gamma=gamma, seed=100 * k, **kw) for k in range(n_starts)]
    ok = [r for r in runs if r['converged']]
    best = min(ok if ok else runs, key=lambda r: r['obj'])
    return best, runs
