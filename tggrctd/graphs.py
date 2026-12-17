"""Graphs over frames used by TG-GRCTD.

Every function returns a normalized graph Laplacian I - D^(-1/2) W D^(-1/2) of size
frames x frames. `groups` gives one label per frame; frames with different labels are
never linked (the Laplacian is block diagonal). In the paper every fit uses the frames
of one participant, so `groups` is constant.
"""
import numpy as np


def _normalized_laplacian(W):
    """Normalized Laplacian of a weight matrix; the diagonal of W is ignored."""
    n = len(W)
    W = np.array(W, float)
    np.fill_diagonal(W, 0.0)
    deg = W.sum(1)
    dm = np.where(deg > 0, deg ** -0.5, 0.0)
    Lb = np.eye(n) - (dm[:, None] * W * dm[None, :])
    return 0.5 * (Lb + Lb.T)


def _scale_to_trace(out, groups):
    """Scale each diagonal block so that its trace equals its number of frames."""
    groups = np.asarray(groups)
    for u in np.unique(groups):
        idx = np.flatnonzero(groups == u)
        tr = float(np.trace(out[np.ix_(idx, idx)]))
        if tr > 1e-12:
            out[np.ix_(idx, idx)] *= len(idx) / tr
    return out


def position_in_block(block):
    """Index of each frame inside its block (0, 1, 2, ... in order of appearance)."""
    block = np.asarray(block)
    p = np.zeros(len(block), int)
    cnt = {}
    for i, b in enumerate(block):
        b = int(b)
        p[i] = cnt.get(b, 0)
        cnt[b] = p[i] + 1
    return p


def task_graph_laplacian(block, condition, groups):
    """Task graph.

    Two frames are linked (weight 1) if they have the same condition and the same
    position inside their block, and belong to different blocks.

    block      block number of each frame (unique across runs)
    condition  condition label of each frame (e.g. 0 = rest, 1 = task)
    groups     group label of each frame (no links between groups)
    """
    groups = np.asarray(groups)
    block = np.asarray(block)
    condition = np.asarray(condition)
    T = len(groups)
    out = np.zeros((T, T))
    for u in np.unique(groups):
        idx = np.flatnonzero(groups == u)
        b = block[idx]
        c = condition[idx]
        p = position_in_block(b)
        same = (c[:, None] == c[None, :]) & (p[:, None] == p[None, :]) & (b[:, None] != b[None, :])
        out[np.ix_(idx, idx)] = _normalized_laplacian(same.astype(float))
    return _scale_to_trace(out, groups)


def _knn_gaussian_laplacian(X, groups, k=10):
    X = np.asarray(X, float)
    T = len(X)
    out = np.zeros((T, T))
    groups = np.asarray(groups)
    for u in np.unique(groups):
        idx = np.flatnonzero(groups == u)
        n = idx.size
        if n < 2:
            continue
        Z = X[idx]
        sq = (Z * Z).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
        iu = np.triu_indices(n, 1)
        dl = float(np.sqrt(np.median(d2[iu])))
        dl = dl if dl > 0 else 1.0
        W = np.exp(-d2 / (dl ** 2))
        np.fill_diagonal(W, 0.0)
        if k is not None and k < n - 1:
            keep = np.zeros_like(W, dtype=bool)
            nn = np.argsort(-W, axis=1)[:, :k]
            rows = np.repeat(np.arange(n), k)
            keep[rows, nn.ravel()] = True
            W = np.where(keep | keep.T, W, 0.0)
        deg = W.sum(1)
        dm = np.where(deg > 0, deg ** -0.5, 0.0)
        Lb = np.eye(n) - (dm[:, None] * W * dm[None, :])
        out[np.ix_(idx, idx)] = 0.5 * (Lb + Lb.T)
    return out


def data_graph_laplacian(X, groups, k=10):
    """Data graph of one modality.

    Each frame is linked to its k nearest frames (a link is kept if either frame has
    the other among its k nearest). Weights are Gaussian in the Euclidean distance
    between the connectivity vectors, with the bandwidth set to the square root of the
    median squared distance over all pairs of frames.

    X  frames x edges connectivity matrix of the modality
    """
    return _scale_to_trace(_knn_gaussian_laplacian(np.asarray(X, float), groups, k).copy(), groups)


def permute_block_labels(block, groups, rng):
    """Permuted block labels for the control with a permuted task graph.

    In each group, half of the blocks (rounded down) are drawn at random and labelled
    1, the others 0. Block sizes and positions inside blocks are unchanged.
    """
    groups = np.asarray(groups)
    block = np.asarray(block)
    out = np.zeros(len(groups), int)
    for u in np.unique(groups):
        idx = np.flatnonzero(groups == u)
        ub = np.unique(block[idx])
        k = len(ub) // 2
        pick = set(rng.choice(ub, size=k, replace=False).tolist())
        out[idx] = np.array([1 if int(b) in pick else 0 for b in block[idx]])
    return out
