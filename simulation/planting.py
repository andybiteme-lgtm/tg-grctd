"""Planting a task component into connectivity data (Methods, Simulations).

The functions work on any frames x edges matrix. In the paper the background is the
real connectivity of the XP1 participants; that dataset is public but is not
redistributed here (see README). The demo applies the same steps to a synthetic
background.
"""
import numpy as np


def shuffle_block_labels(block, condition, rng):
    """Shuffle the task labels at the level of blocks, keeping the number of task
    blocks. `block` and `condition` are per frame, for one run."""
    block = np.asarray(block)
    condition = np.asarray(condition)
    ub = np.unique(block)
    bc = np.array([int(condition[block == x][0]) for x in ub])
    k = int((bc == 1).sum())
    pick = set(rng.choice(ub, size=k, replace=False).tolist())
    return np.array([1 if int(x) in pick else 0 for x in block], int)


def planted_network(n_nodes, iu, rng, eigenvalues=(1.0, -0.8, 0.6, -0.4)):
    """Random symmetric network whose rank is the number of eigenvalues given (4 in the
    paper); returned as a unit-norm vector of upper-triangle edges. In the paper the
    relative eigenvalues followed those of the task-minus-rest pattern of the real data;
    the default here is an arbitrary mixed-sign profile."""
    lam = np.asarray(eigenvalues, float)
    Q, _ = np.linalg.qr(rng.standard_normal((n_nodes, len(lam))))
    A = Q @ np.diag(lam) @ Q.T
    v = (0.5 * (A + A.T))[iu]
    return v / np.linalg.norm(v)


def block_design(condition, run):
    """Block design: the condition labels with the mean removed within each run."""
    z = np.asarray(condition, float).copy()
    run = np.asarray(run)
    for r in np.unique(run):
        m = run == r
        z[m] -= z[m].mean()
    return z


def plant(X, design, network, amplitude):
    """Add amplitude * design(t) * network to every frame of X."""
    return np.asarray(X, float) + amplitude * np.outer(design, network)


def task_minus_rest_projection(X, condition, network):
    """Mean projection of the task frames on a network minus that of the rest frames.
    In the paper the planted amplitude was chosen so that this difference, for the
    planted network, matched the difference measured in the real data of the modality."""
    y = np.asarray(X, float) @ network
    condition = np.asarray(condition)
    return float(y[condition == 1].mean() - y[condition == 0].mean())
