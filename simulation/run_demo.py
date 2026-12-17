"""Synthetic demonstration of TG-GRCTD.

A task network is planted into a synthetic background and two questions of the
simulations in the paper are asked again:

  1. Planted in both modalities: is the network recovered by the full model, and not
     with the permuted task graph or with no graphs?
  2. Nothing planted: does the full model stay at zero?

The background is synthetic, so the numbers differ from those of the paper, where the
background is real connectivity. The checks at the end are fixed in this file and the
script exits with status 1 if one of them fails.

Usage:  python simulation/run_demo.py            (about 2 minutes on a laptop CPU)
"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tggrctd as tg                      # noqa: E402
import planting as pl                     # noqa: E402

# ---------------------------------------------------------------- settings
N_NODES = 30
IU = np.triu_indices(N_NODES, 1)
N_EDGES = len(IU[0])
N_PARTICIPANTS = 12
RUNS, BLOCKS_PER_RUN, FRAMES_PER_BLOCK = 3, 8, 10
N_COMPONENTS, N_SHARED, RANK = 12, 1, 4
GAMMA, DATA_WEIGHT, N_STARTS = 30.0, 0.03, 5
N_BACKGROUND = 40             # background components per modality
TASK_FRACTION = 0.045         # energy share of the planted component at full amplitude
NOISE_FRACTION = 0.30         # white noise as a share of the background energy
SETTINGS = {                  # (EEG amplitude, BOLD amplitude), relative to full
    'planted': (1.0, 1.0),
    'nothing': (0.0, 0.0),
}
ARMS = ('full', 'permuted', 'no_graphs')
SEED = 20261217


def random_network(rng):
    w = rng.standard_normal(RANK)
    w[np.abs(w) < 0.3] = 0.3
    return pl.planted_network(N_NODES, IU, rng, eigenvalues=w)


def background(rng, n_frames):
    """Structured components with slow random time courses, plus white noise."""
    bg = np.zeros((n_frames, N_EDGES))
    for k in range(N_BACKGROUND):
        tc = np.convolve(rng.standard_normal(n_frames + 20), np.ones(5) / 5, 'same')[10:n_frames + 10]
        bg += np.outer(tc, random_network(rng)) * (0.85 ** k)
    nz = rng.standard_normal((n_frames, N_EDGES))
    nz *= np.sqrt(NOISE_FRACTION / (1 - NOISE_FRACTION)) * np.linalg.norm(bg) / np.linalg.norm(nz)
    return bg + nz


def simulate(participant):
    """Background, design and planted networks of one synthetic participant. The two
    settings share the background and differ only in the planted amplitude."""
    rng = np.random.default_rng(SEED + participant)
    n_blocks = RUNS * BLOCKS_PER_RUN
    block = np.repeat(np.arange(n_blocks), FRAMES_PER_BLOCK)
    run = block // BLOCKS_PER_RUN
    condition = ((block % BLOCKS_PER_RUN) % 2 == 1).astype(int)     # rest, task, rest, ...
    design = pl.block_design(condition, run)
    out = dict(block=block, run=run, condition=condition, design=design,
               groups=np.zeros(len(block), int), bg={}, net={}, unit={})
    for name in ('EEG', 'BOLD'):
        B = background(rng, len(block))
        w = random_network(rng)
        sig = np.outer(design, w)
        # amplitude at which the planted component carries TASK_FRACTION of the energy
        unit = np.sqrt(TASK_FRACTION / (1 - TASK_FRACTION)) * np.linalg.norm(B) / np.linalg.norm(sig)
        out['bg'][name], out['net'][name], out['unit'][name] = B, w, unit
    return out


def fit_arm(arm, Xe, Xm, d, rng):
    groups, block, condition = d['groups'], d['block'], d['condition']
    if arm == 'no_graphs':
        Z = np.zeros((len(groups), len(groups)))
        return tg.fit_multistart(Xe, Xm, RANK, N_NODES, IU, groups, Z, Z, None, gamma=0.0,
                                 n_starts=N_STARTS, n_components=N_COMPONENTS, n_shared=N_SHARED)[0]
    labels = tg.permute_block_labels(block, groups, rng) if arm == 'permuted' else condition
    lap_task = tg.task_graph_laplacian(block, labels, groups)
    lap_e = (DATA_WEIGHT / GAMMA) * tg.data_graph_laplacian(Xe, groups)
    lap_m = (DATA_WEIGHT / GAMMA) * tg.data_graph_laplacian(Xm, groups)
    return tg.fit_multistart(Xe, Xm, RANK, N_NODES, IU, groups, lap_e, lap_m, lap_task, gamma=GAMMA,
                             n_starts=N_STARTS, n_components=N_COMPONENTS, n_shared=N_SHARED)[0]


def measures(best, d):
    """Task locking: |correlation| of the shared time course with the design.
    Recovery: cosine between the estimated and the planted network, with the sign of
    the component set by its time course."""
    c = float(np.corrcoef(best['V'][0][:, 0], d['design'])[0, 1])
    sg = 1.0 if c >= 0 else -1.0
    rec_e = sg * float(best['S'][0][0] @ d['net']['EEG'])
    rec_m = sg * float(best['S'][1][0] @ d['net']['BOLD'])
    return abs(c), rec_e, rec_m


def main():
    t0 = time.time()
    rows = []
    for s in range(N_PARTICIPANTS):
        d = simulate(s)
        for setting, (ae, am) in SETTINGS.items():
            Xe = pl.plant(d['bg']['EEG'], d['design'], d['net']['EEG'], ae * d['unit']['EEG'])
            Xm = pl.plant(d['bg']['BOLD'], d['design'], d['net']['BOLD'], am * d['unit']['BOLD'])
            for arm in ARMS:
                best = fit_arm(arm, Xe, Xm, d, np.random.default_rng(1000 + s))
                lock, rec_e, rec_m = measures(best, d)
                rows.append(dict(participant=s + 1, setting=setting, arm=arm,
                                 task_locking=lock, recovery_eeg=rec_e, recovery_bold=rec_m))
        print('participant %d of %d done (%.0f s)' % (s + 1, N_PARTICIPANTS, time.time() - t0), flush=True)

    with open(os.path.join(HERE, 'demo_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6f' % v if isinstance(v, float) else v) for k, v in r.items()})

    def mean(setting, arm, key):
        return float(np.mean([r[key] for r in rows if r['setting'] == setting and r['arm'] == arm]))

    print('')
    print('mean over %d synthetic participants' % N_PARTICIPANTS)
    print('%-10s %-11s %12s %13s %14s' % ('setting', 'arm', 'task locking', 'recovery EEG', 'recovery BOLD'))
    for setting in SETTINGS:
        for arm in ARMS:
            print('%-10s %-11s %12.3f %13.3f %14.3f' % (setting, arm, mean(setting, arm, 'task_locking'),
                                                        mean(setting, arm, 'recovery_eeg'),
                                                        mean(setting, arm, 'recovery_bold')))

    checks = []
    # 1. planted: the full model recovers the network; the two controls do not
    for key in ('recovery_eeg', 'recovery_bold'):
        checks.append(('1  planted, %s: mean of the full model > 0.5' % key,
                       mean('planted', 'full', key) > 0.5))
        for ctrl in ('permuted', 'no_graphs'):
            checks.append(('1  planted, %s: |mean| with %s < 0.2' % (key, ctrl),
                           abs(mean('planted', ctrl, key)) < 0.2))
        rec = np.array([r[key] for r in rows if r['setting'] == 'planted' and r['arm'] == 'full'])
        checks.append(('1  planted, %s: full model > 0.9 in every participant' % key, bool((rec > 0.9).all())))
    # 2. nothing planted: no network is produced
    for key in ('recovery_eeg', 'recovery_bold'):
        checks.append(('2  nothing planted, %s: |mean| of the full model < 0.1' % key,
                       abs(mean('nothing', 'full', key)) < 0.1))
    print('')
    for text, ok in checks:
        print('%s  %s' % ('PASS' if ok else 'FAIL', text))
    print('runtime %.0f s' % (time.time() - t0))
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == '__main__':
    main()
