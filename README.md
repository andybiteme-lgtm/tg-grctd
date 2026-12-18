# TG-GRCTD

Task-guided graph-regularized coupled tensor decomposition of simultaneous EEG-fMRI
dynamic connectivity.

EEG and BOLD connectivity are given as two frames x edges matrices with the same frames.
Each is decomposed into components, a time course multiplied by a symmetric network of
tensor rank at most 4. One time course is shared by the two modalities. A network is stored
as its edges (the upper triangle of the symmetric matrix; the diagonal is not modelled). The block design
of the task enters only through a graph on the shared time course (the task graph); the
other time courses are regularized by a data graph of their modality.

## Contents

| path | content |
|---|---|
| `tggrctd/graphs.py` | task graph, data graph, permutation of block labels |
| `tggrctd/solver.py` | alternating updates, rank truncation, random starts |
| `simulation/planting.py` | steps used to plant a task component into connectivity data |
| `simulation/run_demo.py` | demonstration on a synthetic background, with fixed checks |
| `simulation/expected_output.txt` | output of `run_demo.py` on the versions listed below |

## Requirements

Python 3 with numpy. The demonstration was run with Python 3.13 and numpy 2.5.

## Demonstration

    python simulation/run_demo.py

The script takes about two minutes on a laptop CPU and uses fixed seeds. It simulates twelve
synthetic participants (30 nodes, 435 edges; 3 runs of 8 alternating rest and task blocks
of 10 frames). The background of each modality is the sum of 40 components with slow
random time courses and white noise. A task network of rank 4, different in the two
modalities, follows the block design and carries 4.5% of the connectivity energy. A
second setting has nothing planted. Three models are fitted (12 components per modality,
one shared time course, 5 random starts, lowest objective kept):

| model | task graph | data graphs |
|---|---|---|
| full | true block labels, weight 30 | weight 0.03 |
| permuted | half of the blocks drawn at random as task | weight 0.03 |
| no_graphs | none | none |

For each model the script reports task locking (the absolute correlation between the
shared time course and the design) and recovery (the cosine between the estimated and the
planted network), and writes the values of every participant to
`simulation/demo_results.csv`. Expected means over the twelve participants:

| setting | model | task locking | recovery EEG | recovery BOLD |
|---|---|---|---|---|
| planted | full | 1.000 | 0.980 | 0.985 |
| planted | permuted | 0.118 | 0.008 | 0.016 |
| planted | no_graphs | 0.144 | 0.100 | 0.028 |
| nothing | full | 0.385 | 0.002 | -0.011 |
| nothing | permuted | 0.151 | -0.005 | -0.003 |
| nothing | no_graphs | 0.098 | 0.011 | -0.006 |

With a planted network, the full model recovered it in every participant (recovery above
0.9 in both modalities). The script ends with ten checks and exits with status 1 if one
fails: with a planted network, mean recovery of the full model above 0.5, recovery above
0.9 in every participant, and mean recovery of the two controls below 0.2 in absolute
value; with nothing planted, mean recovery of the full model below 0.1 in absolute value.

Scope of the demonstration. It shows the two properties listed above on a synthetic
background. The weight of the task graph is 30, one of the candidate weights of the paper
(0.3, 3, 30). With weight 3 the start with the lowest objective recovered the planted
network in 11 of the 12 participants. The controls fail on average and not in every case: with
no graphs, the planted network was recovered in one of the 12 participants (both
modalities, with a task-locked time course) and the BOLD network alone in one other; with
the permuted task graph it was recovered in none. The simulations of the paper use real connectivity
as background and give different numbers. The effect of coupling on BOLD reported in the
paper is not part of this demonstration.

## Simulations of the paper

The simulations of the paper plant the task component into the connectivity of the nine
participants of the public dataset XP1 (Lioi et al., 2020, Scientific Data 7, 173). That
dataset and data derived from it are not redistributed here. `simulation/planting.py`
contains the steps (shuffling of block labels, a rank-4 network, the block design,
planting at a given amplitude); the preprocessing that leads from the public recordings
to the frames x edges matrices is described in the Methods and Supplementary Note 2 of
the paper.

## Using the solver on other data

    import numpy as np
    import tggrctd as tg

    iu = np.triu_indices(n_nodes, 1)
    groups = np.zeros(n_frames, int)                 # one participant
    gamma = 3.0                                      # weight of the task graph
    lap_task = tg.task_graph_laplacian(block, condition, groups)
    lap_e = (0.03 / gamma) * tg.data_graph_laplacian(Xe, groups)
    lap_m = (0.03 / gamma) * tg.data_graph_laplacian(Xm, groups)
    best, runs = tg.fit_multistart(Xe, Xm, 4, n_nodes, iu, groups, lap_e, lap_m,
                                   lap_task, gamma=gamma, n_starts=5,
                                   n_components=12, n_shared=1)
    shared_time_course = best['V'][0][:, 0]
    eeg_network = tg.edges_to_matrix(best['S'][0][0], n_nodes, iu)
    bold_network = tg.edges_to_matrix(best['S'][1][0], n_nodes, iu)

`Xe` and `Xm` are frames x edges matrices (upper triangle of the connectivity matrix of
each frame, mean removed per edge within each run); `block` gives the block number of
each frame, unique across runs, and `condition` its label (0 rest, 1 task).

## License

MIT License; see `LICENSE.txt`.
