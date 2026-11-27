# Exact Explanations for Deep Reinforcement Learning Schedulers via Max-Plus Algebra

Code, trained policies and all results for the paper

> M. A. Uddin, S. S. M. M. Rahman, J. Gaber, P. Petitjean, F. Cortinovis.
> *Exact Explanations for Deep Reinforcement Learning Schedulers via Max-Plus Algebra.*
> Submitted to Engineering Applications of Artificial Intelligence, 2027.

and its conference version

> M. A. Uddin, J. Gaber, P. Petitjean, F. Cortinovis.
> *Explainable Q-Learning for Manufacturing Scheduling via Max-Plus Feasibility Masking.*
> ICAART 2027 (to appear).

One Max-Plus evaluation per dispatching step gives (a) an action mask that keeps an optimal schedule
reachable (the Giffler–Thompson conflict set), (b) the input features of a PPO policy, and (c) exact,
minimal counterfactual explanations of every decision, verified by re-simulation.

## Repository layout

```
.
├── mpql.py, extensions.py      Max-Plus job shop environment, masks and dispatching rules (shared core)
└── ppo/                        experiments of the paper (masked PPO, explanations, CP-SAT)
    ├── ppo_pilot.py            PPO training and evaluation (Max-Plus or structural mask)
    ├── explain_maxplus.py      decision counterfactuals, residuation (latest times, slack), fidelity checks
    ├── bks.py                  best known values for ta01-ta80, with sources
    ├── instances/              the 80 Taillard instances (ta01-ta80)
    └── results/                all raw results, trained policies (*.pt), summaries, figures
```

## Installation

Python 3.11, CPU only. Exact versions used for the paper:

```
pip install -r requirements.txt
```

## Reproducing the results (`ppo/`)

All scripts resume if interrupted and write their results atomically to `ppo/results/`.
Run them from inside `ppo/`.

| Step | Command | Output | Paper |
|---|---|---|---|
| 1. Train PPO, Max-Plus mask (3 seeds, ~40-110 min each) | `python ppo_pilot.py train --seed S` | `policy_seedS.pt`, `train_log_seedS.csv` | Table 3, Fig. 3c |
| 2. Train PPO, structural mask (ablation) | `python ppo_pilot.py train --seed S --mask structural` | `policy_structural_seedS.pt` | Table 6, Fig. 3 |
| 3. Evaluate on ta01-ta40 | `python ppo_pilot.py eval --seed S [--mask structural] --instances ta01-ta40` | `eval_[structural_]seedS.json` | Tables 4, 5, 6 |
| 4. Same-time control | `python equal_time.py --seed S` | `equal_time_seedS.json` | Table 4 |
| 5. CP-SAT 5 min + explanations | `python cpsat_run.py --limit 300` then `python explain_all.py` | `cpsat.json`, `explain_fidelity.json` | Tables 8, 10 |
| 6. CP-SAT matched time + large instances | `python cpsat_matched.py`; `python ppo_pilot.py eval --seed S --instances ta41-ta80 --budget 100` | `cpsat_matched.json`, `eval_seedS.json` | Tables 7, 8 |
| 7. CP-SAT fairness checks (one core, large instances) | `python cpsat_fairness.py --part AB` | `cpsat_1core.json`, `cpsat_large_matched.json` | Tables 5, 8, 9 |
| 8. Summaries and figures | `python analyze_full.py`, `python analyze_fairness.py`, `python make_figures.py` | `full_summary.md`, `fairness_summary.md`, `figures/` | all |

`S` is 0, 1 and 2.

**Without retraining.** The trained policies are included (`ppo/results/policy_*.pt`), so steps 3-8 can be run
directly. Steps 8 and the analysis scripts need only `numpy` and `matplotlib`.

**Without torch.** `python np_policy.py --instance ta01` runs a trained policy in numpy only (it reads the `.pt`
file directly), reproduces the greedy schedule (makespan 1441 on ta01) and exports the worked example and Gantt
data used in the paper (`example_ta01.json`; then `python make_figures.py`).

**Reference values.** Gaps are computed against `ppo/bks.py` (JSPLIB, checked 27 Nov 2026). The `bks` field
stored inside older `eval_*.json` files is outdated and is not used by the analysis.

## Hardware used

Intel Core i7-1365U (10 cores, 12 threads), 15.6 GB RAM, Windows 11, no GPU. PPO uses 6 PyTorch threads;
CP-SAT uses all 12 hardware threads except in the single-core runs.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
