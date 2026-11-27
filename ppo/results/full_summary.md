# Full experiment summary

Gap to best known value in %, mean over instances and seeds (n = number of instance-seed results available).
Reference values: bks.py (JSPLIB, checked 27 Nov 2026). Open instances, measured against the best upper bound: ta30, ta32, ta40, ta41, ta42, ta43, ta44, ta46, ta47, ta48, ta49, ta50.

| Method | 15x15 | 20x15 | 20x20 | 30x15 | All |
|---|---|---|---|---|---|
| PPO greedy, Max-Plus | 15.3 (n=30) | 16.7 (n=30) | 16.4 (n=30) | 20.4 (n=30) | 17.2 (n=120) |
| PPO sampling, Max-Plus | 7.9 (n=30) | 9.7 (n=30) | 8.6 (n=30) | 13.7 (n=30) | 10.0 (n=120) |
| PPO greedy, structural | 20.7 (n=30) | 21.4 (n=30) | 22.3 (n=30) | 22.4 (n=30) | 21.7 (n=120) |
| PPO sampling, structural | 9.4 (n=30) | 11.6 (n=30) | 11.7 (n=30) | 13.8 (n=30) | 11.6 (n=120) |
| Randomised FIFO, same budget | 19.2 (n=30) | 23.6 (n=30) | 23.8 (n=30) | 24.6 (n=30) | 22.8 (n=120) |
| Randomised FIFO, same time | 16.3 (n=30) | 21.4 (n=30) | 21.2 (n=30) | 23.1 (n=30) | 20.5 (n=120) |
| Random in mask, same budget | 25.1 (n=30) | 31.3 (n=30) | 31.6 (n=30) | 31.9 (n=30) | 30.0 (n=120) |
| FIFO | 23.9 (n=30) | 31.4 (n=30) | 27.4 (n=30) | 31.2 (n=30) | 28.5 (n=120) |
| MWKR | 26.9 (n=30) | 28.6 (n=30) | 27.9 (n=30) | 31.2 (n=30) | 28.6 (n=120) |
| CP-SAT (5 min) | 0.0 (n=10) | 1.0 (n=10) | 1.4 (n=10) | 2.2 (n=10) | 1.2 (n=40) |
| CP-SAT (1 s, like PPO greedy) | 4.8 (n=10) | 12.4 (n=10) | 11.5 (n=10) | 16.2 (n=10) | 11.2 (n=40) |
| CP-SAT (same time as PPO sampling) | 0.1 (n=10) | 1.8 (n=10) | 2.6 (n=10) | 3.4 (n=10) | 2.0 (n=40) |

## Largest instances ta41-ta80 (policy trained on 15x15 only, budget 100 schedules)

| Method | 30x20 | 50x15 | 50x20 | 100x20 |
|---|---|---|---|---|
| PPO greedy, Max-Plus | 21.2 (n=30) | 13.8 (n=30) | 13.8 (n=30) | 7.9 (n=30) |
| PPO sampling (100), Max-Plus | 16.6 (n=30) | 11.3 (n=30) | 12.0 (n=30) | 6.6 (n=30) |
| Randomised FIFO (100) | 31.7 (n=30) | 18.2 (n=30) | 22.3 (n=30) | 11.5 (n=30) |
| Random in mask (100) | 39.9 (n=30) | 23.1 (n=30) | 29.7 (n=30) | 14.9 (n=30) |
| FIFO | 31.2 (n=30) | 20.7 (n=30) | 23.9 (n=30) | 13.6 (n=30) |
| MWKR | 33.6 (n=30) | 23.5 (n=30) | 24.7 (n=30) | 12.1 (n=30) |

PPO sampling vs randomised FIFO (100 each): 120 wins, 0 losses, p = 1.5e-36

PPO greedy vs single FIFO: 118 wins, 2 losses, p = 1.1e-32

## Paired comparisons over all instance-seed pairs (exact two-sided sign test)

| Comparison | Wins | Losses | p-value |
|---|---|---|---|
| PPO sampling (MP) vs randomised FIFO, same budget | 120 | 0 | 1.5e-36 |
| PPO sampling (MP) vs randomised FIFO, same time | 120 | 0 | 1.5e-36 |
| PPO greedy (MP) vs single FIFO | 117 | 3 | 4.3e-31 |
| PPO greedy: Max-Plus vs structural mask | 93 | 27 | 1.1e-09 |
| PPO sampling: Max-Plus vs structural mask | 99 | 19 | 3.1e-14 |

CP-SAT: 40 instances, 11 proven optimal, mean time 238 s.
PPO on ta01-ta40: greedy 0.66 s per instance, sampling (1,000) 89 s per instance.

## Explanations (greedy PPO, Max-Plus mask, seed 0)

* Decision counterfactuals exact and minimal: 459440/459440
* Schedule slack exact: 13750/13750
* Mean explanation time: 145.8 ms per decision (40 instances)
* Decisions with near-tied policy probabilities (top two within 0.1): 366/8792 multi-choice decisions
* Decisions choosing a later-starting job than another admissible one: 970/13750

## Mean gap per seed, then mean +- standard deviation over seeds (ta01-ta40)

| Method | 15x15 | 20x15 | 20x20 | 30x15 | All |
|---|---|---|---|---|---|
| PPO greedy, Max-Plus | 15.3 +- 0.5 | 16.7 +- 0.6 | 16.4 +- 1.3 | 20.4 +- 2.1 | 17.2 +- 0.6 |
| PPO sampling, Max-Plus | 7.9 +- 0.3 | 9.7 +- 0.4 | 8.6 +- 0.3 | 13.7 +- 0.9 | 10.0 +- 0.3 |
| PPO greedy, structural | 20.7 +- 3.6 | 21.4 +- 4.0 | 22.3 +- 5.2 | 22.4 +- 3.2 | 21.7 +- 4.0 |
| PPO sampling, structural | 9.4 +- 1.2 | 11.6 +- 0.7 | 11.7 +- 0.6 | 13.8 +- 1.3 | 11.6 +- 0.9 |
| Randomised FIFO, same time | 16.3 +- 0.3 | 21.4 +- 0.2 | 21.2 +- 0.1 | 23.1 +- 0.2 | 20.5 +- 0.1 |

## Largest instances: mean +- sd over seeds

| Method | 30x20 | 50x15 | 50x20 | 100x20 |
|---|---|---|---|---|
| PPO greedy, Max-Plus | 21.2 +- 1.0 | 13.8 +- 0.5 | 13.8 +- 1.1 | 7.9 +- 1.9 |
| PPO sampling (100), Max-Plus | 16.6 +- 0.5 | 11.3 +- 0.9 | 12.0 +- 1.3 | 6.6 +- 1.5 |
| Randomised FIFO (100) | 31.7 +- 0.3 | 18.2 +- 0.2 | 22.3 +- 0.2 | 11.5 +- 0.1 |
