# CP-SAT fairness checks (PPO seed 0 as reference)

Gap to best known value in %. CP-SAT gets the same wall-clock time PPO used on each instance.

## ta01-ta40, CP-SAT on one CPU core

| Method | 15x15 | 20x15 | 20x20 | 30x15 |
|---|---|---|---|---|
| PPO greedy, Max-Plus (seed 0) | 14.7 (n=10) | 17.4 (n=10) | 15.6 (n=10) | 18.3 (n=10) |
| PPO sampling 1000, Max-Plus (seed 0) | 7.6 (n=10) | 9.6 (n=10) | 8.4 (n=10) | 13.1 (n=10) |
| CP-SAT 1 s, all cores | 4.8 (n=10) | 12.4 (n=10) | 11.5 (n=10) | 16.2 (n=10) |
| CP-SAT 1 s, 1 core | 10.4 (n=10) | 19.8 (n=10) | 19.5 (n=10) | 23.8 (n=10) |
| CP-SAT PPO-sampling time, all cores | 0.1 (n=10) | 1.8 (n=10) | 2.6 (n=10) | 3.4 (n=10) |
| CP-SAT PPO-sampling time, 1 core | 1.3 (n=10) | 7.9 (n=10) | 6.5 (n=10) | 13.5 (n=10) |

## ta41-ta80, CP-SAT with PPO time

| Method | 30x20 | 50x15 | 50x20 | 100x20 |
|---|---|---|---|---|
| PPO greedy, Max-Plus (seed 0) | 20.5 (n=10) | 13.5 (n=10) | 13.0 (n=10) | 6.3 (n=10) |
| PPO sampling 100, Max-Plus (seed 0) | 16.2 (n=10) | 10.5 (n=10) | 10.9 (n=10) | 5.6 (n=10) |
| CP-SAT PPO-greedy time, all cores | 21.7 (n=10) | 15.1 (n=10) | 16.6 (n=10) | 8.6 (n=8) |
| CP-SAT PPO-greedy time, 1 core | 25.0 (n=10) | 15.9 (n=10) | 17.7 (n=10) | 8.3 (n=10) |
| CP-SAT PPO-sampling time, all cores | 11.9 (n=10) | 8.0 (n=10) | 9.6 (n=10) | 5.6 (n=10) |
| CP-SAT PPO-sampling time, 1 core | 21.1 (n=10) | 15.4 (n=10) | 17.7 (n=10) | 8.3 (n=10) |

CP-SAT runs with no solution in the time limit (counted as losses for CP-SAT below): tgreedy_all: 2, tgreedy_1core: 0, tppo_all: 0, tppo_1core: 0

## Paired sign tests, PPO (seed 0) vs CP-SAT with matched time

| Instances | PPO | CP-SAT setting | PPO wins | CP-SAT wins | p-value |
|---|---|---|---|---|---|
| ta01-ta40 | greedy | 1 s, 1 core | 24 | 15 | 0.2 |
| ta01-ta40 | sample | same time, 1 core | 6 | 33 | 1.4e-05 |
| ta41-ta80 | greedy | greedy time, all cores | 31 | 9 | 0.00068 |
| ta41-ta80 | greedy | greedy time, 1 core | 35 | 5 | 1.4e-06 |
| ta41-ta80 | sample | same time, all cores | 10 | 30 | 0.0022 |
| ta41-ta80 | sample | same time, 1 core | 40 | 0 | 1.8e-12 |
