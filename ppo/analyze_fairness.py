"""CP-SAT fairness summary -> results/fairness_summary.md (no torch or ortools needed)."""
import json, math, os, statistics as S
from bks import BKS

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results')
J = lambda f: json.load(open(os.path.join(R, f))) if os.path.exists(os.path.join(R, f)) else {}
ev = J('eval_seed0.json'); c1 = J('cpsat_1core.json'); cl = J('cpsat_large_matched.json'); cm = J('cpsat_matched.json')
gap = lambda v, b: 100.0 * (v - b) / b
SMALL = [('15x15', 1, 10), ('20x15', 11, 20), ('20x20', 21, 30), ('30x15', 31, 40)]
LARGE = [('30x20', 41, 50), ('50x15', 51, 60), ('50x20', 61, 70), ('100x20', 71, 80)]


def sign(a, b):
    w = sum(x < y for x, y in zip(a, b)); l = sum(x > y for x, y in zip(a, b)); k = w + l
    p = 1.0 if k == 0 else min(1.0, 2 * sum(math.comb(k, i) for i in range(min(w, l) + 1)) / 2 ** k)
    return w, l, p


def cell(vals):
    return f'{S.mean(vals):.1f} (n={len(vals)})' if vals else 'n/a'


def row(label, groups, getter):
    out = []
    for g, lo, hi in groups:
        v = [getter(f'ta{i:02d}') for i in range(lo, hi + 1)]
        v = [x for x in v if x is not None]
        out.append(cell(v))
    return f'| {label} | ' + ' | '.join(out) + ' |'


def cp(src, key):
    def f(n):
        r = (src.get(n) or {}).get(key) or {}
        return gap(r['makespan'], BKS[n]) if r.get('makespan') else None
    return f


def pp(key):
    return lambda n: gap(ev[n][key], BKS[n]) if n in ev else None


L = ['# CP-SAT fairness checks (PPO seed 0 as reference)', '',
     'Gap to best known value in %. CP-SAT gets the same wall-clock time PPO used on each instance.', '']
if c1:
    L += ['## ta01-ta40, CP-SAT on one CPU core', '', '| Method | ' + ' | '.join(g for g, _, _ in SMALL) + ' |',
          '|---' * (len(SMALL) + 1) + '|',
          row('PPO greedy, Max-Plus (seed 0)', SMALL, pp('ppo_greedy')),
          row('PPO sampling 1000, Max-Plus (seed 0)', SMALL, pp('ppo_sample_best')),
          row('CP-SAT 1 s, all cores', SMALL, cp(cm, 't1')),
          row('CP-SAT 1 s, 1 core', SMALL, cp(c1, 't1_1core')),
          row('CP-SAT PPO-sampling time, all cores', SMALL, cp(cm, 'tppo')),
          row('CP-SAT PPO-sampling time, 1 core', SMALL, cp(c1, 'tppo_1core'))]
if cl:
    L += ['', '## ta41-ta80, CP-SAT with PPO time', '', '| Method | ' + ' | '.join(g for g, _, _ in LARGE) + ' |',
          '|---' * (len(LARGE) + 1) + '|',
          row('PPO greedy, Max-Plus (seed 0)', LARGE, pp('ppo_greedy')),
          row('PPO sampling 100, Max-Plus (seed 0)', LARGE, pp('ppo_sample_best'))]
    for key, lab in [('tgreedy_all', 'CP-SAT PPO-greedy time, all cores'), ('tgreedy_1core', 'CP-SAT PPO-greedy time, 1 core'),
                     ('tppo_all', 'CP-SAT PPO-sampling time, all cores'), ('tppo_1core', 'CP-SAT PPO-sampling time, 1 core')]:
        L.append(row(lab, LARGE, cp(cl, key)))
    fails = {k: sum(1 for n in cl if k in cl[n] and not cl[n][k]['makespan']) for k in
             ['tgreedy_all', 'tgreedy_1core', 'tppo_all', 'tppo_1core']}
    L += ['', 'CP-SAT runs with no solution in the time limit (counted as losses for CP-SAT below): '
          + ', '.join(f'{k}: {v}' for k, v in fails.items())]
# paired sign tests, PPO (seed 0) vs CP-SAT; CP-SAT without a solution counts as a PPO win
L += ['', '## Paired sign tests, PPO (seed 0) vs CP-SAT with matched time', '',
      '| Instances | PPO | CP-SAT setting | PPO wins | CP-SAT wins | p-value |', '|---|---|---|---|---|---|']
tests = [('ta01-ta40', 1, 40, 'ppo_greedy', c1, 't1_1core', '1 s, 1 core'),
         ('ta01-ta40', 1, 40, 'ppo_sample_best', c1, 'tppo_1core', 'same time, 1 core'),
         ('ta41-ta80', 41, 80, 'ppo_greedy', cl, 'tgreedy_all', 'greedy time, all cores'),
         ('ta41-ta80', 41, 80, 'ppo_greedy', cl, 'tgreedy_1core', 'greedy time, 1 core'),
         ('ta41-ta80', 41, 80, 'ppo_sample_best', cl, 'tppo_all', 'same time, all cores'),
         ('ta41-ta80', 41, 80, 'ppo_sample_best', cl, 'tppo_1core', 'same time, 1 core')]
for lab, lo, hi, pk, src, ck, cl_lab in tests:
    a, b = [], []
    for i in range(lo, hi + 1):
        n = f'ta{i:02d}'
        r = (src.get(n) or {}).get(ck)
        if n not in ev or r is None:
            continue
        a.append(ev[n][pk]); b.append(r['makespan'] if r['makespan'] else float('inf'))
    if a:
        w, l, p = sign(a, b)
        L.append(f'| {lab} | {pk.replace("ppo_", "").replace("_best", "")} | {cl_lab} | {w} | {l} | {p:.2g} |')
open(os.path.join(R, 'fairness_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
