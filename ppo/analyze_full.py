"""Full-experiment summary: results/full_summary.md and results/full_results.csv.
Uses whatever result files exist, so it can be run after any step."""
import glob, json, math, os, statistics as S
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results')
from bks import BKS, LB, OPEN
GROUPS = [('15x15', 1, 10), ('20x15', 11, 20), ('20x20', 21, 30), ('30x15', 31, 40)]
LARGE = [('30x20', 41, 50), ('50x15', 51, 60), ('50x20', 61, 70), ('100x20', 71, 80)]
J = lambda f: json.load(open(f)) if os.path.exists(f) else {}
seeds = [0, 1, 2]
mp = {s: J(os.path.join(R, f'eval_seed{s}.json')) for s in seeds}
st = {s: J(os.path.join(R, f'eval_structural_seed{s}.json')) for s in seeds}
eq = {s: J(os.path.join(R, f'equal_time_seed{s}.json')) for s in seeds}
cm = J(os.path.join(R, 'cpsat_matched.json')); cp = J(os.path.join(R, 'cpsat.json')); xf = J(os.path.join(R, 'explain_fidelity.json'))
gap = lambda v, b: 100.0 * (v - b) / b

def vals(src, key, names):
    """list of (instance, seed, gap) for the method"""
    return [(n, s, gap(src[s][n][key], BKS[n])) for s in seeds for n in names if n in src[s] and key in src[s][n]]

def sign_test(a, b):
    """two-sided exact sign test on paired values (a better = smaller)"""
    w = sum(x < y for x, y in zip(a, b)); l = sum(x > y for x, y in zip(a, b)); k = w + l
    if k == 0: return w, l, 1.0
    p = sum(math.comb(k, i) for i in range(0, min(w, l) + 1)) / 2 ** k * 2
    return w, l, min(1.0, p)

def paired(src1, k1, src2, k2, names):
    d1 = {(n, s): v for n, s, v in vals(src1, k1, names)}; d2 = {(n, s): v for n, s, v in vals(src2, k2, names)}
    keys = sorted(set(d1) & set(d2)); return [d1[k] for k in keys], [d2[k] for k in keys]

METHODS = [('PPO greedy, Max-Plus', mp, 'ppo_greedy'), ('PPO sampling, Max-Plus', mp, 'ppo_sample_best'),
           ('PPO greedy, structural', st, 'ppo_greedy'), ('PPO sampling, structural', st, 'ppo_sample_best'),
           ('Randomised FIFO, same budget', mp, 'randomised_fifo_best'),
           ('Randomised FIFO, same time', eq, 'randomised_fifo_equal_time'),
           ('Random in mask, same budget', mp, 'random_in_mask_best'), ('FIFO', mp, 'FIFO'), ('MWKR', mp, 'MWKR')]
lines = ['# Full experiment summary', '', 'Gap to best known value in %, mean over instances and seeds '
         '(n = number of instance-seed results available).',
         f'Reference values: bks.py (JSPLIB, checked 27 Nov 2026). Open instances, measured against the best upper bound: {", ".join(OPEN)}.', '',
         '| Method | ' + ' | '.join(g for g, _, _ in GROUPS) + ' | All |', '|---' * (len(GROUPS) + 2) + '|']
csv = ['method,group,mean_gap,n']
for label, src, key in METHODS:
    row = []
    for g, lo, hi in GROUPS + [('All', 1, 40)]:
        names = [f'ta{i:02d}' for i in range(lo, hi + 1)]; v = [x for _, _, x in vals(src, key, names)]
        row.append(f'{S.mean(v):.1f} (n={len(v)})' if v else 'n/a')
        if v: csv.append(f'{label},{g},{S.mean(v):.2f},{len(v)}')
    lines.append(f'| {label} | ' + ' | '.join(row) + ' |')
row = []
for g, lo, hi in GROUPS + [('All', 1, 40)]:
    names = [f'ta{i:02d}' for i in range(lo, hi + 1) if f'ta{i:02d}' in cp]
    v = [gap(cp[n]['makespan'], BKS[n]) for n in names]
    row.append(f'{S.mean(v):.1f} (n={len(v)})' if v else 'n/a')
    if v: csv.append(f'CP-SAT,{g},{S.mean(v):.2f},{len(v)}')
lines.append('| CP-SAT (5 min) | ' + ' | '.join(row) + ' |')
for lab, key in [('CP-SAT (1 s, like PPO greedy)', 't1'), ('CP-SAT (same time as PPO sampling)', 'tppo')]:
    row = []
    for g, lo, hi in GROUPS + [('All', 1, 40)]:
        names = [f'ta{i:02d}' for i in range(lo, hi + 1) if f'ta{i:02d}' in cm and cm[f'ta{i:02d}'][key]['makespan']]
        v = [gap(cm[n][key]['makespan'], BKS[n]) for n in names]
        row.append(f'{S.mean(v):.1f} (n={len(v)})' if v else 'n/a')
        if v: csv.append(f'{lab},{g},{S.mean(v):.2f},{len(v)}')
    lines.append(f'| {lab} | ' + ' | '.join(row) + ' |')
large = [('PPO greedy, Max-Plus', mp, 'ppo_greedy'), ('PPO sampling (100), Max-Plus', mp, 'ppo_sample_best'),
         ('Randomised FIFO (100)', mp, 'randomised_fifo_best'), ('Random in mask (100)', mp, 'random_in_mask_best'),
         ('FIFO', mp, 'FIFO'), ('MWKR', mp, 'MWKR')]
if any(f'ta{i}' in mp[0] for i in range(41, 81)):
    lines += ['', '## Largest instances ta41-ta80 (policy trained on 15x15 only, budget 100 schedules)', '',
              '| Method | ' + ' | '.join(g for g, _, _ in LARGE) + ' |', '|---' * (len(LARGE) + 1) + '|']
    for label, src, key in large:
        row = []
        for g, lo, hi in LARGE:
            names = [f'ta{i:02d}' for i in range(lo, hi + 1)]; v = [x for _, _, x in vals(src, key, names)]
            row.append(f'{S.mean(v):.1f} (n={len(v)})' if v else 'n/a')
            if v: csv.append(f'{label} [large],{g},{S.mean(v):.2f},{len(v)}')
        lines.append(f'| {label} | ' + ' | '.join(row) + ' |')
    names = [f'ta{i:02d}' for i in range(41, 81)]
    for lab, a, b in [('PPO sampling vs randomised FIFO (100 each)', 'ppo_sample_best', 'randomised_fifo_best'),
                      ('PPO greedy vs single FIFO', 'ppo_greedy', 'FIFO')]:
        x, y = paired(mp, a, mp, b, names)
        if x:
            w, l, p = sign_test(x, y); lines.append(f'\n{lab}: {w} wins, {l} losses, p = {p:.2g}')
all40 = [f'ta{i:02d}' for i in range(1, 41)]  # main comparisons on ta01-ta40
lines += ['', '## Paired comparisons over all instance-seed pairs (exact two-sided sign test)', '',
          '| Comparison | Wins | Losses | p-value |', '|---|---|---|---|']
for lab, a, b in [('PPO sampling (MP) vs randomised FIFO, same budget', (mp, 'ppo_sample_best'), (mp, 'randomised_fifo_best')),
                  ('PPO sampling (MP) vs randomised FIFO, same time', (mp, 'ppo_sample_best'), (eq, 'randomised_fifo_equal_time')),
                  ('PPO greedy (MP) vs single FIFO', (mp, 'ppo_greedy'), (mp, 'FIFO')),
                  ('PPO greedy: Max-Plus vs structural mask', (mp, 'ppo_greedy'), (st, 'ppo_greedy')),
                  ('PPO sampling: Max-Plus vs structural mask', (mp, 'ppo_sample_best'), (st, 'ppo_sample_best'))]:
    x, y = paired(a[0], a[1], b[0], b[1], all40)
    if x:
        w, l, p = sign_test(x, y); lines.append(f'| {lab} | {w} | {l} | {p:.2g} |')
if cp:
    t = [cp[n]['time'] for n in cp]; opt = sum(cp[n]['status'] == 'OPTIMAL' for n in cp)
    lines += ['', f'CP-SAT: {len(cp)} instances, {opt} proven optimal, mean time {S.mean(t):.0f} s.']
if mp[0]:
    tt = [mp[s][n]['ppo_sample_time'] for s in seeds for n in mp[s] if n <= 'ta40']; tg = [mp[s][n]['ppo_greedy_time'] for s in seeds for n in mp[s] if n <= 'ta40']
    lines.append(f'PPO on ta01-ta40: greedy {S.mean(tg):.2f} s per instance, sampling (1,000) {S.mean(tt):.0f} s per instance.')
if xf:
    ce = sum(v['cf_exact'] for v in xf.values()); ct = sum(v['cf_total'] for v in xf.values())
    se = sum(v['slack_exact'] for v in xf.values()); stt = sum(v['slack_total'] for v in xf.values())
    ms = S.mean(v['ms_per_decision'] for v in xf.values())
    nt = sum(v['near_ties'] for v in xf.values()); mc = sum(v['multi_choice'] for v in xf.values())
    lt = sum(v['later_start_choices'] for v in xf.values()); dd = sum(v['decisions'] for v in xf.values())
    lines += ['', '## Explanations (greedy PPO, Max-Plus mask, seed 0)', '',
              f'* Decision counterfactuals exact and minimal: {ce}/{ct}',
              f'* Schedule slack exact: {se}/{stt}',
              f'* Mean explanation time: {ms:.1f} ms per decision ({len(xf)} instances)',
              f'* Decisions with near-tied policy probabilities (top two within 0.1): {nt}/{mc} multi-choice decisions',
              f'* Decisions choosing a later-starting job than another admissible one: {lt}/{dd}']

# ---- seed-level spread: mean gap per seed, then mean +- sd over the 3 seeds -------------
def per_seed(src, key, names):
    out = []
    for s in seeds:
        v = [gap(src[s][n][key], BKS[n]) for n in names if n in src[s] and key in src[s][n]]
        if v: out.append(S.mean(v))
    return out
lines += ['', '## Mean gap per seed, then mean +- standard deviation over seeds (ta01-ta40)', '',
          '| Method | ' + ' | '.join(g for g, _, _ in GROUPS) + ' | All |', '|---' * (len(GROUPS) + 2) + '|']
for label, src, key in METHODS[:4] + METHODS[5:6]:
    row = []
    for g, lo, hi in GROUPS + [('All', 1, 40)]:
        v = per_seed(src, key, [f'ta{i:02d}' for i in range(lo, hi + 1)])
        row.append(f'{S.mean(v):.1f} +- {S.stdev(v):.1f}' if len(v) > 1 else 'n/a')
    lines.append(f'| {label} | ' + ' | '.join(row) + ' |')
if any(f'ta{i}' in mp[0] for i in range(41, 81)):
    lines += ['', '## Largest instances: mean +- sd over seeds', '', '| Method | ' + ' | '.join(g for g, _, _ in LARGE) + ' |', '|---' * (len(LARGE) + 1) + '|']
    for label, src, key in large[:3]:
        row = []
        for g, lo, hi in LARGE:
            v = per_seed(src, key, [f'ta{i:02d}' for i in range(lo, hi + 1)])
            row.append(f'{S.mean(v):.1f} +- {S.stdev(v):.1f}' if len(v) > 1 else 'n/a')
        lines.append(f'| {label} | ' + ' | '.join(row) + ' |')

# ---- per-instance table (makespans; PPO columns = mean over seeds) ----------------------
pi = ['instance,size,bks,lb,ppo_greedy_mp,ppo_sample_mp,ppo_greedy_struct,ppo_sample_struct,rand_fifo_budget,rand_fifo_time,'
      'random_in_mask,fifo,mwkr,cpsat_5min,cpsat_5min_status,cpsat_1s,cpsat_matched']
def m(src, n, key):
    v = [src[s][n][key] for s in seeds if n in src[s] and key in src[s][n] and src[s][n][key] is not None]
    return f'{S.mean(v):.1f}' if v else ''
for g, lo, hi in GROUPS + LARGE:
    for i in range(lo, hi + 1):
        n = f'ta{i:02d}'
        pi.append(','.join([n, g, str(BKS[n]), str(LB[n]), m(mp, n, 'ppo_greedy'), m(mp, n, 'ppo_sample_best'),
                            m(st, n, 'ppo_greedy'), m(st, n, 'ppo_sample_best'), m(mp, n, 'randomised_fifo_best'),
                            m(eq, n, 'randomised_fifo_equal_time'), m(mp, n, 'random_in_mask_best'), m(mp, n, 'FIFO'),
                            m(mp, n, 'MWKR'), str(cp.get(n, {}).get('makespan', '')), str(cp.get(n, {}).get('status', '')),
                            str((cm.get(n, {}).get('t1') or {}).get('makespan', '')),
                            str((cm.get(n, {}).get('tppo') or {}).get('makespan', ''))]))
open(os.path.join(R, 'full_per_instance.csv'), 'w').write('\n'.join(pi) + '\n')

open(os.path.join(R, 'full_summary.md'), 'w').write('\n'.join(lines) + '\n')
open(os.path.join(R, 'full_results.csv'), 'w').write('\n'.join(csv) + '\n')
print('\n'.join(lines))
