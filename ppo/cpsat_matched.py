"""CP-SAT with the same time as PPO: 1 s (like PPO greedy) and, per instance,
the time PPO sampling took (seed 0). ta01-ta40. Resumable.
Needs: pip install ortools.  Usage: python cpsat_matched.py"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mpql import load_instance
from ortools.sat.python import cp_model
from ppo_pilot import save_json
R = os.path.join(HERE, 'results'); ev = json.load(open(os.path.join(R, 'eval_seed0.json')))
out_f = os.path.join(R, 'cpsat_matched.json'); out = json.load(open(out_f)) if os.path.exists(out_f) else {}

def solve(name, limit):
    n, m, mu, P = load_instance(os.path.join(HERE, 'instances', f'{name}.txt'))
    md = cp_model.CpModel(); H = sum(map(sum, P)); ends = []; per_m = [[] for _ in range(m)]
    for j in range(n):
        prev = None
        for k in range(m):
            s = md.NewIntVar(0, H, ''); e = md.NewIntVar(0, H, '')
            per_m[mu[j][k]].append(md.NewIntervalVar(s, P[j][k], e, ''))
            if prev is not None: md.Add(s >= prev)
            prev = e
        ends.append(prev)
    for ivs in per_m: md.AddNoOverlap(ivs)
    mk = md.NewIntVar(0, H, ''); md.AddMaxEquality(mk, ends); md.Minimize(mk)
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = limit
    sol.parameters.num_workers = os.cpu_count() or 4
    st = sol.Solve(md)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return dict(makespan=int(sol.ObjectiveValue()) if ok else None, status=sol.StatusName(st), limit=limit)

for name in sorted(k for k in ev if k <= 'ta40'):
    if name in out: continue
    r = {'t1': solve(name, 1.0), 'tppo': solve(name, round(ev[name]['ppo_sample_time'], 1))}
    out[name] = r; save_json(out, out_f); print(name, r, flush=True)
print('done ->', out_f)
