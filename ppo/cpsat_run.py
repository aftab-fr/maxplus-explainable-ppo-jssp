"""CP-SAT reference on ta01-ta40 (time limit per instance, all CPU cores).
Needs: pip install ortools.  Usage: python cpsat_run.py --limit 300   (resumable)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mpql import load_instance
from ortools.sat.python import cp_model
from ppo_pilot import BKS, save_json
p = argparse.ArgumentParser(); p.add_argument('--limit', type=float, default=300); a = p.parse_args()
R = os.path.join(HERE, 'results'); os.makedirs(R, exist_ok=True)
out_f = os.path.join(R, 'cpsat.json'); out = json.load(open(out_f)) if os.path.exists(out_f) else {}
for name in sorted(BKS):
    if name in out: continue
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
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = a.limit
    sol.parameters.num_workers = os.cpu_count() or 4
    t = time.time(); st = sol.Solve(md)
    out[name] = dict(makespan=int(sol.ObjectiveValue()), bound=int(sol.BestObjectiveBound()),
                     status=sol.StatusName(st), time=time.time() - t, limit=a.limit)
    save_json(out, out_f); print(name, out[name], flush=True)
print('done ->', out_f)
