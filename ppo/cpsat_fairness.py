"""Fairness checks for the CP-SAT comparison. Resumable.

Part A  ta01-ta40, CP-SAT on ONE CPU core, time limit = 1 s and = PPO sampling time (seed 0).
        -> results/cpsat_1core.json
Part B  ta41-ta80, CP-SAT with the time PPO used on each instance (seed 0):
        PPO greedy time and PPO sampling (100 schedules) time, all cores and one core.
        -> results/cpsat_large_matched.json

Needs: pip install ortools.  Usage:  python cpsat_fairness.py [--part A|B|AB]
Time on a laptop: Part A about 1 h, Part B about 2 h.
"""
import argparse, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mpql import load_instance
from ortools.sat.python import cp_model

R = os.path.join(HERE, 'results')
ALL = os.cpu_count() or 4


def save_json(obj, path):
    """atomic write, so an interrupted run never leaves a broken file"""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.tmp')
    with os.fdopen(fd, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def solve(name, limit, workers):
    n, m, mu, P = load_instance(os.path.join(HERE, 'instances', f'{name}.txt'))
    md = cp_model.CpModel(); H = sum(map(sum, P)); ends = []; per_m = [[] for _ in range(m)]
    for j in range(n):
        prev = None
        for k in range(m):
            s = md.NewIntVar(0, H, ''); e = md.NewIntVar(0, H, '')
            per_m[mu[j][k]].append(md.NewIntervalVar(s, P[j][k], e, ''))
            if prev is not None:
                md.Add(s >= prev)
            prev = e
        ends.append(prev)
    for ivs in per_m:
        md.AddNoOverlap(ivs)
    mk = md.NewIntVar(0, H, ''); md.AddMaxEquality(mk, ends); md.Minimize(mk)
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = float(limit)
    sol.parameters.num_workers = workers
    st = sol.Solve(md)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return dict(makespan=int(sol.ObjectiveValue()) if ok else None, status=sol.StatusName(st),
                limit=float(limit), workers=workers, wall=sol.WallTime())


def run(names, jobs, out_f):
    """jobs: list of (key, limit_function(name), workers)"""
    out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    for name in names:
        r = out.get(name, {})
        for key, lim, w in jobs:
            if key in r:
                continue
            r[key] = solve(name, max(0.1, round(lim(name), 1)), w)
            out[name] = r; save_json(out, out_f)
            print(name, key, r[key], flush=True)
    print('done ->', out_f)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--part', default='AB'); a = p.parse_args()
    ev = json.load(open(os.path.join(R, 'eval_seed0.json')))
    if 'A' in a.part.upper():
        names = sorted(k for k in ev if k <= 'ta40')
        run(names, [('t1_1core', lambda n: 1.0, 1),
                    ('tppo_1core', lambda n: ev[n]['ppo_sample_time'], 1)],
            os.path.join(R, 'cpsat_1core.json'))
    if 'B' in a.part.upper():
        names = sorted(k for k in ev if 'ta41' <= k <= 'ta80')
        run(names, [('tgreedy_all', lambda n: ev[n]['ppo_greedy_time'], ALL),
                    ('tppo_all', lambda n: ev[n]['ppo_sample_time'], ALL),
                    ('tgreedy_1core', lambda n: ev[n]['ppo_greedy_time'], 1),
                    ('tppo_1core', lambda n: ev[n]['ppo_sample_time'], 1)],
            os.path.join(R, 'cpsat_large_matched.json'))
