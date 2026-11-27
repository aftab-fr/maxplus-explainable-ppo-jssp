"""Explanation fidelity and timing on ta01-ta40 for the greedy PPO schedule
(Max-Plus mask, seed 0). Resumable. Usage: python explain_all.py"""
import json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import ppo_pilot as pp, explain_maxplus as ex
from mpql import JSSP, load_instance
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--instances', default='ta01-ta40'); A = ap.parse_args()
LO, HI = A.instances.split('-')
R = os.path.join(HERE, 'results'); out_f = os.path.join(R, 'explain_fidelity.json')
out = json.load(open(out_f)) if os.path.exists(out_f) else {}
pol = pp.Policy(); pol.load_state_dict(torch.load(os.path.join(R, 'policy_seed0.pt'), weights_only=True)['policy']); pol.eval()
for name in sorted(pp.BKS):
    if name in out or not (LO <= name <= HI): continue
    ins = load_instance(os.path.join(HERE, 'instances', f'{name}.txt')); n, m, mu, P = ins
    env = JSSP(*ins); fz = pp.Featurizer(env); env.reset()
    seq = []; ok = tot = 0; t_exp = 0.0; ties = multi = late = 0
    while env.done_ops < n * m:
        mask, tm = pp.candidate_timing(env); f, g = fz(mask, tm)
        mk = np.zeros(n, dtype=bool); mk[mask] = True
        with torch.no_grad():
            lg, _ = pol(torch.from_numpy(f)[None], torch.from_numpy(g)[None], torch.from_numpy(mk)[None])
        pr = torch.softmax(lg[0], -1).numpy(); a = int(lg.argmax(-1))
        if len(mask) > 1:
            multi += 1; top = sorted(pr[mask], reverse=True); ties += int((top[0] - top[1]) < 0.1)
        late += int(tm[a][0] > min(tm[j][0] for j in mask))
        t0 = time.time(); dc = ex.decision_counterfactuals(env, a); t_exp += time.time() - t0
        o, tt = ex.check_decision_exact(env, dc); ok += o; tot += tt
        seq.append(a); env.step(a)
    res = ex.residuation(n, m, mu, P, seq); o2, t2 = ex.check_slack_exact(n, m, mu, P, seq, res)
    out[name] = dict(makespan=res['cmax'], decisions=n * m, cf_exact=ok, cf_total=tot, slack_exact=o2,
                     slack_total=t2, critical_ops=len(res['critical']), ms_per_decision=1000 * t_exp / (n * m),
                     near_ties=ties, multi_choice=multi, later_start_choices=late)
    pp.save_json(out, out_f); print(name, out[name], flush=True)
print('done ->', out_f)
