"""Demo: explain the greedy PPO schedule on a Taillard instance.
Usage: python demo_explain.py --policy results/policy_seed0.pt --instance ta01"""
import argparse, json, os, sys, time, copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ppo_pilot as pp
from mpql import JSSP, load_instance
import explain_maxplus as ex

a = argparse.ArgumentParser(); a.add_argument('--policy', default='results/policy_seed0.pt')
a.add_argument('--instance', default='ta01'); a.add_argument('--show', type=int, default=3)
args = a.parse_args()
ins = load_instance(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instances', f'{args.instance}.txt'))
n, m, mu, P = ins
pol = pp.Policy(); pol.load_state_dict(torch.load(args.policy, weights_only=True)['policy']); pol.eval()
env = JSSP(*ins); fz = pp.Featurizer(env); env.reset()
seq, decisions, fid_ok, fid_tot, t_expl = [], [], 0, 0, 0.0
shown = 0; report = []
while env.done_ops < n * m:
    mask, tm = pp.candidate_timing(env)
    f, g = fz(mask, tm)
    mk = np.zeros(n, dtype=bool); mk[mask] = True
    with torch.no_grad():
        logits, _ = pol(torch.from_numpy(f)[None], torch.from_numpy(g)[None], torch.from_numpy(mk)[None])
    probs = torch.softmax(logits[0], -1).numpy()
    a_ = int(logits.argmax(-1))
    t0 = time.time(); dc = ex.decision_counterfactuals(env, a_); t_expl += time.time() - t0
    ok, tot = ex.check_decision_exact(env, dc); fid_ok += ok; fid_tot += tot
    if len(mask) > 1 and shown < args.show:
        shown += 1
        report.append(f"--- Step {env.done_ops + 1} ---")
        report.append(ex.text(dc, P))
        report.append('  L2 (policy probabilities): ' + ', '.join(f'Job {j}: {probs[j]:.2f}' for j in mask))
    seq.append(a_); env.step(a_)
res = ex.residuation(n, m, mu, P, seq)
ok2, tot2 = ex.check_slack_exact(n, m, mu, P, seq, res)
target = res['cmax'] - 50
resT = ex.residuation(n, m, mu, P, seq, T=target)
must = {op: resT['x'][op] - resT['L'][op] for op in resT['order'] if resT['x'][op] > resT['L'][op]}
report += ['', f"Schedule makespan {res['cmax']}; critical path has {len(res['critical'])} operations.",
           f"To reach makespan {target}, {len(must)} operations must finish earlier; the largest required "
           f"advance is {max(must.values())} units (Job {max(must, key=must.get)[0]}, Op {max(must, key=must.get)[1]}).",
           '', f"Fidelity, decision counterfactuals: {fid_ok}/{fid_tot} exact and minimal.",
           f"Fidelity, schedule slack (delay by slack keeps Cmax, slack+1 adds 1): {ok2}/{tot2}.",
           f"Time for all decision explanations: {1000*t_expl:.1f} ms for {n*m} decisions."]
print('\n'.join(report))
