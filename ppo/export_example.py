"""Export the worked example for the paper: greedy PPO schedule on one instance with
decision explanations (L1 counterfactuals + L2 policy probabilities) and the
schedule-level residuation. Needs torch. Runs in a few seconds.
Usage: python export_example.py --instance ta01 --policy results/policy_seed0.pt
Writes results/example_<instance>.json and results/example_<instance>.txt,
then run make_figures.py for the Gantt figure."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ppo_pilot as pp
from mpql import JSSP, load_instance
import explain_maxplus as ex

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results')
a = argparse.ArgumentParser(); a.add_argument('--policy', default=os.path.join(R, 'policy_seed0.pt'))
a.add_argument('--instance', default='ta01'); a.add_argument('--target_cut', type=int, default=50)
args = a.parse_args()
ins = load_instance(os.path.join(HERE, 'instances', f'{args.instance}.txt')); n, m, mu, P = ins
pol = pp.Policy(); pol.load_state_dict(torch.load(args.policy, weights_only=True)['policy']); pol.eval()
env = JSSP(*ins); fz = pp.Featurizer(env); env.reset()
seq, steps = [], []
while env.done_ops < n * m:
    mask, tm = pp.candidate_timing(env); f, g = fz(mask, tm)
    mk = np.zeros(n, dtype=bool); mk[mask] = True
    with torch.no_grad():
        logits, _ = pol(torch.from_numpy(f)[None], torch.from_numpy(g)[None], torch.from_numpy(mk)[None])
    probs = torch.softmax(logits[0], -1).numpy(); act = int(logits.argmax(-1))
    if len(mask) > 1:
        dc = ex.decision_counterfactuals(env, act); ok, tot = ex.check_decision_exact(env, dc)
        top = sorted(((float(probs[j]), int(j)) for j in mask), reverse=True)
        steps.append(dict(step=env.done_ops + 1, chosen=act, op=env.ptr[act], mask=[int(j) for j in mask],
                          probs={str(j): round(float(probs[j]), 3) for j in mask},
                          margin=round(top[0][0] - top[1][0], 3), fidelity=[ok, tot], text=ex.text(dc, P),
                          alternatives=[{k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in e.items()}
                                        for e in dc['alternatives']]))
    seq.append(act); env.step(act)
res = ex.residuation(n, m, mu, P, seq); T = res['cmax'] - args.target_cut
resT = ex.residuation(n, m, mu, P, seq, T=T)
must = {f'{j},{k}': resT['x'][(j, k)] - resT['L'][(j, k)] for (j, k) in resT['order'] if resT['x'][(j, k)] > resT['L'][(j, k)]}
# the example decision shown in the paper: the first multi-choice step with a clear margin and an excluded job
pick = next((s for s in steps if s['margin'] > 0.3 and any(not e['in_mask'] for e in s['alternatives'])), steps[0])
out = dict(instance=args.instance, policy=os.path.basename(args.policy), seq=[int(j) for j in seq], cmax=res['cmax'],
           critical=[list(op) for op in res['critical']], target=T, must_advance=must, steps=steps,
           example_step=pick['step'],
           highlight=dict(op=[pick['chosen'], pick['op']], label=f"step {pick['step']}: Job {pick['chosen']} chosen"))
json.dump(out, open(os.path.join(R, f'example_{args.instance}.json'), 'w'), indent=1)
txt = [f"Instance {args.instance}, greedy PPO ({os.path.basename(args.policy)}), makespan {res['cmax']}, "
       f"{len(res['critical'])} critical operations.", '', f"Example decision (step {pick['step']}):", pick['text'],
       '  L2 (policy probabilities): ' + ', '.join(f'Job {j}: {p}' for j, p in pick['probs'].items()),
       f"  Fidelity of this explanation: {pick['fidelity'][0]}/{pick['fidelity'][1]} exact and minimal.", '',
       f"To reach makespan {T} ({args.target_cut} less), {len(must)} operations must finish earlier; "
       f"largest required advance {max(must.values()) if must else 0} time units."]
open(os.path.join(R, f'example_{args.instance}.txt'), 'w').write('\n'.join(txt) + '\n')
print('\n'.join(txt))
