"""Equal-time control: randomised FIFO gets the same wall-clock time as PPO
sampling (1,000 schedules) on each instance. Resumable.
Usage: python equal_time.py --seed 0"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mpql import JSSP, load_instance
from extensions import biased_random
from ppo_pilot import save_json
p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, default=0); a = p.parse_args()
R = os.path.join(HERE, 'results'); ev = json.load(open(os.path.join(R, f'eval_seed{a.seed}.json')))
out_f = os.path.join(R, f'equal_time_seed{a.seed}.json')
out = json.load(open(out_f)) if os.path.exists(out_f) else {}
for name in sorted(ev):
    if name in out: continue
    r = ev[name]; ins = load_instance(os.path.join(HERE, 'instances', f'{name}.txt'))
    budget = int(r['budget'] * r['ppo_sample_time'] / max(r['randomised_fifo_time'], 1e-6))
    t = time.time(); best = biased_random(JSSP(*ins), budget, a.seed)['best']
    out[name] = dict(budget=budget, randomised_fifo_equal_time=best, time=time.time() - t)
    save_json(out, out_f)
    print(name, out[name], flush=True)
print('done ->', out_f)
