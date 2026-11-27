"""Masked PPO for the job shop: training and evaluation.

Design ("train once, test on unseen instances", as in L2D):
  * one PPO policy is trained on random 15x15 instances (Taillard-style),
  * it is then tested on the Taillard instances (ta01-ta80), which it never saw during training,
  * every method gets the same number of schedules per test instance (BUDGET).

Uses the original mpql.py (JSSP, maxplus_mask, dispatch, random_instance,
load_instance) and extensions.py (random_in_mask, biased_random) unchanged.

Commands (see README.md):
  python ppo_pilot.py train --seed 0
  python ppo_pilot.py eval  --seed 0
"""
import argparse, json, os, sys, time, random
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # parent folder holds mpql.py
from mpql import JSSP, load_instance, random_instance, dispatch   # noqa: E402
from extensions import random_in_mask, biased_random              # noqa: E402

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

# Best known values (optimum, or best upper bound in JSPLIB where the optimum is not proven).
from bks import BKS  # reference values in bks.py (updated 27 Nov 2026, see sources there)

N_FEAT = 10


def save_json(obj, path):
    """Write atomically, so an interrupted run never leaves a broken file."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# Features: one vector per job, built from the Max-Plus evaluation (sigma, phi)
# ----------------------------------------------------------------------------
class Featurizer:
    def __init__(self, env):
        self.env = env
        n, m, P = env.n, env.m, env.P
        load = [0] * m
        for j in range(n):
            for k in range(m):
                load[env.mu[j][k]] += P[j][k]
        self.scale = float(max(load))                    # largest machine load
        self.rem0 = [sum(P[j]) for j in range(n)]

    def __call__(self, mask, timing):
        env, sc = self.env, self.scale
        n, m = env.n, env.m
        now = min(t[0] for t in timing.values())          # earliest possible start
        cmax = max(env.jc)
        f = np.zeros((n, N_FEAT), dtype=np.float32)
        mask_set = set(mask)
        for j in range(n):
            k = env.ptr[j]
            done = k >= m
            rem = sum(env.P[j][k:]) if not done else 0
            f[j, 0] = 1.0 if done else 0.0
            f[j, 1] = 1.0 if j in mask_set else 0.0
            f[j, 2] = rem / sc
            f[j, 3] = (m - k) / m
            f[j, 4] = (env.jc[j] - now) / sc
            if not done:
                s, fi, mach, bind = timing[j]
                f[j, 5] = env.P[j][k] / sc
                f[j, 6] = (s - now) / sc                    # sigma_j relative
                f[j, 7] = (fi - now) / sc                   # phi_j relative
                f[j, 8] = (env.mf[mach] - now) / sc         # machine release
                f[j, 9] = 1.0 if bind == 'machine' else 0.0
        g = np.array([env.done_ops / (n * m), (cmax - now) / sc], dtype=np.float32)
        return f, g


MASK_MODE = 'maxplus'          # 'maxplus' (Definition 2) or 'structural' (Definition 1)


def candidate_timing(env):
    """Admissible jobs and the (max,+) timing of every unfinished job."""
    mask, t = env.maxplus_mask()
    if MASK_MODE == 'structural':
        mask = env.structural()     # ablation: only completed jobs are removed
    return mask, t


def tag(seed):
    """File tag: the original pilot files (Max-Plus mask) keep their names."""
    return f'seed{seed}' if MASK_MODE == 'maxplus' else f'{MASK_MODE}_seed{seed}'


# ----------------------------------------------------------------------------
# Policy: shared job encoder (permutation-equivariant), masked logits, value head
# ----------------------------------------------------------------------------
class Policy(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(N_FEAT + 2, hid), nn.Tanh(),
                                 nn.Linear(hid, hid), nn.Tanh())
        self.ctx = nn.Sequential(nn.Linear(hid, hid), nn.Tanh())
        self.pi = nn.Sequential(nn.Linear(2 * hid, hid), nn.Tanh(), nn.Linear(hid, 1))
        self.v = nn.Sequential(nn.Linear(hid + 2, hid), nn.Tanh(), nn.Linear(hid, 1))

    def forward(self, f, g, mask):
        # f: [B,n,F]  g: [B,2]  mask: [B,n] bool
        B, n, _ = f.shape
        x = torch.cat([f, g.unsqueeze(1).expand(B, n, 2)], dim=-1)
        h = self.enc(x)
        c = self.ctx(h.mean(dim=1))
        logits = self.pi(torch.cat([h, c.unsqueeze(1).expand_as(h)], -1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)          # the Max-Plus mask
        value = self.v(torch.cat([c, g], -1)).squeeze(-1)
        return logits, value


# ----------------------------------------------------------------------------
# Rollouts on a batch of environments in lockstep (every episode has n*m steps)
# ----------------------------------------------------------------------------
def rollout(policy, instances, greedy=False, gen=None, collect=True):
    envs = [JSSP(*ins) for ins in instances]
    feats = [Featurizer(e) for e in envs]
    for e in envs: e.reset()
    n, m = envs[0].n, envs[0].m
    T = n * m
    buf = dict(f=[], g=[], mask=[], a=[], logp=[], v=[], r=[])
    prev = np.zeros(len(envs), dtype=np.float32)
    for t in range(T):
        F, G, M = [], [], []
        for e, fz in zip(envs, feats):
            mask, tm = candidate_timing(e)
            f, g = fz(mask, tm)
            mk = np.zeros(n, dtype=bool); mk[mask] = True
            F.append(f); G.append(g); M.append(mk)
        F = torch.from_numpy(np.stack(F)); G = torch.from_numpy(np.stack(G))
        M = torch.from_numpy(np.stack(M))
        with torch.no_grad():
            logits, v = policy(F, G, M)
            dist = torch.distributions.Categorical(logits=logits)
            a = logits.argmax(-1) if greedy else dist.sample()
            logp = dist.log_prob(a)
        r = np.zeros(len(envs), dtype=np.float32)
        for i, (e, fz) in enumerate(zip(envs, feats)):
            e.step(int(a[i]))
            cm = max(e.jc) / fz.scale
            r[i] = -(cm - prev[i])          # dense reward; sums to -Cmax/scale
            prev[i] = cm
        if collect:
            buf['f'].append(F); buf['g'].append(G); buf['mask'].append(M)
            buf['a'].append(a); buf['logp'].append(logp); buf['v'].append(v)
            buf['r'].append(torch.from_numpy(r))
    makespans = [max(e.jc) for e in envs]
    return makespans, buf


def ppo_update(policy, opt, buf, epochs=4, minibatch=1024, clip=0.2, vcoef=0.5,
               ecoef=0.01, gamma=1.0, lam=0.95):
    T = len(buf['r']); B = buf['r'][0].shape[0]
    r = torch.stack(buf['r']); v = torch.stack(buf['v'])
    adv = torch.zeros(T, B); last = torch.zeros(B)
    for t in reversed(range(T)):
        nv = v[t + 1] if t + 1 < T else torch.zeros(B)
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + v
    f = torch.cat(buf['f']); g = torch.cat(buf['g']); mask = torch.cat(buf['mask'])
    a = torch.cat(buf['a']); old = torch.cat(buf['logp'])
    adv = adv.reshape(-1); ret = ret.reshape(-1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    N = f.shape[0]
    for _ in range(epochs):
        idx = torch.randperm(N)
        for s in range(0, N, minibatch):
            b = idx[s:s + minibatch]
            logits, val = policy(f[b], g[b], mask[b])
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(a[b]); ratio = torch.exp(lp - old[b])
            l1 = ratio * adv[b]; l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv[b]
            loss = -torch.min(l1, l2).mean() + vcoef * ((val - ret[b]) ** 2).mean() \
                   - ecoef * dist.entropy().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5); opt.step()


# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = os.path.join(HERE, 'results'); os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, f'policy_{tag(args.seed)}.pt')
    log = os.path.join(out, f'train_log_{tag(args.seed)}.csv')
    policy = Policy(); opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    start = 0
    if os.path.exists(ckpt):                          # resume after interruption
        st = torch.load(ckpt, weights_only=True)
        policy.load_state_dict(st['policy']); opt.load_state_dict(st['opt'])
        start = st['update'] + 1
        print(f'resuming from update {start}')
    else:
        open(log, 'w').write('update,episodes,mean_makespan,mean_gap_to_lb,elapsed_s\n')
    rng = random.Random(10_000 * args.seed + start)
    t0 = time.time()
    for u in range(start, args.updates):
        inst = [random_instance(args.n, args.n, rng.randrange(10**9)) for _ in range(args.batch)]
        ms, buf = rollout(policy, inst)
        ppo_update(policy, opt, buf)
        lb = []
        for (n, m, mu, P) in inst:
            load = [0] * m
            for j in range(n):
                for k in range(m): load[mu[j][k]] += P[j][k]
            lb.append(max(max(load), max(sum(p) for p in P)))
        gap = float(np.mean([(a - b) / b for a, b in zip(ms, lb)]))
        el = time.time() - t0
        open(log, 'a').write(f'{u},{(u + 1) * args.batch},{np.mean(ms):.1f},{gap:.4f},{el:.0f}\n')
        if u % 10 == 0 or u == args.updates - 1:
            torch.save(dict(policy=policy.state_dict(), opt=opt.state_dict(), update=u), ckpt)
            print(f'update {u+1}/{args.updates}  mean makespan {np.mean(ms):.0f}  '
                  f'gap to lower bound {100*gap:.1f}%  elapsed {el/60:.1f} min', flush=True)
    print('training done ->', ckpt)


# ----------------------------------------------------------------------------
# Evaluate on Taillard instances with the same budget for every method
# ----------------------------------------------------------------------------
def evaluate(args):
    out = os.path.join(HERE, 'results')
    ckpt = os.path.join(out, f'policy_{tag(args.seed)}.pt')
    policy = Policy(); policy.load_state_dict(torch.load(ckpt, weights_only=True)['policy']); policy.eval()
    torch.manual_seed(1000 + args.seed)
    res_file = os.path.join(out, f'eval_{tag(args.seed)}.json')
    res = json.load(open(res_file)) if os.path.exists(res_file) else {}
    names = sorted(BKS)
    if args.instances:
        lo, hi = args.instances.split('-'); names = [x for x in names if lo <= x <= hi]
    if args.only: names = names[:args.only]
    for name in names:
        if name in res: continue
        ins = load_instance(os.path.join(HERE, 'instances', f'{name}.txt'))
        r = {'bks': BKS[name], 'budget': args.budget}
        t = time.time(); g, _ = rollout(policy, [ins], greedy=True, collect=False)
        r['ppo_greedy'] = g[0]; r['ppo_greedy_time'] = time.time() - t
        t = time.time(); best = 10**9; done = 0
        while done < args.budget:
            k = min(args.eval_batch, args.budget - done)
            ms, _ = rollout(policy, [ins] * k, collect=False)
            best = min(best, min(ms)); done += k
        r['ppo_sample_best'] = best; r['ppo_sample_time'] = time.time() - t
        t = time.time(); r['random_in_mask_best'] = random_in_mask(JSSP(*ins), args.budget, args.seed)['best']
        r['random_in_mask_time'] = time.time() - t
        t = time.time(); r['randomised_fifo_best'] = biased_random(JSSP(*ins), args.budget, args.seed)['best']
        r['randomised_fifo_time'] = time.time() - t
        for rule in ['FIFO', 'MWKR', 'SPT', 'LPT', 'LWKR']:
            r[rule] = dispatch(JSSP(*ins), rule)
        res[name] = r
        save_json(res, res_file)
        print(name, {k: v for k, v in r.items() if not k.endswith('time')}, flush=True)
    print('evaluation done ->', res_file)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'eval'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n', type=int, default=15, help='training instance size n x n')
    p.add_argument('--updates', type=int, default=2000, help='PPO updates (2000 x 16 = 32,000 training episodes)')
    p.add_argument('--batch', type=int, default=16, help='episodes per update')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--budget', type=int, default=1000, help='schedules per test instance')
    p.add_argument('--eval_batch', type=int, default=50)
    p.add_argument('--instances', default='', help='range, e.g. ta11-ta40 (default: all 40)')
    p.add_argument('--mask', choices=['maxplus', 'structural'], default='maxplus',
                   help='action mask: Max-Plus (default) or structural only (ablation)')
    p.add_argument('--only', type=int, default=0, help='evaluate only the first k instances (quick check)')
    a = p.parse_args()
    MASK_MODE = a.mask
    train(a) if a.mode == 'train' else evaluate(a)
