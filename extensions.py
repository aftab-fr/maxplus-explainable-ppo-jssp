"""Additions to mpql.py: augmented state, budget-matched controls and decision records.

Builds on the original mpql.py WITHOUT changing it:
  - JSSPAug         : state = (operation pointers, machine release times in buckets)
  - aug_width       : bucket width = largest machine load / 5
  - random_in_mask  : budget-matched control, uniform choice inside F_MP (no learning)
  - biased_random   : budget-matched randomised FIFO inside F_MP (p = 0.5)
  - greedy_l2       : greedy rollout that also returns the L2 record of every decision
"""
import random, time
from mpql import JSSP


class JSSPAug(JSSP):
    def __init__(self, n, m, mu, P, w):
        super().__init__(n, m, mu, P)
        self.w = w

    def _s(self):
        return (self.key, tuple(t // self.w for t in self.mf))

    def reset(self):
        super().reset()
        return self._s()

    def step(self, j, record=False):
        _, done = super().step(j, record)
        return self._s(), done


def aug_width(P, mu, m, buckets=5):
    load = [0] * m
    for j in range(len(P)):
        for k in range(m):
            load[mu[j][k]] += P[j][k]
    return max(1, round(max(load) / buckets))


def random_in_mask(env, episodes, seed):
    rng = random.Random(seed)
    best, best_ep = float('inf'), None
    t0 = time.time(); hist = []
    for e in range(episodes):
        env.reset()
        while env.done_ops < env.n * env.m:
            acts, _ = env.maxplus_mask()
            env.step(rng.choice(acts))
        ms = env.makespan()
        if ms < best: best, best_ep = ms, e + 1
        hist.append(best)
    return dict(best=best, best_ep=best_ep, time=time.time() - t0, hist_best=hist)


def biased_random(env, episodes, seed, p=0.5):
    rng = random.Random(seed)
    best, best_ep = float('inf'), None
    t0 = time.time()
    for e in range(episodes):
        env.reset()
        while env.done_ops < env.n * env.m:
            acts, _ = env.maxplus_mask()
            if rng.random() < p:
                j = min(acts, key=lambda j: (env.jc[j], j))
            else:
                j = rng.choice(acts)
            env.step(j)
        ms = env.makespan()
        if ms < best: best, best_ep = ms, e + 1
    return dict(best=best, best_ep=best_ep, time=time.time() - t0)


def greedy_l2(env, Q, tried):
    """Same rule as mpql.greedy (Max-Plus mask, tried actions first, ties ->
    lowest index), and records L2 for every decision."""
    n = env.n
    s = env.reset(); rec = []; late = 0
    while True:
        acts, _ = env.maxplus_mask()
        q = Q.get(s, [0.0] * n)
        t = [j for j in acts if (s, j) in tried]
        pool = t if t else acts
        a = max(pool, key=lambda j: (q[j], -j))
        tm = {j: env.timing(j) for j in acts}
        late += tm[a][0] > min(v[0] for v in tm.values())
        rec.append(dict(step=env.done_ops + 1, chosen=a,
                        alts=[(j, env.ptr[j], tm[j][2], tm[j][0], tm[j][1], tm[j][3], q[j], (s, j) in tried)
                              for j in acts]))
        s, done = env.step(a)
        if done:
            return env.makespan(), late, rec
