"""Reference implementation for the ICAART 2027 paper.

Tabular Q-Learning for the JSSP with three action-set modes:
  baseline   : all n jobs selectable, invalid choice -> penalty, state unchanged
  structural : mask out completed jobs (Definition 1)
  maxplus    : Max-Plus temporal mask (Giffler-Thompson conflict set built
               from the (max,+) recurrence of every candidate)

State = tuple of per-job operation pointers (as in the paper).
"""
import random, time


def load_instance(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]
    n, m = map(int, rows[0])
    mu, P = [], []
    for r in rows[1:1 + n]:
        v = list(map(int, r))
        mu.append(v[0::2]); P.append(v[1::2])
    return n, m, mu, P


class JSSP:
    def __init__(self, n, m, mu, P):
        self.n, self.m, self.mu, self.P = n, m, mu, P
        self.base = m + 1

    def reset(self):
        self.ptr = [0] * self.n
        self.jc = [0] * self.n          # job completion x_{j,k-1}
        self.mf = [0] * self.m          # machine free time tau
        self.key = 0
        self.done_ops = 0
        self.log = []
        return self.key

    def timing(self, j):
        """Evaluate recurrence (1) for the next operation of job j."""
        k = self.ptr[j]
        mach = self.mu[j][k]
        a, b = self.jc[j], self.mf[mach]
        s = a if a >= b else b
        return s, s + self.P[j][k], mach, ('job' if a >= b else 'machine')

    def structural(self):
        return [j for j in range(self.n) if self.ptr[j] < self.m]

    def maxplus_mask(self):
        cand = self.structural()
        t = {j: self.timing(j) for j in cand}
        jstar = min(cand, key=lambda j: (t[j][1], j))
        cstar, mstar = t[jstar][1], t[jstar][2]
        return [j for j in cand if t[j][2] == mstar and t[j][0] < cstar], t

    def step(self, j, record=False):
        k = self.ptr[j]
        s, f, mach, bind = self.timing(j)
        if record:
            self.log.append((j, k, mach, s, f, bind, self.jc[j], self.mf[mach]))
        self.jc[j] = f; self.mf[mach] = f
        self.ptr[j] += 1
        self.key += self.base ** j
        self.done_ops += 1
        return self.key, self.done_ops == self.n * self.m

    def makespan(self):
        return max(self.jc)


def run_q(env, mode, episodes, seed, alpha=0.1, gamma=1.0, eps0=1.0, eps1=0.01,
          decay_frac=0.9, penalty=-10000.0, track=True):
    rng = random.Random(seed)
    n = env.n
    Q = {}
    tried = set()
    best, best_ep = float('inf'), None
    hist_best, hist_inv, hist_ms = [], [], []
    visited = set()
    decay_eps = max(1, int(decay_frac * episodes))
    excluded = considered = 0
    t0 = time.time()
    for e in range(episodes):
        eps = eps0 - (eps0 - eps1) * min(1.0, e / decay_eps)
        s = env.reset(); visited.add(s)
        inv = 0
        seq = []
        while True:
            if mode == 'baseline':
                acts = range(n)
            elif mode == 'structural':
                acts = env.structural()
                for j in acts: env.timing(j)        # same per-step evaluation as the paper
            else:
                acts, _ = env.maxplus_mask()
            considered += n; excluded += n - len(acts)
            q = Q.get(s)
            if q is None:
                q = [0.0] * n; Q[s] = q
            if rng.random() < eps:
                a = rng.choice(list(acts))
            else:
                bv = max(q[j] for j in acts)
                a = rng.choice([j for j in acts if q[j] == bv])
            if mode == 'baseline' and env.ptr[a] >= env.m:
                inv += 1
                target = penalty + gamma * max(q)
                q[a] += alpha * (target - q[a])
                continue
            tried.add((s, a))
            s2, done = env.step(a)
            seq.append(a)
            visited.add(s2)
            if done:
                target = -env.makespan()
            else:
                if mode == 'baseline':
                    nxt = range(n)
                elif mode == 'structural':
                    nxt = env.structural()
                else:
                    nxt, _ = env.maxplus_mask()
                q2 = Q.get(s2)
                target = gamma * (max(q2[j] for j in nxt) if q2 else 0.0)
            q[a] += alpha * (target - q[a])
            s = s2
            if done:
                break
        ms = env.makespan()
        if ms < best:
            best, best_ep, best_seq = ms, e + 1, seq
        if track:
            hist_best.append(best); hist_inv.append(inv); hist_ms.append(ms)
    return dict(Q=Q, tried=tried, best=best, best_ep=best_ep, best_seq=best_seq, visited=len(visited),
                time=time.time() - t0, hist_best=hist_best, hist_inv=hist_inv,
                hist_ms=hist_ms, excluded_frac=excluded / max(1, considered))


def greedy(env, Q, mode, record=False, stats=None, tried=None):
    """Deterministic greedy rollout: argmax Q over the mask, ties -> lowest index."""
    n = env.n
    s = env.reset(); steps = 0
    while True:
        if mode == 'maxplus':
            acts, _ = env.maxplus_mask()
        else:
            acts = env.structural()   # completed jobs are never executable
        q = Q.get(s, [0.0] * n)
        pool = acts
        if tried is not None:
            t = [j for j in acts if (s, j) in tried]
            if t: pool = t          # untried actions keep the optimistic default 0
        a = max(pool, key=lambda j: (q[j], -j))
        # L2 statistic: did the agent pick a job that starts later than another option?
        starts = {j: env.timing(j)[0] for j in acts}
        if stats is not None:
            stats.append((starts[a] > min(starts.values()), len(acts)))
        s, done = env.step(a, record=record)
        steps += 1
        if done:
            return env.makespan()


def dispatch(env, rule, seed=0):
    rng = random.Random(seed)
    env.reset()
    rem = [sum(env.P[j]) for j in range(env.n)]
    arrival = [0] * env.n
    while True:
        if not env.structural():
            return env.makespan()
        c, _ = env.maxplus_mask()   # rules choose inside the Giffler-Thompson conflict set
        if rule == 'SPT':   j = min(c, key=lambda j: (env.P[j][env.ptr[j]], j))
        elif rule == 'LPT': j = max(c, key=lambda j: (env.P[j][env.ptr[j]], -j))
        elif rule == 'MWKR': j = max(c, key=lambda j: (rem[j], -j))
        elif rule == 'LWKR': j = min(c, key=lambda j: (rem[j], j))
        elif rule == 'FIFO': j = min(c, key=lambda j: (env.jc[j], j))
        else: j = rng.choice(c)
        rem[j] -= env.P[j][env.ptr[j]]
        env.step(j)


def cpsat_opt(n, m, mu, P, limit=60):
    from ortools.sat.python import cp_model
    md = cp_model.CpModel()
    H = sum(map(sum, P))
    ends, per_m = [], [[] for _ in range(m)]
    for j in range(n):
        prev = None
        for k in range(m):
            s = md.NewIntVar(0, H, ''); e = md.NewIntVar(0, H, '')
            iv = md.NewIntervalVar(s, P[j][k], e, '')
            per_m[mu[j][k]].append(iv)
            if prev is not None: md.Add(s >= prev)
            prev = e
        ends.append(prev)
    for ivs in per_m: md.AddNoOverlap(ivs)
    mk = md.NewIntVar(0, H, ''); md.AddMaxEquality(mk, ends); md.Minimize(mk)
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = limit
    sol.parameters.num_workers = 4
    st = sol.Solve(md)
    return int(sol.ObjectiveValue()), sol.StatusName(st)


def random_instance(n, m, seed):
    rng = random.Random(seed)
    P = [[rng.randint(1, 99) for _ in range(m)] for _ in range(n)]
    mu = []
    for _ in range(n):
        p = list(range(m)); rng.shuffle(p); mu.append(p)
    return n, m, mu, P


def replay(env, seq):
    env.reset()
    for a in seq: env.step(a, record=True)
    return env.makespan(), env.log
