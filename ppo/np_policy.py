"""Run a trained PPO policy WITHOUT torch: reads the .pt checkpoint (zip + pickle)
and evaluates the network in numpy. Same features, mask and architecture as
ppo_pilot.py. Used to export the worked example on machines without torch.
Usage: python np_policy.py --instance ta01 --policy results/policy_seed0.pt"""
import argparse, json, os, pickle, sys, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from mpql import JSSP, load_instance
import explain_maxplus as ex

N_FEAT = 10


# ------------------------------------------------------------- checkpoint reader
def load_pt(path):
    z = zipfile.ZipFile(path); root = z.namelist()[0].split('/')[0]
    DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64, 'IntStorage': np.int32}

    class Storage:
        def __init__(self, dtype, key): self.a = np.frombuffer(z.read(f'{root}/data/{key}'), dtype=dtype)

    def rebuild(storage, offset, size, stride, *rest):
        if not size: return storage.a[offset].copy()
        itm = storage.a.itemsize
        return np.lib.stride_tricks.as_strided(storage.a[offset:], shape=size,
                                               strides=[s * itm for s in stride]).copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == '_rebuild_tensor_v2': return rebuild
            if name.endswith('Storage'): return name
            if mod == 'collections' and name == 'OrderedDict':
                import collections; return collections.OrderedDict
            if mod == 'torch' and name in ('device',): return lambda *a: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, stype, key, loc, numel = pid
            return Storage(DT[stype if isinstance(stype, str) else stype], key)
    return U(z.open(f'{root}/data.pkl')).load()


# ------------------------------------------------------------- features (as ppo_pilot.Featurizer)
class Featurizer:
    def __init__(self, env):
        self.env = env; n, m, P = env.n, env.m, env.P; load = [0] * m
        for j in range(n):
            for k in range(m): load[env.mu[j][k]] += P[j][k]
        self.scale = float(max(load))

    def __call__(self, mask, timing):
        env, sc = self.env, self.scale; n, m = env.n, env.m
        now = min(t[0] for t in timing.values()); cmax = max(env.jc)
        f = np.zeros((n, N_FEAT), dtype=np.float32); ms = set(mask)
        for j in range(n):
            k = env.ptr[j]; done = k >= m; rem = sum(env.P[j][k:]) if not done else 0
            f[j, 0] = 1.0 if done else 0.0; f[j, 1] = 1.0 if j in ms else 0.0
            f[j, 2] = rem / sc; f[j, 3] = (m - k) / m; f[j, 4] = (env.jc[j] - now) / sc
            if not done:
                s, fi, mach, bind = timing[j]
                f[j, 5] = env.P[j][k] / sc; f[j, 6] = (s - now) / sc; f[j, 7] = (fi - now) / sc
                f[j, 8] = (env.mf[mach] - now) / sc; f[j, 9] = 1.0 if bind == 'machine' else 0.0
        g = np.array([env.done_ops / (n * m), (cmax - now) / sc], dtype=np.float32)
        return f, g


# ------------------------------------------------------------- network (as ppo_pilot.Policy)
class NPPolicy:
    def __init__(self, sd):
        self.W = {k: v.astype(np.float64) for k, v in sd.items()}

    def lin(self, x, name): return x @ self.W[name + '.weight'].T + self.W[name + '.bias']

    def logits(self, f, g, mask):
        n = f.shape[0]; x = np.concatenate([f, np.repeat(g[None], n, 0)], 1)
        h = np.tanh(self.lin(np.tanh(self.lin(x, 'enc.0')), 'enc.2'))
        c = np.tanh(self.lin(h.mean(0), 'ctx.0'))
        z = np.concatenate([h, np.repeat(c[None], n, 0)], 1)
        lg = self.lin(np.tanh(self.lin(z, 'pi.0')), 'pi.2')[:, 0]
        lg = np.where(mask, lg, -1e9); return lg


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--policy', default=os.path.join(HERE, 'results', 'policy_seed0.pt'))
    a.add_argument('--instance', default='ta01'); a.add_argument('--target_cut', type=int, default=50)
    args = a.parse_args()
    pol = NPPolicy(load_pt(args.policy)['policy'])
    ins = load_instance(os.path.join(HERE, 'instances', f'{args.instance}.txt')); n, m, mu, P = ins
    env = JSSP(*ins); fz = Featurizer(env); env.reset(); seq, steps = [], []
    while env.done_ops < n * m:
        mask, tm = env.maxplus_mask(); f, g = fz(mask, tm)
        mk = np.zeros(n, dtype=bool); mk[mask] = True
        lg = pol.logits(f, g, mk); p = np.exp(lg - lg.max()); p /= p.sum(); act = int(lg.argmax())
        if len(mask) > 1:
            dc = ex.decision_counterfactuals(env, act); ok, tot = ex.check_decision_exact(env, dc)
            top = sorted(((float(p[j]), int(j)) for j in mask), reverse=True)
            steps.append(dict(step=env.done_ops + 1, chosen=act, op=env.ptr[act], start=dc['start'], cstar=dc['cstar'],
                              mask=[int(j) for j in mask], probs={str(j): round(float(p[j]), 3) for j in mask},
                              margin=round(top[0][0] - top[1][0], 3), fidelity=[ok, tot], text=ex.text(dc, P),
                              alternatives=dc['alternatives']))
        seq.append(act); env.step(act)
    res = ex.residuation(n, m, mu, P, seq); T = res['cmax'] - args.target_cut
    resT = ex.residuation(n, m, mu, P, seq, T=T)
    must = {f'{j},{k}': resT['x'][(j, k)] - resT['L'][(j, k)] for (j, k) in resT['order'] if resT['x'][(j, k)] > resT['L'][(j, k)]}
    ok2, tot2 = ex.check_slack_exact(n, m, mu, P, seq, res)
    print(json.dumps(dict(instance=args.instance, cmax=res['cmax'], critical=len(res['critical']),
                          target=T, n_must=len(must), max_adv=max(must.values()) if must else 0,
                          slack_fid=[ok2, tot2], cf_fid=[sum(s['fidelity'][0] for s in steps), sum(s['fidelity'][1] for s in steps)])))
    out = dict(instance=args.instance, seq=seq, cmax=res['cmax'], critical=[list(o) for o in res['critical']],
               target=T, must_advance=must, steps=steps)
    json.dump(out, open(os.path.join(HERE, 'results', f'example_{args.instance}.json'), 'w'), indent=1, default=str)
