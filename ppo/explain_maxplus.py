"""Max-Plus counterfactual explanations for dispatching decisions and schedules.

Builds on the recurrence of the ICAART paper,
    x_{j,k} = p_{j,k} (x) ( x_{j,k-1} (+) tau^{(j,k)} ),
and adds two kinds of counterfactual explanation, both exact for the model:

1. Decision level (why this job and not another?)
   For an alternative b at a dispatch step, the minimal reduction of its binding
   term (job ready time or machine release time) that would
     (a) let b start no later than the chosen job, and
     (b) for a job outside the Max-Plus mask, bring it into the mask.
   Since max(a, b) <= t  <=>  a <= t and b <= t  (residuation of (+)),
   the required change is read directly off the recurrence.

2. Schedule level (what must change to reach a target makespan T?)
   For the finished schedule with fixed machine sequences, the latest
   completion times L(T) are the greatest solution of the (max,+) inequalities
   x_succ >= p_succ + x_i, x_i <= T. This is Max-Plus residuation; it is
   computed by one backward pass. Slack = L(Cmax) - x; the zero-slack operations
   form the critical path. For T < Cmax, x - L(T) > 0 tells, for every operation,
   how much earlier it must finish.

Every explanation is checked by re-simulating the recurrence with the
counterfactual change applied (fidelity check).
"""
import copy, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mpql import JSSP  # noqa: E402


# ---------------------------------------------------------------- simulation
def simulate(n, m, mu, P, seq, delay=None, dur=None):
    """Forward recurrence for a dispatch sequence. delay[(j,k)] adds idle time
    before the start of (j,k); dur[(j,k)] overrides its duration."""
    delay = delay or {}; dur = dur or {}
    ptr = [0] * n; jc = [0] * n; mf = [0] * m
    start, fin, order = {}, {}, []
    for j in seq:
        k = ptr[j]; mach = mu[j][k]
        p = dur.get((j, k), P[j][k])
        s = max(jc[j], mf[mach]) + delay.get((j, k), 0)
        start[(j, k)] = s; fin[(j, k)] = s + p
        jc[j] = mf[mach] = s + p; ptr[j] += 1; order.append((j, k))
    return start, fin, order


# ------------------------------------------------- schedule-level residuation
def residuation(n, m, mu, P, seq, T=None):
    """Latest completion times L(T) by backward Max-Plus residuation on the
    fixed-sequence schedule. Returns dict with x, L, slack, critical ops."""
    start, fin, order = simulate(n, m, mu, P, seq)
    cmax = max(fin.values())
    T = cmax if T is None else T
    succ = {op: [] for op in order}
    last_on = {}
    for (j, k) in order:                     # machine successors in dispatch order
        mach = mu[j][k]
        if mach in last_on: succ[last_on[mach]].append((j, k))
        last_on[mach] = (j, k)
        if k > 0: succ[(j, k - 1)].append((j, k))   # job successor
    L = {}
    for op in reversed(order):               # residuation: greatest x with x_s >= p_s + x_i, x <= T
        L[op] = min([T] + [L[s] - P[s[0]][s[1]] for s in succ[op]])
    slack = {op: L[op] - fin[op] for op in order}
    critical = [op for op in order if slack[op] == 0] if T == cmax else None
    return dict(x=fin, start=start, L=L, slack=slack, cmax=cmax, T=T,
                critical=critical, order=order)


def check_slack_exact(n, m, mu, P, seq, res, ops=None):
    """Fidelity of the schedule-level explanation: delaying op i by slack_i keeps
    the makespan, delaying it by slack_i + 1 increases it by exactly 1."""
    ok = 0; tot = 0
    for op in (ops or res['order']):
        s = res['slack'][op]
        _, f1, _ = simulate(n, m, mu, P, seq, delay={op: s})
        _, f2, _ = simulate(n, m, mu, P, seq, delay={op: s + 1})
        tot += 1
        ok += (max(f1.values()) == res['cmax'] and max(f2.values()) == res['cmax'] + 1)
    return ok, tot


# ---------------------------------------------------- decision-level analysis
def decision_counterfactuals(env, chosen):
    """For the current state of a JSSP env (before dispatching `chosen`),
    explain the choice against every other unfinished job."""
    mask, t = env.maxplus_mask()
    cstar = min(v[1] for v in t.values())
    sa = t[chosen][0]
    out = []
    for b, (sb, fb, mb, bind) in sorted(t.items()):
        if b == chosen: continue
        jr, mr = env.jc[b], env.mf[mb]
        e = dict(job=b, op=env.ptr[b], machine=mb, start=sb, finish=fb,
                 binding=bind, in_mask=b in mask)
        # (a) start no later than the chosen job: binding term must drop to <= sa
        e['to_start_first'] = max(0, sb - sa)
        # (b) jobs outside the mask: smallest change that brings it into the mask,
        #     first an earlier start (binding term), else also a shorter duration.
        #     Found by exact re-evaluation of (1) on a copy of the state.
        if b not in mask:
            other = t[chosen][2]
            e['why_excluded'] = (f'starts at {sb}, not before c*={cstar}' if mb == other else
                                 f'on machine {mb}, while machine {other} can finish first (c*={cstar})')
            ds, dp = min_entry(env, b)
            e['to_enter_mask'] = ds; e['shorter_by'] = dp
        out.append(e)
    return dict(chosen=chosen, start=sa, cstar=cstar, mask=mask, alternatives=out)


def min_entry(env, b):
    """Smallest earlier start ds (1..sigma_b) and, if that is not enough,
    smallest duration cut dp that put job b into the Max-Plus mask.
    Binary search; minimality is verified afterwards by check_decision_exact."""
    inm = lambda en: b in en.maxplus_mask()[0]
    sb = env.timing(b)[0]
    if sb > 0 and inm(_reduce(env, b, sb)):
        lo, hi = 1, sb
        while lo < hi:
            mid = (lo + hi) // 2
            if inm(_reduce(env, b, mid)): hi = mid
            else: lo = mid + 1
        return lo, 0
    e0 = _reduce(env, b, sb) if sb > 0 else env
    p = e0.P[b][e0.ptr[b]]
    if p <= 1 or not inm(_shorten(e0, b, p - 1)):
        return sb, None
    lo, hi = 1, p - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if inm(_shorten(e0, b, mid)): hi = mid
        else: lo = mid + 1
    return sb, lo


def _shorten(env, b, dp):
    e2 = copy.deepcopy(env); k = e2.ptr[b]
    e2.P = [row[:] for row in e2.P]; e2.P[b][k] -= dp
    return e2


def _reduce(env, b, amount):
    """Apply a counterfactual: lower the binding term of job b by `amount`
    (and the other term to at most the new start). Returns a modified copy."""
    e2 = copy.deepcopy(env)
    k = e2.ptr[b]; mach = e2.mu[b][k]
    target = max(e2.jc[b], e2.mf[mach]) - amount
    e2.jc[b] = min(e2.jc[b], target); e2.mf[mach] = min(e2.mf[mach], target)
    return e2


def check_decision_exact(env, dc):
    """Fidelity of decision-level counterfactuals: apply the stated minimal
    change, re-evaluate (1), and check the claimed effect; one unit less must
    not be enough (minimality)."""
    ok = tot = 0
    for e in dc['alternatives']:
        b = e['job']
        if e['to_start_first'] > 0:
            tot += 1
            e2 = _reduce(env, b, e['to_start_first'])
            e3 = _reduce(env, b, e['to_start_first'] - 1)
            sa2 = e2.timing(dc['chosen'])[0]
            ok += (e2.timing(b)[0] <= sa2) and (e3.timing(b)[0] > e3.timing(dc['chosen'])[0])
        if not e['in_mask'] and e['shorter_by'] is not None:
            tot += 1
            ds, dp = e['to_enter_mask'], e['shorter_by']
            if dp:
                e2 = _shorten(_reduce(env, b, ds), b, dp)
                e3 = _shorten(_reduce(env, b, ds), b, dp - 1) if dp > 1 else _reduce(env, b, ds)
            else:
                e2 = _reduce(env, b, ds); e3 = _reduce(env, b, ds - 1)
            ok += (b in e2.maxplus_mask()[0]) and (b not in e3.maxplus_mask()[0])
    return ok, tot


def text(dc, P):
    """Plain-language rendering of a decision explanation."""
    a = dc['chosen']; lines = [f"Chose Job {a} (starts at {dc['start']}). Mask: jobs {dc['mask']}."]
    for e in dc['alternatives']:
        term = 'its previous operation' if e['binding'] == 'job' else f"Machine {e['machine']}"
        if e['in_mask'] and e['to_start_first'] > 0:
            lines.append(f"  Job {e['job']} was admissible but starts at {e['start']}; it would start first "
                         f"only if {term} were ready {e['to_start_first']} units earlier.")
        elif e['in_mask']:
            lines.append(f"  Job {e['job']} was admissible and could start as early; the agent preferred Job {a} (L2).")
        elif e['shorter_by'] == 0:
            lines.append(f"  Job {e['job']} was outside the mask ({e['why_excluded']}); it would enter it "
                         f"if {term} were ready {e['to_enter_mask']} units earlier.")
        elif e['shorter_by']:
            when = (f"it started {e['to_enter_mask']} units earlier (at time 0) and " if e['to_enter_mask'] else '')
            lines.append(f"  Job {e['job']} was outside the mask ({e['why_excluded']}); it would enter it "
                         f"only if {when}its operation were {e['shorter_by']} units shorter.")
        else:
            lines.append(f"  Job {e['job']} was outside the mask ({e['why_excluded']}); no change to this job alone brings it in.")
    return '\n'.join(lines)
