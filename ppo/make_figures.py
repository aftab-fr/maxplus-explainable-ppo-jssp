"""Paper figures for the EAAI paper -> results/figures/*.pdf (+ .png previews).
Needs only numpy + matplotlib (no torch). Reads the result JSON/CSV files.
The Gantt figure needs results/example_ta01.json, written by export_example.py (needs torch).
Usage: python make_figures.py"""
import csv, json, os, statistics as S
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bks import BKS

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results'); F = os.path.join(R, 'figures')
os.makedirs(F, exist_ok=True)
J = lambda f: json.load(open(os.path.join(R, f))) if os.path.exists(os.path.join(R, f)) else {}
seeds = [0, 1, 2]
mp = {s: J(f'eval_seed{s}.json') for s in seeds}; st = {s: J(f'eval_structural_seed{s}.json') for s in seeds}
eq = {s: J(f'equal_time_seed{s}.json') for s in seeds}
cp = J('cpsat.json'); cm = J('cpsat_matched.json')
gap = lambda v, b: 100.0 * (v - b) / b
SMALL = [('15x15', 1, 10), ('20x15', 11, 20), ('20x20', 21, 30), ('30x15', 31, 40)]
LARGE = [('30x20', 41, 50), ('50x15', 51, 60), ('50x20', 61, 70), ('100x20', 71, 80)]
names = lambda lo, hi: [f'ta{i:02d}' for i in range(lo, hi + 1)]

# validated categorical palette (slots 1-5 of the reference palette, light mode), gray for simple rules
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY, INK, INK2 = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac',
                                                        '#8c8c8c', '#191919', '#666666')
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def save(fig, name):
    fig.savefig(os.path.join(F, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(F, name + '.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
    print('wrote', name)


def seed_means(src, key, ns):
    out = []
    for s in seeds:
        v = [gap(src[s][n][key], BKS[n]) for n in ns if n in src[s] and key in src[s][n]]
        if v: out.append(S.mean(v))
    return out


# ---------------------------------------------------------------- 1. gap by size (ta01-ta40)
def fig_gap_by_size():
    methods = [('PPO greedy, Max-Plus mask', mp, 'ppo_greedy', BLUE),
               ('PPO sampling, Max-Plus mask', mp, 'ppo_sample_best', ORANGE),
               ('PPO sampling, structural mask', st, 'ppo_sample_best', AQUA),
               ('Randomised FIFO, same time', eq, 'randomised_fifo_equal_time', YELLOW),
               ('MWKR (single run)', mp, 'MWKR', GRAY)]
    fig, ax = plt.subplots(figsize=(6.6, 2.6)); w = 0.15; x = np.arange(len(SMALL))
    for i, (lab, src, key, col) in enumerate(methods):
        m = [S.mean(seed_means(src, key, names(lo, hi))) for _, lo, hi in SMALL]
        sd = [S.stdev(v) if len(v := seed_means(src, key, names(lo, hi))) > 1 else 0 for _, lo, hi in SMALL]
        ax.bar(x + (i - 2) * w, m, w * 0.88, yerr=sd, color=col, label=lab, error_kw=dict(lw=0.7, ecolor=INK2, capsize=1.5))
    c5 = [S.mean(gap(cp[n]['makespan'], BKS[n]) for n in names(lo, hi) if n in cp) for _, lo, hi in SMALL]
    ax.scatter(x, c5, marker='_', s=260, color=INK, zorder=5, label='CP-SAT, 5 min (reference)')
    ax.set_xticks(x, [g for g, _, _ in SMALL]); ax.set_ylabel('Gap to best known (%)')
    ax.set_xlabel('Instance size (jobs x machines), Taillard ta01-ta40')
    ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, 1.22)); ax.grid(axis='x', visible=False)
    save(fig, 'fig_gap_by_size')


# ---------------------------------------------------------------- 2. mask ablation, per seed
ABL_PANELS = [('ppo_greedy', 'Greedy (1 schedule)'), ('ppo_sample_best', 'Sampling (1,000 schedules)')]


def ablation_panel(ax, key, title):
    for xi, (src, lab, col) in enumerate([(mp, 'Max-Plus\nmask', BLUE), (st, 'Structural\nmask', ORANGE)]):
        v = seed_means(src, key, names(1, 40))
        ax.scatter([xi] * len(v), v, s=28, color=col, edgecolor='white', linewidth=0.8, zorder=3)
        ax.hlines(S.mean(v), xi - 0.18, xi + 0.18, color=INK, lw=1.2, zorder=4)
        ax.text(xi + 0.24, S.mean(v), f'{S.mean(v):.1f}', va='center', fontsize=7, color=INK)
    ax.set_xticks([0, 1], ['Max-Plus\nmask', 'Structural\nmask']); ax.set_xlim(-0.5, 1.7)
    ax.set_title(title); ax.grid(axis='x', visible=False)


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=False)
    for ax, (key, title) in zip(axes, ABL_PANELS):
        ablation_panel(ax, key, title)
    axes[0].set_ylabel('Mean gap, ta01-ta40 (%)\none dot per training seed')
    save(fig, 'fig_ablation')


# ---------------------------------------------------------------- 3. time vs quality
def fig_time_quality():
    ns = names(1, 40)
    t = lambda src, k: S.mean(src[s][n][k] for s in seeds for n in ns if n in src[s])
    g = lambda src, k: S.mean(seed_means(src, k, ns))
    pts = [('PPO greedy', t(mp, 'ppo_greedy_time'), g(mp, 'ppo_greedy'), BLUE, 'o'),
           ('PPO sampling (1,000)', t(mp, 'ppo_sample_time'), g(mp, 'ppo_sample_best'), BLUE, 's'),
           ('Randomised FIFO, same budget', t(mp, 'randomised_fifo_time'), g(mp, 'randomised_fifo_best'), YELLOW, 's'),
           ('Randomised FIFO, same time', t(eq, 'time'), g(eq, 'randomised_fifo_equal_time'), YELLOW, 'D'),
           ('CP-SAT, 1 s', 1.0, S.mean(gap(cm[n]['t1']['makespan'], BKS[n]) for n in ns), ORANGE, 'o'),
           ('CP-SAT, PPO-sampling time', S.mean(cm[n]['tppo']['limit'] for n in ns),
            S.mean(gap(cm[n]['tppo']['makespan'], BKS[n]) for n in ns), ORANGE, 's'),
           ('CP-SAT, 5 min', S.mean(cp[n]['time'] for n in ns), S.mean(gap(cp[n]['makespan'], BKS[n]) for n in ns), ORANGE, 'D')]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    off = {'PPO greedy': (6, 4), 'PPO sampling (1,000)': (6, 4), 'Randomised FIFO, same budget': (6, 3),
           'Randomised FIFO, same time': (6, -9), 'CP-SAT, 1 s': (6, -9), 'CP-SAT, PPO-sampling time': (-58, 8),
           'CP-SAT, 5 min': (-8, 9)}
    for lab, x, y, col, mk in pts:
        ax.scatter(x, y, s=42, color=col, marker=mk, edgecolor='white', linewidth=0.8, zorder=3)
        ax.annotate(lab, (x, y), xytext=off[lab], textcoords='offset points', fontsize=6.5, color=INK)
    ax.set_xscale('log'); ax.set_xlabel('Mean wall-clock time per instance (s, log scale)')
    ax.set_ylabel('Mean gap, ta01-ta40 (%)'); ax.set_ylim(-1, 26); ax.set_xlim(0.4, 900)
    save(fig, 'fig_time_quality')


# ---------------------------------------------------------------- 4. generalisation to larger instances
def fig_generalisation():
    groups = SMALL + LARGE; ops = [int(a) * int(b) for a, b in (gname.split('x') for gname, _, _ in groups)]
    series = [('PPO greedy, Max-Plus', 'ppo_greedy', BLUE, 'o', '-'), ('PPO sampling, Max-Plus', 'ppo_sample_best', BLUE, 's', '--'),
              ('Randomised FIFO, same budget', 'randomised_fifo_best', YELLOW, 's', '--'), ('FIFO', 'FIFO', GRAY, 'o', '-'),
              ('MWKR', 'MWKR', GRAY, '^', ':')]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for lab, key, col, mk, ls in series:
        y = [S.mean(seed_means(mp, key, names(lo, hi))) for _, lo, hi in groups]
        ax.plot(range(len(groups)), y, color=col, marker=mk, ls=ls, lw=1.6, ms=5, label=lab, mec='white', mew=0.6)
    ax.axvline(3.5, color=INK2, lw=0.7, ls=':')
    ax.text(1.5, 0.97, 'budget 1,000', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5, color=INK2)
    ax.text(5.5, 0.97, 'budget 100', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5, color=INK2)
    ax.set_xticks(range(len(groups)), [f'{g}\n({o})' for (g, _, _), o in zip(groups, ops)])
    ax.set_xlabel('Instance size (operations); policy trained on random 15x15 only')
    ax.set_ylabel('Gap to best known (%)'); ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, 1.25))
    save(fig, 'fig_generalisation')


# ---------------------------------------------------------------- 5. training curves
def training_panel(ax):
    for tagname, lab, col in [('', 'Max-Plus mask', BLUE), ('structural_', 'Structural mask', ORANGE)]:
        curves = []
        for s in seeds:
            f = os.path.join(R, f'train_log_{tagname}seed{s}.csv')
            if not os.path.exists(f): continue
            rows = list(csv.DictReader(open(f)))
            y = np.array([float(r['mean_gap_to_lb']) for r in rows]) * 100
            k = 50; curves.append(np.convolve(y, np.ones(k) / k, mode='valid'))
        if not curves: continue
        L = min(map(len, curves)); C = np.array([c[:L] for c in curves]); x = np.arange(L) + 50
        ax.plot(x, C.mean(0), color=col, lw=1.6, label=f'{lab} (mean of {len(curves)} seeds)')
        ax.fill_between(x, C.min(0), C.max(0), color=col, alpha=0.18, lw=0)
    ax.set_xlabel('PPO update (16 episodes each)'); ax.set_ylabel('Training gap to lower bound (%)\nmoving average, 50 updates')
    ax.legend(loc='upper right')


def fig_training():
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    training_panel(ax)
    save(fig, 'fig_training')


# ---------------------------------------------------------------- 2+5. Figure 3: ablation and training in one row
def fig_mask():
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.75], wspace=0.5)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, (key, title), tag in zip(axes[:2], ABL_PANELS, 'ab'):
        ablation_panel(ax, key, f'({tag}) {title}')
        ax.set_xticks([0, 1], ['Max-Plus', 'Structural']); ax.set_xlabel('Mask')
    axes[0].set_ylabel('Mean gap, ta01-ta40 (%)')
    training_panel(axes[2]); axes[2].set_title('(c) Training curves')
    axes[2].set_ylabel('Training gap to\nlower bound (%)')
    h, l = axes[2].get_legend_handles_labels()
    axes[2].legend(h, [x.split(' (')[0] for x in l], loc='upper right', ncol=1, handlelength=1.4)
    lo, hi = axes[2].get_ylim(); axes[2].set_ylim(lo, hi + 0.30 * (hi - lo))
    save(fig, 'fig_mask')


# ---------------------------------------------------------------- 6. Gantt with critical path and slack
def fig_gantt():
    ex_f = os.path.join(R, 'example_ta01.json')
    if not os.path.exists(ex_f):
        print('skip fig_gantt: run export_example.py first (needs torch)'); return
    import sys; sys.path.insert(0, os.path.dirname(HERE))
    from mpql import load_instance
    import explain_maxplus as ex
    d = json.load(open(ex_f)); n, m, mu, P = load_instance(os.path.join(HERE, 'instances', f"{d['instance']}.txt"))
    res = ex.residuation(n, m, mu, P, d['seq']); crit = set(res['critical'])
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    for (j, k), f in res['x'].items():
        s = res['start'][(j, k)]; mach = mu[j][k]; c = (j, k) in crit
        ax.barh(mach, f - s, left=s, height=0.66, color='#c99b38' if c else '#8fd7d7', edgecolor='white', linewidth=0.6)
        if not c and res['slack'][(j, k)] > 0:
            ax.plot([f, f + res['slack'][(j, k)]], [mach + 0.44, mach + 0.44], color='#8c8c8c', lw=0.9, alpha=0.9)
    hl = d.get('highlight')
    if hl:
        op = tuple(hl['op']); s = res['start'][op]; mh = mu[op[0]][op[1]]
        ax.barh(mh, res['x'][op] - s, left=s, height=0.72, fill=False, edgecolor=INK, linewidth=1.4)
        ax.annotate(hl['label'], (s + (res['x'][op] - s) / 2, mh - 0.4), xytext=(30, 16), textcoords='offset points', fontsize=7,
                    ha='left', color=INK, arrowprops=dict(arrowstyle='-', color=INK, lw=0.8))
    ax.axvline(res['cmax'], color=INK, lw=0.8); ax.text(res['cmax'], m - 0.3, f" Cmax = {res['cmax']}", fontsize=7)
    ax.set_yticks(range(m), [f'M{i}' for i in range(m)], fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel('Time')
    ax.grid(axis='y', visible=False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color='#c99b38', label=f'Critical operations (slack 0, n={len(crit)})'),
                       Patch(color='#8fd7d7', label='Other operations'),
                       Line2D([], [], color='#8c8c8c', lw=0.9, label='Spare time (slack)')],
              ncol=3, loc='upper left', bbox_to_anchor=(0, 1.16))
    save(fig, 'fig_gantt_example')


if __name__ == '__main__':
    fig_gap_by_size(); fig_ablation(); fig_time_quality(); fig_generalisation(); fig_training(); fig_mask(); fig_gantt()
