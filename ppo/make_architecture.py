"""Architecture figure for the EAAI paper -> results/figures/fig_architecture.pdf/.png
Needs only matplotlib. Usage: python make_architecture.py"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, 'results', 'figures')
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, AQUA, INK, INK2 = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
LB, LO, LA, LG = '#e3effc', '#fde9df', '#dcf5ee', '#f2f2f2'      # light fills of the same hues
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})

fig, ax = plt.subplots(figsize=(7.6, 4.4)); ax.set_xlim(-1, 104); ax.set_ylim(0, 61); ax.axis('off')


def box(x, y, w, h, title, body, fill, edge, tsize=7.4, bsize=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2',
                                fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - 2.0, title, ha='center', va='top', fontsize=tsize, weight='bold', color=INK)
    ax.text(x + w / 2, y + h - 5.6, body, ha='center', va='top', fontsize=bsize, color=INK, linespacing=1.35)


def arrow(p, q, col=INK2, rad=0.0, ls='-', lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, color=col, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', linestyle=ls))


def label(x, y, s, col=INK2, size=6.0, ha='center'):
    ax.text(x, y, s, fontsize=size, color=col, ha=ha, va='center', style='italic')


# inputs
box(0, 34, 19, 19, 'Shop state', 'instance $(P,\\mu)$\njob pointers $\\mathrm{ptr}_j$\ncompletions $x_{j,k-1}$\nmachine releases $\\tau_i$',
    LG, INK2)
# Max-Plus engine (center-left)
box(23, 32, 22, 23, 'Max-Plus engine', 'for every unfinished job $j$:\n$\\sigma_j = x_{j,k-1}\\oplus\\tau_{\\mu_{j,k}}$\n$\\phi_j = p_{j,k}\\otimes\\sigma_j$\nbinding constraint\n(job or machine)', LB, BLUE)
arrow((19.8, 43.5), (22.4, 43.5))

# three uses
box(50, 44, 24, 11, '(a) Max-Plus mask $\\mathcal{A}_{\\mathrm{MP}}$', 'Giffler-Thompson conflict set;\nan optimum stays reachable', LB, BLUE, tsize=7.0)
box(50, 30, 24, 11, '(b) Job features', '10 per job + 2 global,\nindependent of instance size', LB, BLUE, tsize=7.0)
box(50, 3, 24, 22, '(c) Explainer', 'L1: decision counterfactuals\n(residuation of $\\oplus$)\nL1: slack, critical path,\ntarget makespan $L(T)$\nL2: policy probabilities', LO, ORANGE, tsize=7.0)
arrow((45.6, 49), (49.4, 49.5)); arrow((45.6, 42), (49.4, 35.5)); arrow((40, 31.4), (55, 25.6), rad=0.15)
label(34, 29.5, 'same evaluation', size=5.6)

# PPO policy
box(79, 30, 24, 25, 'PPO policy', 'shared job encoder\n(permutation-equivariant)\nmean context vector\nlogits, masked by (a)\n$\\rightarrow$ action: job $j$', LA, AQUA)
arrow((74.6, 49.5), (78.4, 47)); arrow((74.6, 35.5), (78.4, 38))

# environment step back to state (loop over the top)
arrow((91, 55.8), (9.5, 53.8), rad=0.10, col=AQUA, lw=1.2)
label(50, 60.2, 'dispatch job $j$: append its next operation, update $x$ and $\\tau$  (one step per operation)', col=INK, size=6.2)
# probabilities to explainer (L2)
arrow((84, 29.4), (74.8, 20), rad=-0.15, col=AQUA, ls='--')
label(76.5, 27.8, 'probabilities', size=5.8, ha='left')

# fidelity check and planner
box(79, 3, 24, 18, 'Fidelity check', 'apply the stated change,\nre-simulate Eq. (1):\neffect holds, one unit\nless is not enough', LO, ORANGE, tsize=7.0)
arrow((74.6, 12), (78.4, 12))
box(23, 3, 22, 18, 'Planner', '"why not job $b$?"\n"what must finish earlier\nto reach makespan $T$?"\nverified answer', LG, INK2, tsize=7.0)
arrow((49.4, 12), (45.6, 12), col=ORANGE, lw=1.2)
label(47.5, 14.2, 'answers', size=5.6)

fig.savefig(os.path.join(F, 'fig_architecture.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(F, 'fig_architecture.png'), dpi=220, bbox_inches='tight')
print('wrote fig_architecture')
