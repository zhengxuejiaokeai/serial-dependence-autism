# -*- coding: utf-8 -*-
"""Fig1 schematic: two-stage push-pull model + autism mapping."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIG, exist_ok=True)


def node(ax, x, y, r, label, color, fs=12):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor='k', lw=1.6, zorder=3))
    ax.text(x, y, label, ha='center', va='center', fontsize=fs, fontweight='bold', zorder=4)


def arrow(ax, xy1, xy2, color, lw=2.2, label='', loff=(0, 0), tcol='k', fs=10):
    a = FancyArrowPatch(xy1, xy2, arrowstyle='-|>', mutation_scale=14, color=color, lw=lw, zorder=2)
    ax.add_patch(a)
    if label:
        mx = (xy1[0] + xy2[0]) / 2 + loff[0]
        my = (xy1[1] + xy2[1]) / 2 + loff[1]
        ax.text(mx, my, label, fontsize=fs, color=tcol, ha='center', va='center')


fig = plt.figure(figsize=(15, 5.2))

# ---- Panel A: two-stage circuit ----
ax = fig.add_axes([0.02, 0.10, 0.33, 0.86]); ax.axis('off')
ax.set_xlim(0, 11); ax.set_ylim(0, 9); ax.set_aspect('equal')
ax.text(0.3, 8.7, 'A  Two-stage push–pull circuit', fontsize=13, fontweight='bold',
        ha='left', va='top')

node(ax, 3.0, 4.5, 1.0, 'S\n(sensory)', '#c0392b', fs=12)
node(ax, 8.0, 4.5, 1.0, 'M\n(decision)', '#2471a3', fs=12)
arrow(ax, (4.05, 4.5), (6.95, 4.5), '#7d3c98', label='feedforward', loff=(0, 0.75))
# stimulus input to S
arrow(ax, (2.1, 0.8), (2.6, 3.45), 'k', label='stimulus θ', loff=(-1.3, 0))
# S self STD (small loop above the node, arrowhead clear of any label)
a = FancyArrowPatch((2.3, 5.55), (3.1, 5.95), connectionstyle='arc3,rad=0.45',
                    arrowstyle='-|>', mutation_scale=12, color='#c0392b', lw=2)
ax.add_patch(a)
ax.text(0.9, 7.7, 'STD (depression)\n→ repulsion', fontsize=9.5, color='#c0392b',
        ha='center', va='center')
# response trace T in M (loop above the node, mirrored)
a = FancyArrowPatch((8.7, 5.55), (7.9, 5.95), connectionstyle='arc3,rad=0.45',
                    arrowstyle='-|>', mutation_scale=12, color='#2471a3', lw=2)
ax.add_patch(a)
ax.text(10.2, 7.7, 'response trace T\n→ attraction', fontsize=9.5, color='#2471a3',
        ha='center', va='center')
# output
arrow(ax, (8.0, 3.45), (8.0, 2.4), 'k', label='decode', loff=(1.1, 0))

# ---- Panel B: two-trial task ----
ax = fig.add_axes([0.39, 0.10, 0.26, 0.86]); ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 9)
ax.text(0.0, 8.7, 'B  Two-trial protocol', fontsize=13, fontweight='bold',
        ha='left', va='top')
ax.plot([0.5, 9.5], [5.0, 5.0], color='k', lw=2)
for x, lbl in [(0.5, 'S1\nθ_stim'), (3.0, 'ISI'), (6.5, 'S2\nθ_stim'), (9.5, 'decode')]:
    ax.text(x, 4.4, lbl, ha='center', va='top', fontsize=10)
ax.add_patch(FancyBboxPatch((0.4, 5.35), 1.9, 0.9, boxstyle='round,pad=0.1',
                            facecolor='#c0392b', alpha=0.2))
ax.add_patch(FancyBboxPatch((6.4, 5.35), 1.9, 0.9, boxstyle='round,pad=0.1',
                            facecolor='#2471a3', alpha=0.2))
ax.text(5.0, 2.9, 'θ_stim (stimulus history) and θ_resp\n(response history) controlled independently',
        fontsize=10, ha='center', va='center',
        bbox=dict(fc='#f5f5f5', ec='0.5', boxstyle='round,pad=0.4'))

# ---- Panel C: autism mapping ----
ax = fig.add_axes([0.70, 0.10, 0.29, 0.86]); ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 9)
ax.text(0.0, 8.7, 'C  Autism lesions', fontsize=13, fontweight='bold',
        ha='left', va='top')
boxes = [
    (0.4, 5.3, 9.2, 1.8, '#2471a3', 'Feigin et al. 2021\nprior-choice influence ↑',
     'w_T ↑  →  attraction ↑ (repulsion unchanged)'),
    (0.4, 2.8, 9.2, 1.8, '#c0392b', 'Tsujita et al. 2025\nperceptual stage ↓',
     'α_D ↓  →  repulsion ↓ (attraction intact)'),
]
for (x, y, w, h, c, t1, t2) in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15',
                                facecolor=c, alpha=0.15, edgecolor=c, lw=1.8))
    ax.text(x + w / 2, y + h - 0.55, t1, fontsize=10, ha='center', va='center', fontweight='bold')
    ax.text(x + w / 2, y + 0.55, t2, fontsize=10, ha='center', va='center', color=c, fontweight='bold')
ax.text(5.0, 1.4, 'both shift the push–pull balance\n→ enhanced net attraction', fontsize=9.5,
        ha='center', va='center', style='italic')

fig.savefig(os.path.join(FIG, 'Fig1_schematic.png'), dpi=130, bbox_inches='tight')
print('saved Fig1_schematic.png')
