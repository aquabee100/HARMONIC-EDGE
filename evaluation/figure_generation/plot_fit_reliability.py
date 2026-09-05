import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)





plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif',
                   'TeX Gyre Termes', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COLOR_HARMONIC = '#355C7D'
BAR_EDGE = 'black'
BAR_LINEWIDTH = 0.6
TICK_SIZE = 8
LABEL_SIZE = 8
ANNOT_SIZE = 6.5
GRID_LINEWIDTH = 0.4
GRID_ALPHA = 0.35
SPINE_LINEWIDTH = 0.8
FIGSIZE = (3.5, 2.4)

labels = ['Block 1', 'Block 2', 'Block 3', 'Pooled']
delivery = [94.0, 96.0, 100.0, 96.7]
value_labels = ['94%', '96%', '100%', '96.7%']

x = np.arange(len(labels))
width = 0.34

fig, ax = plt.subplots(figsize=FIGSIZE)

bars = ax.bar(
    x, delivery, width,
    color=COLOR_HARMONIC,
    edgecolor=BAR_EDGE,
    linewidth=BAR_LINEWIDTH
)

ax.set_ylabel('End-to-end delivery (%)', fontsize=LABEL_SIZE)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=TICK_SIZE)
ax.set_ylim(88, 102)
ax.set_yticks(np.arange(88, 103, 2))
ax.tick_params(axis='both', labelsize=TICK_SIZE, length=2.5, width=0.8)

ax.grid(axis='y', linestyle='-', linewidth=GRID_LINEWIDTH, alpha=GRID_ALPHA)
ax.set_axisbelow(True)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(SPINE_LINEWIDTH)


ax.axhline(
    96.7,
    color=COLOR_HARMONIC,
    linestyle='--',
    linewidth=0.8,
    alpha=0.9,
    zorder=1
)

for bar, txt, value in zip(bars, value_labels, delivery):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.28,
        txt,
        ha='center',
        va='bottom',
        fontsize=ANNOT_SIZE,
        color='black'
    )

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / 'fit_block_reliability.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'fit_block_reliability.png', dpi=600, bbox_inches='tight')
