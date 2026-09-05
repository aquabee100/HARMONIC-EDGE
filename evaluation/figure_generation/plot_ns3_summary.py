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

methods = ['HARMONIC-EDGE', 'DATA-MSGA', 'MH-MT-PCO', 'TORS', 'Max-Min']
latency = [3.071, 3.209, 3.131, 3.264, 3.222]
misses = [22, 40, 28, 45, 38]

y = np.arange(len(methods))
bar_height = 0.34

def style_horizontal_axis(ax):
    ax.tick_params(axis='both', labelsize=TICK_SIZE, length=2.5, width=0.8)
    ax.grid(axis='x', linestyle='-', linewidth=GRID_LINEWIDTH, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LINEWIDTH)




fig, ax = plt.subplots(figsize=FIGSIZE)

bars = ax.barh(
    y, latency, height=bar_height,
    color=COLOR_HARMONIC,
    edgecolor=BAR_EDGE,
    linewidth=BAR_LINEWIDTH
)

ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=TICK_SIZE)
ax.invert_yaxis()
ax.set_xlabel('Mean ns-3 execution/replay latency (s)', fontsize=LABEL_SIZE)
ax.set_xlim(2.95, 3.30)
ax.set_xticks(np.arange(2.95, 3.301, 0.05))
style_horizontal_axis(ax)

for bar, value in zip(bars, latency):
    ax.text(
        value + 0.004,
        bar.get_y() + bar.get_height() / 2,
        f'{value:.3f}',
        ha='left',
        va='center',
        fontsize=ANNOT_SIZE,
        color='black'
    )

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / 'ns3_mean_latency.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'ns3_mean_latency.png', dpi=600, bbox_inches='tight')
plt.close(fig)




fig, ax = plt.subplots(figsize=FIGSIZE)

bars = ax.barh(
    y, misses, height=bar_height,
    color=COLOR_HARMONIC,
    edgecolor=BAR_EDGE,
    linewidth=BAR_LINEWIDTH
)

ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=TICK_SIZE)
ax.invert_yaxis()
ax.set_xlabel('Deadline misses (of 90 tasks)', fontsize=LABEL_SIZE)
ax.set_xlim(0, 50)
ax.set_xticks(np.arange(0, 51, 10))
style_horizontal_axis(ax)

for bar, value in zip(bars, misses):
    ax.text(
        value + 0.7,
        bar.get_y() + bar.get_height() / 2,
        f'{value}',
        ha='left',
        va='center',
        fontsize=ANNOT_SIZE,
        color='black'
    )

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / 'ns3_deadline_misses.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'ns3_deadline_misses.png', dpi=600, bbox_inches='tight')
