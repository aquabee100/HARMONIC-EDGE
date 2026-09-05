import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




k_labels = ['$K=4$', '$K=5$', '$K=6$']
harmonic_pct = [11.1, 24.2, 8.9]
graph_pct = [1.42, 5.38, 0.45]
gain_labels = [r'7.8$\times$', r'4.5$\times$', r'19.8$\times$']

x = np.arange(len(k_labels))
width = 0.34




plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif',
                   'TeX Gyre Termes', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(3.5, 2.4))

color_harmonic = '#355C7D'
color_graph = '#C06C3E'

bars1 = ax.bar(x - width/2, harmonic_pct, width,
               label=r'Harmonic $\ker B_1 \cap \ker B_2^\top$',
               color=color_harmonic, edgecolor='black', linewidth=0.6)

bars2 = ax.bar(x + width/2, graph_pct, width,
               label=r'Graph-only $\ker B_1$',
               color=color_graph, edgecolor='black',
               linewidth=0.6, hatch='///')




ax.set_ylabel('Certified infeasible placements (%)', fontsize=8)
ax.set_xlabel('Tasks per batch', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(k_labels, fontsize=8)
ax.set_ylim(0, 30)
ax.set_yticks(np.arange(0, 26, 5))
ax.tick_params(axis='both', labelsize=8, length=2.5, width=0.8)
ax.grid(axis='y', linestyle='-', linewidth=0.4, alpha=0.35)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)




def annotate(bars, values, color):
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                f'{v:.2f}', ha='center', va='bottom',
                fontsize=6.5, color=color)

annotate(bars1, harmonic_pct, color_harmonic)
annotate(bars2, graph_pct, color_graph)



for xi, h1, h2, gain in zip(x, harmonic_pct, graph_pct, gain_labels):
    top = max(h1, h2)
    ax.text(xi, top + 2.6, gain, ha='center', va='bottom',
            fontsize=7.5, color='black')




ax.legend(fontsize=7, frameon=False, ncol=1, handlelength=1.6,
          columnspacing=1.0, handletextpad=0.5, labelspacing=0.35,
          loc='lower center', bbox_to_anchor=(0.5, 1.0),
          borderaxespad=0.0)

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / 'capacity_screening.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'capacity_screening.png', dpi=600, bbox_inches='tight')
