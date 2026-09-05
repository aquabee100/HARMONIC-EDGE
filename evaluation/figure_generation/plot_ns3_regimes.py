import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




data = {
    'HARMONIC-EDGE': {'x': [2.840, 2.990, 3.383], 'y': [6, 5, 11],
                      'marker': 'o', 'ls': '-',  'color': '#355C7D', 'ms': 5.7},
    'DATA-MSGA':     {'x': [2.960, 3.120, 3.547], 'y': [13, 11, 16],
                      'marker': 's', 'ls': '--', 'color': '#C06C3E', 'ms': 4.7},
    'MH-MT-PCO':     {'x': [2.890, 3.070, 3.433], 'y': [8, 7, 13],
                      'marker': '^', 'ls': '-.', 'color': '#5B7F57', 'ms': 4.7},
    'TORS':          {'x': [3.000, 3.200, 3.592], 'y': [14, 13, 18],
                      'marker': 'D', 'ls': ':',  'color': '#8B4A4A', 'ms': 5.4},
    'Max-Min':       {'x': [3.000, 3.130, 3.536], 'y': [14, 9, 15],
                      'marker': 'v', 'ls': '--', 'color': '#77669A', 'ms': 4.2},
}
regimes = ['N', 'T', 'V']



offsets = {
    ('TORS', 'N'):    (-7.5, 3.0),
    ('Max-Min', 'N'): (3.0, 3.5),
    ('TORS', 'V'):    (-2.0, 4.5),
    ('DATA-MSGA', 'V'): (3.0, 1.0),
    ('DATA-MSGA', 'N'): (-8.5, -2.0),
    ('Max-Min', 'V'): (2.5, -6.5),
    ('MH-MT-PCO', 'T'): (-8.0, 1.5),
    ('MH-MT-PCO', 'V'): (2.5, -7.5),
    ('HARMONIC-EDGE', 'T'): (2.5, -7.5),
}


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif',
                   'TeX Gyre Termes', 'STIXGeneral'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(3.5, 2.8))

for method, d in data.items():
    is_main = method == 'HARMONIC-EDGE'
    ax.plot(d['x'], d['y'], marker=d['marker'], linestyle=d['ls'],
            color=d['color'], linewidth=1.8 if is_main else 1.0,
            markersize=d['ms'], markeredgecolor='black',
            markeredgewidth=0.45, label=method,
            zorder=6 if is_main else 3)
    for x, y, regime in zip(d['x'], d['y'], regimes):
        ax.annotate(regime, (x, y),
                    xytext=offsets.get((method, regime), (2.5, 3.5)),
                    textcoords='offset points', fontsize=6.2,
                    color=d['color'],
                    fontweight='bold' if is_main else 'normal', zorder=7)




ax.set_xlim(2.80, 3.66)
ax.set_ylim(4, 19)
ax.set_xlabel('Mean ns-3 completion latency (s)', fontsize=8)
ax.set_ylabel('Deadline misses (of 30 tasks)', fontsize=8)
ax.tick_params(axis='both', labelsize=7.3, width=0.8, length=2.5)
ax.grid(linewidth=0.45, alpha=0.25)
ax.set_axisbelow(True)




ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
          frameon=False, fontsize=6.0, handlelength=1.7,
          columnspacing=0.7, handletextpad=0.35, borderaxespad=0.0)

fig.tight_layout(pad=0.35)
fig.savefig(OUTPUT_DIR / 'ns3_regime_latency_deadline.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'ns3_regime_latency_deadline.png', dpi=600, bbox_inches='tight')
