import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


methods = [
    'MET', 'MCT', 'Min-Min', 'Max-Min', 'COMG',
    'DATA-MSGA', 'M-DAG', 'MH-MT-PCO', 'TORS', 'SP-BP'
]

native = np.array([
    13.112531747449523,
    11.161007562046851,
    11.161007562046851,
    11.161007562046851,
    10.352388807295036,
    3.942526221096703,
    9.853630291207804,
    3.331006033999901,
    10.489388695046156,
    9.02688773830918,
], dtype=float)

registered = np.array([
    9.286343718454772e-15,
    1.0207725477439336e-14,
    8.833125080110211e-15,
    1.1051048619530315e-14,
    1.0344667229671727e-14,
    1.0344667229671727e-14,
    1.0235631997007675e-14,
    1.0235631997007675e-14,
    1.0344667229671727e-14,
    9.329220968462451e-15,
], dtype=float)

SORT_BY_NATIVE = False
SHOW_DECADES = True

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif',
                   'TeX Gyre Termes', 'STIXGeneral'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

methods = np.array(methods)
if SORT_BY_NATIVE:
    order = np.argsort(native)
else:
    order = np.arange(len(methods))[::-1]
methods, native, registered = methods[order], native[order], registered[order]
y = np.arange(len(methods))

blue = '#355C7D'
rust = '#C06C3E'

fig, ax = plt.subplots(figsize=(3.5, 3.05))


for yi, x_reg, x_native in zip(y, registered, native):
    ax.plot([x_reg, x_native], [yi, yi],
            color='0.55', linewidth=0.9, solid_capstyle='butt', zorder=2)

ax.scatter(native, y, s=26, marker='o', facecolor=blue,
           edgecolor='black', linewidth=0.5,
           label='Native graph-flow', zorder=3)
ax.scatter(registered, y, s=26, marker='s', facecolor=rust,
           edgecolor='black', linewidth=0.5,
           label='Registered-feasible', zorder=3)

ax.set_xscale('log')
ax.set_xlim(2e-16, 6e3 if SHOW_DECADES else 1e2)
ax.set_ylim(-0.75, len(methods) + 0.35)
ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=7.2)
ax.set_xlabel('Max registered-invariant residual', fontsize=8)
ax.tick_params(axis='x', labelsize=7, width=0.8, length=2.5)
ax.tick_params(axis='y', labelsize=7.2, width=0.8, length=2.5)


ax.xaxis.set_major_locator(plt.LogLocator(base=10, numticks=7))
ax.xaxis.set_minor_locator(plt.NullLocator())

ax.grid(axis='x', which='major', color='0.82', linewidth=0.45, alpha=0.7)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

if SHOW_DECADES:
    for yi, x_reg, x_native in zip(y, registered, native):
        ax.text(2.2e3, yi, f'{np.log10(x_native) - np.log10(x_reg):.1f}',
                ha='right', va='center', fontsize=6.2, color='0.35')
    ax.text(2.2e3, len(methods) - 0.30, 'Gap (decades)',
            ha='right', va='center', fontsize=6.2, color='0.35')

ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
          frameon=False, fontsize=6.8, handletextpad=0.4,
          columnspacing=0.9, borderaxespad=0.0)

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / 'native_registered_residual.pdf', bbox_inches='tight')
fig.savefig(OUTPUT_DIR / 'native_registered_residual.png', dpi=600,
            bbox_inches='tight')
