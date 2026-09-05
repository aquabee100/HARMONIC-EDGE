from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

root = Path(__file__).resolve().parent
analysis = json.loads((root / 'results/r4a3_face_controls/r4a3_analysis.json').read_text())
betas = np.array([0,5,10,15], float)
metrics = [
    ('execution_p95_latency', 'p95 latency'),
    ('execution_mean_network_delay', 'mean network delay'),
]
fig, ax = plt.subplots(figsize=(3.45,2.35))
for metric, label in metrics:
    means = np.array([analysis['betti_ladder'][str(int(b))][metric]['mean'] for b in betas])
    cis = np.array([analysis['betti_ladder'][str(int(b))][metric]['ci95'] for b in betas])
    yerr = np.vstack([means-cis[:,0], cis[:,1]-means])
    ax.errorbar(betas, means, yerr=yerr, marker='o', capsize=3, label=label)
ax.axhline(0.0, linewidth=0.8)
ax.set_xlabel(r'First Betti number $\beta_1$')
ax.set_ylabel('Paired change relative to particular (%)')
ax.set_xticks(betas)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
out = root.parent / 'manuscript' / 'figures' / 'topology_necessity.pdf'
fig.savefig(out, bbox_inches='tight')
print(out)
