import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY = ROOT / "core/reference_outputs/exact_search/r7_eval_e3_summary.csv"
EQUAL_BUDGET = ROOT / "core/reference_outputs/exact_search/r7_equal_budget_hc_30s.csv"

with SUMMARY.open(newline="", encoding="utf-8") as handle:
    summary_rows = {int(row["K"]): row for row in csv.DictReader(handle)}

with EQUAL_BUDGET.open(newline="", encoding="utf-8") as handle:
    equal_rows = list(csv.DictReader(handle))

k_values = [4, 5, 6]
k_labels = [f"$K={k}$" for k in k_values]
harmonic_edge_pct = [
    100 * int(summary_rows[k]["hcoop_closed"]) / int(summary_rows[k]["instances"])
    for k in k_values
]
generic_bb_pct = [
    100 * int(summary_rows[k]["generic_closed"]) / int(summary_rows[k]["instances"])
    for k in k_values
]

harmonic_edge_time = [float(summary_rows[4]["hcoop_median_time_s"])]
for k in [5, 6]:
    values = [
        float(row["wall_time_s"])
        for row in equal_rows
        if int(row["K"]) == k
    ]
    harmonic_edge_time.append(statistics.median(values))

generic_bb_time = [
    float(summary_rows[k]["generic_median_time_s"])
    for k in k_values
]

x = np.arange(len(k_labels))
width = 0.34

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif",
                   "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(3.5, 2.4))

bars1 = ax.bar(
    x - width / 2,
    harmonic_edge_pct,
    width,
    label="HARMONIC-EDGE",
    color="#355C7D",
    edgecolor="black",
    linewidth=0.6,
)
bars2 = ax.bar(
    x + width / 2,
    generic_bb_pct,
    width,
    label="Generic exact B&B",
    color="#C06C3E",
    edgecolor="black",
    linewidth=0.6,
    hatch="///",
)

ax.set_ylabel("Proven optimum (%)", fontsize=8)
ax.set_xlabel("Tasks per batch", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(k_labels, fontsize=8)
ax.set_ylim(0, 112)
ax.set_yticks(np.arange(0, 101, 20))
ax.tick_params(axis="both", labelsize=8, length=2.5, width=0.8)
ax.grid(axis="y", linestyle="-", linewidth=0.4, alpha=0.35)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)

def annotate(bars, times, color):
    for bar, value in zip(bars, times):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2.0,
            f"{value:.2f}s",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=color,
        )

annotate(bars1, harmonic_edge_time, "#355C7D")
annotate(bars2, generic_bb_time, "#C06C3E")

for bar, pct in zip(bars2, generic_bb_pct):
    if pct == 0:
        center = bar.get_x() + bar.get_width() / 2
        ax.plot(
            [bar.get_x(), bar.get_x() + bar.get_width()],
            [0, 0],
            color="#C06C3E",
            linewidth=1.6,
            solid_capstyle="butt",
            zorder=3,
            clip_on=False,
        )
        ax.text(
            center,
            8.0,
            "0%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#C06C3E",
        )

ax.legend(
    fontsize=7,
    frameon=False,
    ncol=2,
    handlelength=1.6,
    columnspacing=1.2,
    handletextpad=0.5,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
    borderaxespad=0.0,
)

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_DIR / "search_closure.pdf", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / "search_closure.png", dpi=600, bbox_inches="tight")
