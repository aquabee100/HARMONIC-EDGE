from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "plot_search_closure.py",
    "plot_capacity_screening.py",
    "plot_registered_residuals.py",
    "plot_ns3_regimes.py",
    "plot_fit_reliability.py",
    "plot_ns3_summary.py",
    "plot_certified_budget.py",
]

for script in SCRIPTS:
    path = HERE / script
    print(f"[HARMONIC-EDGE] generating figures via {script}")
    subprocess.run([sys.executable, str(path)], check=True)

print("[HARMONIC-EDGE] figure generation complete")
