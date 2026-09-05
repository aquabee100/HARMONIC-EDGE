from __future__ import annotations
import argparse, json
from pathlib import Path
from r6_e2_objective_weights import run_one

ap = argparse.ArgumentParser()
ap.add_argument('--scale', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--profile', required=True)
ap.add_argument('--method', required=True)
ap.add_argument('--output', required=True)
a = ap.parse_args()
row = run_one(a.scale, a.seed, a.profile, a.method)
p = Path(a.output)
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(row, sort_keys=True))
print(f"{a.scale} {a.seed} {a.profile} {a.method} J={row['profile_objective']:.6f}", flush=True)
