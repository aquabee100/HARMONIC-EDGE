from __future__ import annotations

import argparse
from pathlib import Path
import json

from harmonic_testbed import load_manifest, build_measured_plant, load_tasks
from harmonic_testbed.controller import run_certified_controller


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r7-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--links", required=True)
    ap.add_argument("--servers", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--budget-s", type=float, default=None)
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    plant = build_measured_plant(
        manifest, args.links, args.servers, r7_root=args.r7_root
    )
    tasks = load_tasks(args.tasks, r7_root=args.r7_root)
    batches, task_pred, metrics = run_certified_controller(
        plant, tasks,
        r7_root=args.r7_root,
        batch_size=args.batch_size,
        refinement_budget_s=args.budget_s,
    )

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    batches.to_csv(out / "batch_decisions.csv", index=False)
    task_pred.to_csv(out / "task_predictions.csv", index=False)
    (out / "run_metrics.json").write_text(
        json.dumps(metrics.__dict__, indent=2), encoding="utf-8"
    )
    print(out)


if __name__ == "__main__":
    main()
