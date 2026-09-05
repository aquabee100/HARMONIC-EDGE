"""Execute exactly one Stage 5D run in a fresh Python process."""
from __future__ import annotations
import argparse, json
from pathlib import Path

from stage5d_run_common import run_one
from stage5d_swat_adapter import SWaTTraceCatalog
from harmonic_coop.registered_environment import require_registered_environment


def main():
    require_registered_environment("stage5d_single_run.py")
    ap=argparse.ArgumentParser()
    ap.add_argument('--trace-dir',required=True)
    ap.add_argument('--scale',required=True,choices=('N30','N60'))
    ap.add_argument('--seed',required=True,type=int)
    ap.add_argument('--method',required=True,choices=('particular','harmonic'))
    ap.add_argument('--demand-scale',required=True,type=float)
    ap.add_argument('--config-hash',required=True)
    ap.add_argument('--output-json',required=True)
    args=ap.parse_args()
    catalog=SWaTTraceCatalog.load(args.trace_dir)
    summary,strata,priority=run_one(
        catalog,args.scale,args.seed,args.method,args.demand_scale,
        config_hash=args.config_hash,include_windows=None,
    )
    Path(args.output_json).write_text(
        json.dumps({'summary':summary,'strata':strata,'priority':priority},allow_nan=True),
        encoding='utf-8',
    )

if __name__=='__main__': main()
