"""Restartable untouched Stage 5D SWaT confirmatory campaign."""
from __future__ import annotations
import argparse, csv, traceback
from pathlib import Path

from stage5d_configs import CONFIRMATORY_SEEDS, METHODS, SCALES, load_frozen
from stage5d_isolated import run_isolated
from stage5d_swat_adapter import SWaTTraceCatalog
from harmonic_coop.registered_environment import require_registered_environment


def read_done(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    keys = [(r["scale"], int(r["seed"]), r["method"], r["config_hash"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate keys in {path}")
    return set(keys)


def append(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(row)


def append_many(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            w.writeheader()
        w.writerows(rows)


def main():
    require_registered_environment("stage5d_run_confirmatory.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="trace_data")
    ap.add_argument("--frozen-config", default="stage5d_validation/stage5d_frozen_config.json")
    ap.add_argument("--output-dir", default="stage5d_confirmatory")
    ap.add_argument("--scales", nargs="+", choices=SCALES, default=list(SCALES))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(CONFIRMATORY_SEEDS))
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()
    illegal = sorted(set(args.seeds)-set(CONFIRMATORY_SEEDS))
    if illegal:
        raise ValueError(f"confirmatory seeds must be 700--729; got {illegal}")

    cfg = load_frozen(args.frozen_config)
    catalog = SWaTTraceCatalog.load(args.trace_dir)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    for scale in args.scales:
        summary_path = out / f"stage5d_{scale}.csv"
        strata_path = out / f"stage5d_{scale}_strata.csv"
        priority_path = out / f"stage5d_{scale}_priority.csv"
        done = read_done(summary_path)
        for seed in args.seeds:
            for method in args.methods:
                k=(scale,int(seed),method,cfg.config_hash())
                if k in done:
                    continue
                try:
                    row, strata_rows, priority_rows = run_isolated(
                        args.trace_dir, scale, seed, method, cfg.selected_demand_scale,
                        cfg.config_hash(), out / "_isolated_tmp",
                    )
                    row["status"]="ok"; row["error"]=""
                except Exception as exc:
                    if args.fail_fast:
                        raise
                    traceback.print_exc()
                    error_row={
                        "scale":scale,"seed":seed,"method":method,
                        "demand_scale":cfg.selected_demand_scale,
                        "config_hash":cfg.config_hash(),
                        "error":f"{type(exc).__name__}: {exc}",
                    }
                    append(out / "stage5d_errors.csv", error_row)
                    print(f"{scale} seed={seed} {method}: status=error",flush=True)
                    continue
                row["status"]="ok"; row["error"]=""
                append(summary_path,row)
                append_many(strata_path,strata_rows)
                append_many(priority_path,priority_rows)
                done.add(k)
                print(f"{scale} seed={seed} {method}: status=ok, runtime={row.get('runtime_s','')}",flush=True)

if __name__ == "__main__":
    main()
