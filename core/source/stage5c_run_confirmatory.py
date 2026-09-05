"""Restartable Stage-5C Alibaba trace campaign for frozen HARMONIC-COOP v3.

Run in seed shards. Each completed row is flushed immediately, so interrupted
runs can resume without repeating finished experiments.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import traceback

from harmonic_coop import AlibabaTraceCatalog
from stage5c_configs import CONFIRMATORY_SEEDS, config_hash, release_hash
from stage5c_run_validation import run_one
from harmonic_coop.registered_environment import require_registered_environment

METHODS = ("particular", "harmonic")
SCALES = ("N30", "N60")
PAYLOAD_MULTIPLIERS = (1.0, 0.75, 1.25)
TIME_COMPRESSION = 21.0
MAX_WORKFLOWS = 333


def key(row: dict) -> tuple:
    return (
        row["scale"], str(row["seed"]), row["method"],
        str(row["payload_multiplier"]), row["config_hash"], row["release_hash"],
    )


def existing_rows(path: Path) -> tuple[set[tuple], list[str] | None]:
    if not path.exists():
        return set(), None
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [key(r) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate result keys in {path}")
    return set(keys), list(rows[0]) if rows else None


def main() -> None:
    require_registered_environment("stage5c_run_confirmatory.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="trace_data")
    ap.add_argument("--output-dir", default="stage5c_confirmatory")
    ap.add_argument("--scales", nargs="+", choices=SCALES, default=list(SCALES))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(CONFIRMATORY_SEEDS))
    ap.add_argument("--payload-multipliers", nargs="+", type=float, default=list(PAYLOAD_MULTIPLIERS))
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    illegal = sorted(set(args.seeds) - set(CONFIRMATORY_SEEDS))
    if illegal:
        raise ValueError(f"confirmatory seeds must be 300--329; got {illegal}")

    catalog = AlibabaTraceCatalog.load(args.trace_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for scale in args.scales:
        for payload in args.payload_multipliers:
            tag = str(payload).replace(".", "p")
            path = out / f"stage5c_{scale}_payload_{tag}.csv"
            done, fieldnames = existing_rows(path)
            for seed in args.seeds:
                for method in args.methods:

                    tentative = (scale, str(seed), method, str(float(payload)), config_hash(), release_hash())
                    if tentative in done:
                        continue
                    try:
                        row = run_one(
                            catalog, args.trace_dir, scale, seed, method,
                            TIME_COMPRESSION, MAX_WORKFLOWS, "contiguous",
                            payload_multiplier=float(payload),
                        )
                        row["status"] = "ok"
                        row["error"] = ""
                    except Exception as exc:
                        if args.fail_fast:
                            raise
                        traceback.print_exc()
                        row = {
                            "scale": scale, "seed": seed, "method": method,
                            "payload_multiplier": float(payload), "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "config_hash": "", "release_hash": "",
                        }

                    if fieldnames is None:
                        if row["status"] != "ok":
                            raise RuntimeError("first row failed; use --fail-fast to diagnose")
                        fieldnames = list(row)
                    for name in fieldnames:
                        row.setdefault(name, "")
                    row_key = key(row)
                    if row_key in done:
                        continue
                    write_header = not path.exists()
                    with path.open("a", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fieldnames)
                        if write_header:
                            w.writeheader()
                        w.writerow(row)
                    done.add(row_key)
                    print(
                        f"{scale} payload={payload:g} seed={seed} {method}: "
                        f"status={row['status']}, runtime={row.get('runtime_s', '')}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
