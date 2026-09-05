"""Merge Stage-5C result shards with strict duplicate and schema checks."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from harmonic_coop.registered_environment import require_registered_environment


def main():
    require_registered_environment("stage5c_merge_shards.py")
    ap=argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+', help='Shard directories or CSV files')
    ap.add_argument('--output-dir', default='stage5c_confirmatory_merged')
    args=ap.parse_args()
    files=[]
    for raw in args.inputs:
        p=Path(raw)
        if p.is_dir(): files.extend(sorted(p.glob('stage5c_*.csv')))
        elif p.is_file(): files.append(p)
        else: raise FileNotFoundError(p)
    if not files: raise RuntimeError('no CSV shards found')
    grouped={}
    for path in files:
        with path.open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                target=f"stage5c_{row['scale']}_payload_{str(float(row['payload_multiplier'])).replace('.', 'p')}.csv"
                k=(row['scale'],int(row['seed']),row['method'],float(row['payload_multiplier']),row['config_hash'],row['release_hash'])
                if k in grouped and grouped[k] != row:
                    raise RuntimeError(f'conflicting duplicate {k}')
                grouped[k]=row
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    buckets={}
    for row in grouped.values():
        name=f"stage5c_{row['scale']}_payload_{str(float(row['payload_multiplier'])).replace('.', 'p')}.csv"
        buckets.setdefault(name,[]).append(row)
    for name,rows in buckets.items():
        rows.sort(key=lambda r:(int(r['seed']),r['method']))
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(name,len(rows))

if __name__=='__main__': main()
