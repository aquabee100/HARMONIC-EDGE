from __future__ import annotations
import argparse,csv
from pathlib import Path
from stage5d_swat_adapter import SWaTTraceCatalog
from stage5d_run_common import run_one
from harmonic_coop.registered_environment import require_registered_environment
SCALES=("N30","N60"); METHODS=("particular","harmonic"); SEEDS=tuple(range(700,730))

def append(path,rows,do_append):
 if not rows:return
 path.parent.mkdir(parents=True,exist_ok=True); mode='a' if do_append else 'w'; header=not(do_append and path.exists())
 with path.open(mode,newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));
  if header:w.writeheader()
  w.writerows(rows)

def main():
 require_registered_environment("r4a6_swat_run.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--trace-dir',default='data/swat'); ap.add_argument('--output-dir',required=True); ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES)); ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); ap.add_argument('--append',action='store_true'); args=ap.parse_args()
 cat=SWaTTraceCatalog.load(args.trace_dir); summaries=[]; strata=[]; priority=[]
 for scale in args.scales:
  for seed in args.seeds:
   for method in METHODS:
    s,st,pr=run_one(cat,scale,seed,method,1.0,'r4a6-final-pairwise',None); summaries.append(s); strata.extend(st); priority.extend(pr); print(scale,seed,method,s['runtime_s'],flush=True)
 out=Path(args.output_dir); append(out/'r4a6_swat_summary.csv',summaries,args.append); append(out/'r4a6_swat_strata.csv',strata,args.append); append(out/'r4a6_swat_priority.csv',priority,args.append)
if __name__=='__main__': main()
