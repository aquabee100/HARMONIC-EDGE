from __future__ import annotations
import argparse,csv
from pathlib import Path
from harmonic_coop import AlibabaTraceCatalog
from stage5c_run_validation import run_one
from harmonic_coop.registered_environment import require_registered_environment
SCALES=("N30","N60"); METHODS=("particular","harmonic"); SEEDS=tuple(range(300,330))

def main():
 require_registered_environment("r4a6_alibaba_run.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--trace-dir',default='data/alibaba'); ap.add_argument('--output',required=True); ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES)); ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); ap.add_argument('--append',action='store_true'); args=ap.parse_args()
 cat=AlibabaTraceCatalog.load(args.trace_dir); p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); mode='a' if args.append else 'w'; header=not(args.append and p.exists())
 with p.open(mode,newline='',encoding='utf-8') as f:
  writer=None
  for scale in args.scales:
   for seed in args.seeds:
    for method in METHODS:
     r=run_one(cat,args.trace_dir,scale,seed,method,21.0,333,'contiguous',1.0)
     if writer is None:
      writer=csv.DictWriter(f,fieldnames=list(r));
      if header: writer.writeheader()
     writer.writerow(r); f.flush(); print(scale,seed,method,r['runtime_s'],flush=True)
if __name__=='__main__': main()
