"""30-seed fixed-N topology control for frozen HARMONIC-COOP v3."""
from pathlib import Path
import argparse,csv,hashlib,json
from topology_controls import run_one,FIELDS
from harmonic_coop.registered_environment import require_registered_environment

BETAS=(0,5,10,15)
METHODS=('particular','harmonic')
SEEDS=tuple(range(30))

def cfg_hash():
    return hashlib.sha256(json.dumps({'scale':'N30','betas':BETAS,'methods':METHODS,'seeds':SEEDS,'load':1.0,'nested_faces':True},sort_keys=True).encode()).hexdigest()[:16]

def rel_hash(root):
    h=hashlib.sha256()
    for p in sorted((root/'harmonic_coop').glob('*.py'))+[root/'topology_controls.py',root/'topology_controls_n30_30seed.py']:
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()[:16]

def main():
    require_registered_environment("topology_controls_n30_30seed.py")
    ap=argparse.ArgumentParser();ap.add_argument('--beta',type=int,required=True);args=ap.parse_args()
    if args.beta not in BETAS: raise ValueError(args.beta)
    root=Path(__file__).resolve().parent
    outdir=root/'topology_control_results';outdir.mkdir(exist_ok=True)
    out=outdir/f'fixedN_N30_beta{args.beta}_30seeds.csv'
    rows=[]
    for method in METHODS:
        for seed in SEEDS:
            r=run_one((str(root),'N30',args.beta,'operational',method,seed))
            r['config_hash']=cfg_hash();r['release_hash']=rel_hash(root)
            rows.append({k:r[k] for k in FIELDS})
            with out.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
            print(args.beta,method,seed,len(rows),flush=True)
    print(out)
if __name__=='__main__':main()
