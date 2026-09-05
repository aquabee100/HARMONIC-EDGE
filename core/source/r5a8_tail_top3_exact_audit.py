from __future__ import annotations
import argparse,csv,itertools,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from r5a1_screening_candidate_audit import AuditSpec,REGIMES,build_instance,make_engine,safe_eval
from harmonic_coop.registered_environment import require_registered_environment
TAIL_WEIGHT=0.5

def one(job):
    regime,seed=job
    plant,tasks,kwargs,ls,ss=build_instance(AuditSpec(),seed,regime)
    eng=make_engine(plant,kwargs,ls,ss,candidate_pool=None);eng.tail_latency_weight=TAIL_WEIGHT
    rec=[]
    for placement in itertools.product(plant.servers,repeat=len(tasks)):
        placement=tuple(map(int,placement))
        p=safe_eval(eng,tasks,placement,'particular')
        screen=p if p.feasible else safe_eval(eng,tasks,placement,'feasibility_projection')
        h=safe_eval(eng,tasks,placement,'harmonic')
        if screen.feasible and h.feasible:
            rec.append((float(screen.objective),float(h.objective),placement,float(h.routing.capacity_violation),float(h.routing.equality_violation)))
    byscreen=sorted(rec,key=lambda x:(x[0],x[2]));exact=min(rec,key=lambda x:(x[1],x[2]));top3=min(byscreen[:3],key=lambda x:(x[1],x[2]))
    rank=next(i+1 for i,x in enumerate(byscreen) if x[2]==exact[2]);den=max(abs(exact[1]),1e-12)
    return {'regime':regime,'seed':seed,'n_feasible':len(rec),'exact_placement':';'.join(map(str,exact[2])),'exact_objective':exact[1],
            'exact_screen_rank':rank,'exact_screen_gap_pct':100*(exact[0]-byscreen[0][0])/max(abs(byscreen[0][0]),1e-12),
            'top3_placement':';'.join(map(str,top3[2])),'top3_hit':int(top3[2]==exact[2]),'top3_gap_pct':100*(top3[1]-exact[1])/den,
            'capacity_violation':top3[3],'equality_violation':top3[4]}

def main():
    require_registered_environment("r5a8_tail_top3_exact_audit.py")
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='results/r5a8');ap.add_argument('--seed-start',type=int,default=2530);ap.add_argument('--n-seeds',type=int,default=20);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    jobs=[(r,s) for r in REGIMES for s in range(args.seed_start,args.seed_start+args.n_seeds)]
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fs={ex.submit(one,j):j for j in jobs}
        for f in as_completed(fs):
            r=f.result();rows.append(r);print('TOP3',r['regime'],r['seed'],r['exact_screen_rank'],r['top3_hit'],flush=True)
    rows.sort(key=lambda x:(x['regime'],x['seed']))
    p=out/'r5a8_tail_top3_exact_audit.csv'
    with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={reg:{'n':len([x for x in rows if x['regime']==reg]),'hits':sum(x['top3_hit'] for x in rows if x['regime']==reg),'max_rank':max(x['exact_screen_rank'] for x in rows if x['regime']==reg),'max_gap_pct':max(x['top3_gap_pct'] for x in rows if x['regime']==reg)} for reg in REGIMES}
    (out/'r5a8_tail_top3_exact_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
if __name__=='__main__':main()
