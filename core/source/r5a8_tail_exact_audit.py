from __future__ import annotations
import argparse,csv,itertools,json
from pathlib import Path
import numpy as np
from r5a1_screening_candidate_audit import AuditSpec,REGIMES,build_instance,make_engine,safe_eval
from harmonic_coop.final_policy import r5_final_policy_kwargs,R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP,R5_ADAPTIVE_SHORTLIST_MIN_SIZE,R5_HARMONIC_SHORTLIST_SIZE
from harmonic_coop.registered_environment import require_registered_environment

def select(records,mode):
    rr=sorted(records,key=lambda r:(r['screen'],r['placement']))
    if mode=='top2': cand=rr[:2]
    elif mode=='top3': cand=rr[:3]
    elif mode=='adaptive':
        best=rr[0]['screen']; den=max(abs(best),1e-12)
        cand=rr[:R5_ADAPTIVE_SHORTLIST_MIN_SIZE]
        for r in rr[R5_ADAPTIVE_SHORTLIST_MIN_SIZE:R5_HARMONIC_SHORTLIST_SIZE]:
            if (r['screen']-best)/den <= R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP+1e-15: cand.append(r)
            else: break
    else: raise ValueError(mode)
    return min(cand,key=lambda r:(r['harmonic'],r['placement'])),len(cand)

TAIL_WEIGHT=0.5

def main():
 require_registered_environment("r5a8_tail_exact_audit.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--output-dir',default='results/r5a8'); ap.add_argument('--seed-start',type=int,default=2530); ap.add_argument('--n-seeds',type=int,default=20); ap.add_argument('--regimes',default=','.join(REGIMES.keys())); args=ap.parse_args()
 selected=tuple(x.strip() for x in args.regimes.split(',') if x.strip()); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
 for regime in selected:
  for seed in range(args.seed_start,args.seed_start+args.n_seeds):
   plant,tasks,kwargs,ls,ss=build_instance(AuditSpec(),seed,regime); eng=make_engine(plant,kwargs,ls,ss,candidate_pool=None); eng.tail_latency_weight=TAIL_WEIGHT; rec=[]
   for placement in itertools.product(plant.servers,repeat=len(tasks)):
    placement=tuple(map(int,placement)); p=safe_eval(eng,tasks,placement,'particular'); screen=p if p.feasible else safe_eval(eng,tasks,placement,'feasibility_projection'); h=safe_eval(eng,tasks,placement,'harmonic')
    if screen.feasible and h.feasible: rec.append({'placement':placement,'screen':float(screen.objective),'harmonic':float(h.objective),'cap':float(h.routing.capacity_violation),'eq':float(h.routing.equality_violation)})
   exact=min(rec,key=lambda r:(r['harmonic'],r['placement'])); ordered=sorted(rec,key=lambda r:(r['screen'],r['placement'])); rank=next(i+1 for i,r in enumerate(ordered) if r['placement']==exact['placement']); bestscreen=ordered[0]['screen']; exactsgap=(exact['screen']-bestscreen)/max(abs(bestscreen),1e-12)
   selections={}; sizes={}
   for mode in ('top2','top3','adaptive'): selections[mode],sizes[mode]=select(rec,mode)

   actual=make_engine(plant,kwargs,ls,ss,candidate_pool=None); actual.tail_latency_weight=TAIL_WEIGHT
   for k,v in r5_final_policy_kwargs('harmonic').items(): setattr(actual,k,v)
   batch=actual.decide_batch(tasks)
   denom=max(abs(exact['harmonic']),1e-12)
   row={'regime':regime,'seed':seed,'exact_placement':';'.join(map(str,exact['placement'])),'exact_objective':exact['harmonic'],'exact_screen_rank':rank,'exact_screen_relative_gap':exactsgap,
        'top2_hit':int(selections['top2']['placement']==exact['placement']),'top2_gap':(selections['top2']['harmonic']-exact['harmonic'])/denom,
        'top3_hit':int(selections['top3']['placement']==exact['placement']),'top3_gap':(selections['top3']['harmonic']-exact['harmonic'])/denom,
        'adaptive_size':sizes['adaptive'],'adaptive_hit':int(selections['adaptive']['placement']==exact['placement']),'adaptive_gap':(selections['adaptive']['harmonic']-exact['harmonic'])/denom,
        'actual_placement':';'.join(map(str,batch.placement)),'actual_matches_adaptive':int(batch.placement==selections['adaptive']['placement']),'actual_shortlist_size':batch.screen_shortlist_size,
        'actual_capacity_violation':batch.capacity_violation,'actual_equality_violation':batch.equality_violation}
   rows.append(row); print('ADAPT',regime,seed,rank,sizes['adaptive'],row['adaptive_hit'],flush=True)
 suffix=f'_{args.seed_start}_'+'-'.join(selected)
 with (out/f'adaptive_shortlist_audit{suffix}.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 summary={reg:{'n':len([r for r in rows if r['regime']==reg]),'adaptive_hit_rate':float(np.mean([r['adaptive_hit'] for r in rows if r['regime']==reg])),'top2_hit_rate':float(np.mean([r['top2_hit'] for r in rows if r['regime']==reg])),'mean_adaptive_size':float(np.mean([r['adaptive_size'] for r in rows if r['regime']==reg])),'max_exact_rank':int(max(r['exact_screen_rank'] for r in rows if r['regime']==reg)),'max_adaptive_gap':float(max(r['adaptive_gap'] for r in rows if r['regime']==reg))} for reg in selected}
 (out/f'adaptive_shortlist_summary{suffix}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
if __name__=='__main__': main()
