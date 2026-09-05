from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5_final_policy_kwargs,R5_HARMONIC_SHORTLIST_SIZE
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

def run_one(scale,seed,method):
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed)
    kw=dict(engine_kwargs()); kw.update(r5_final_policy_kwargs(method,timeline_mode='wall_clock'))
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=harmonic_basis(plant.cx),**kw)
    batches=eng.run(tasks); m=summarise_dynamic_run(batches,plant)
    return {
      'scale':scale,'seed':seed,'method':method,'shortlist':R5_HARMONIC_SHORTLIST_SIZE if method=='harmonic' else 1,
      'wall_miss':m.wall_deadline_miss_rate,'wall_p95':m.wall_p95_latency,'wall_mean':m.wall_mean_latency,
      'execution_miss':m.execution_deadline_miss_rate,'execution_p95':m.execution_p95_latency,'execution_mean':m.execution_mean_latency,
      'network_delay':m.mean_network_delay,'score':float(sum(b.realised_objective for b in batches)),
      'decision_ms':m.mean_decision_time_ms,'routing_ms':m.mean_routing_solve_time_ms,'nonrouting_ms':m.mean_nonrouting_decision_time_ms,
      'mean_routing_solves':float(np.mean([b.n_routing_solves for b in batches])),
      'mean_shortlist_size':float(np.mean([b.screen_shortlist_size for b in batches])),
      'fraction_shortlist3':float(np.mean([b.screen_shortlist_size==3 for b in batches])),
      'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,
      'placement_signature':json.dumps([list(map(int,b.placement)) for b in batches],separators=(',',':')),
    }

def main():
 require_registered_environment("r5a4_wallclock.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--output-dir',default='results/r5a4'); ap.add_argument('--scale',required=True); ap.add_argument('--seed-start',type=int,default=860); ap.add_argument('--n-seeds',type=int,default=30); args=ap.parse_args()
 out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
 for seed in range(args.seed_start,args.seed_start+args.n_seeds):
  for method in ('particular','harmonic'):
   r=run_one(args.scale,seed,method); rows.append(r); print(args.scale,seed,method,r['decision_ms'],flush=True)
 path=out/f'wallclock_adaptive_{args.scale}.csv'
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
