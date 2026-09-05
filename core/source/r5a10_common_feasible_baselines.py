"""R5-A10 common-feasible comparison against eight published method families.

Each published row preserves the registered placement/priority mechanism and
uses the same conservation, modeled workflow-signature, shared-capacity, and
harmonic routing response.  These are disclosed whole-task adaptations, not
bit-for-bit reproductions of the source systems.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,WorkflowConstrainedPublishedEngineR4A8,PUBLISHED_METHODS_R4A8,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5a8_final_policy_kwargs,FINAL_SOLVER_TOL,R5A8_TAIL_LATENCY_WEIGHT
from r5a10_metrics import base_realised_objective,total_tail_realised_objective
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment
SCALES=('N30','N60');METHODS=('harmonic_coop',)+PUBLISHED_METHODS_R4A8
ADJUST={'data_msga_sahni2019':2,'mhmt_pco_sahni2021':2}

def run_one(scale,seed,method):
 plant,hot=build_stage3_plant(scale,seed);tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed);H=harmonic_basis(plant.cx);kw=dict(engine_kwargs())
 if method=='harmonic_coop':
  kw.update(r5a8_final_policy_kwargs('harmonic',timeline_mode='wall_clock'))
  eng=DynamicHarmonicOffloadingEngine(plant,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,**kw)
 else:
  kw.update({'timeline_mode':'wall_clock','split_infeasible_batches':True,'invariant_edge_tol':1e-10,'final_solver_tol':FINAL_SOLVER_TOL,'tail_latency_weight':R5A8_TAIL_LATENCY_WEIGHT})
  eng=WorkflowConstrainedPublishedEngineR4A8(plant,published_mode=method,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=ADJUST.get(method,0),**kw)
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;m=summarise_dynamic_run(b,plant);ds=[d for x in b for d in x.decisions]
 return {'campaign':'r5a10_common_feasible_baselines','scale':scale,'seed':seed,'method':method,'adaptation_coordinate_passes':ADJUST.get(method,0),'n_tasks':m.n_tasks,'n_batches':m.n_batches,'beta_1':m.beta_1,
 'deadline_miss_rate':m.deadline_miss_rate,'p95_latency':m.p95_latency,'mean_latency':m.mean_latency,
 'execution_deadline_miss_rate':m.execution_deadline_miss_rate,'execution_p95_latency':m.execution_p95_latency,'execution_mean_latency':m.execution_mean_latency,
 'wall_deadline_miss_rate':m.wall_deadline_miss_rate,'wall_p95_latency':m.wall_p95_latency,'wall_mean_latency':m.wall_mean_latency,
 'mean_network_delay':m.mean_network_delay,'p95_network_delay':m.p95_network_delay,'total_routing_objective':m.total_routing_objective,'total_realised_objective':total_tail_realised_objective(b),'total_base_realised_objective':base_realised_objective(b),
 'mean_decision_time_ms':m.mean_decision_time_ms,'runtime_s':rt,'mean_routing_solves':float(np.mean([x.n_routing_solves for x in b])) if b else 0.0,
 'split_batches':int(sum(x.split_depth>0 for x in b)),'max_split_depth':max((x.split_depth for x in b),default=0),'invariant_pruned_candidates':int(sum(x.invariant_pruned_candidates for x in b)),
 'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,'max_capacity_violation':max((x.capacity_violation for x in b),default=0.0),'max_equality_violation':max((x.equality_violation for x in b),default=0.0),'max_workflow_violation':max((d.workflow_violation for d in ds),default=0.0)}

def main():
 require_registered_environment("r5a10_common_feasible_baselines.py")
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int,default=list(range(4200,4230)));ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES));args=ap.parse_args()
 p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
 with p.open('w',newline='',encoding='utf-8') as f:
  for scale in args.scales:
   for seed in args.seeds:
    for method in METHODS:
     r=run_one(scale,seed,method)
     if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
     writer.writerow(r);f.flush();print(scale,seed,method,f"score={r['total_realised_objective']:.3f}",f"ms={r['mean_decision_time_ms']:.2f}",flush=True)
if __name__=='__main__':main()
