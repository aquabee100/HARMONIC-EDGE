from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5a8_final_policy_kwargs
from r5a10_metrics import base_realised_objective,total_tail_realised_objective
from stage3_configs import build_stage3_plant,engine_kwargs
from r5a7_external_adapter import ExternalWindowCatalog,BoundedBatchDynamicEngine
from harmonic_coop.registered_environment import require_registered_environment
METHODS=('particular','harmonic');SCALES=('N30','N60')

def run_one(cat,scale,seed,method):
 plant,_=build_stage3_plant(scale,seed)
 tasks,meta=cat.make_tasks(plant,demand_scale=1.0)
 H=harmonic_basis(plant.cx);kw=dict(engine_kwargs());kw.update(r5a8_final_policy_kwargs(method,timeline_mode='wall_clock'))
 eng=BoundedBatchDynamicEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,max_batch_span_s=1.0,**kw)
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;m=summarise_dynamic_run(b,plant);ds=[d for x in b for d in x.decisions]
 strata={s:sum(1 for x in meta.values() if x.stratum==s) for s in sorted({x.stratum for x in meta.values()})}
 return {'campaign':f'r5a10_{cat.dataset}','dataset':cat.dataset,'scale':scale,'seed':seed,'method':method,'n_tasks':m.n_tasks,'n_batches':m.n_batches,'beta_1':m.beta_1,'strata':str(strata),
 'deadline_miss_rate':m.deadline_miss_rate,'p95_latency':m.p95_latency,'mean_latency':m.mean_latency,
 'execution_deadline_miss_rate':m.execution_deadline_miss_rate,'execution_p95_latency':m.execution_p95_latency,'execution_mean_latency':m.execution_mean_latency,
 'wall_deadline_miss_rate':m.wall_deadline_miss_rate,'wall_p95_latency':m.wall_p95_latency,'wall_mean_latency':m.wall_mean_latency,
 'mean_network_delay':m.mean_network_delay,'p95_network_delay':m.p95_network_delay,'total_routing_objective':m.total_routing_objective,'total_realised_objective':total_tail_realised_objective(b),'total_base_realised_objective':base_realised_objective(b),
 'mean_decision_time_ms':m.mean_decision_time_ms,'runtime_s':rt,'mean_shortlist_size':float(np.mean([x.screen_shortlist_size for x in b])) if b else 0.0,'fraction_shortlist3':float(np.mean([x.screen_shortlist_size==3 for x in b])) if b else 0.0,
 'split_batches':int(sum(x.split_depth>0 for x in b)),'max_split_depth':max((x.split_depth for x in b),default=0),'invariant_pruned_candidates':int(sum(x.invariant_pruned_candidates for x in b)),
 'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,'max_capacity_violation':max((x.capacity_violation for x in b),default=0.0),'max_equality_violation':max((x.equality_violation for x in b),default=0.0),'max_workflow_violation':max((d.workflow_violation for d in ds),default=0.0)}

def main():
 require_registered_environment("r5a10_external_run.py")
 ap=argparse.ArgumentParser();ap.add_argument('--trace-dir',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int,required=True);ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES));args=ap.parse_args()
 cat=ExternalWindowCatalog.load(args.trace_dir);p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
 with p.open('w',newline='',encoding='utf-8') as f:
  for scale in args.scales:
   for seed in args.seeds:
    for method in METHODS:
     r=run_one(cat,scale,seed,method)
     if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
     writer.writerow(r);f.flush();print(cat.dataset,scale,seed,method,f"p95={r['wall_p95_latency']:.4f}",flush=True)
if __name__=='__main__':main()
