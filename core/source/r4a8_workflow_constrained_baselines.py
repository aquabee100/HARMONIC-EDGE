from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
from harmonic_coop import WorkflowConstrainedPublishedEngineR4A8,PUBLISHED_METHODS_R4A8,harmonic_basis,summarise_dynamic_run
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment
SCALES=('N30','N60')

def run_one(scale,seed,method):
 plant,hot=build_stage3_plant(scale,seed);tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed);H=harmonic_basis(plant.cx)
 eng=WorkflowConstrainedPublishedEngineR4A8(plant,published_mode=method,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=0,**engine_kwargs())
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;m=summarise_dynamic_run(b,plant);ds=[d for x in b for d in x.decisions]
 return {'campaign':'workflow_constrained_published_baselines','scale':scale,'seed':seed,'method':method,'n_tasks':m.n_tasks,'n_batches':m.n_batches,'beta_1':m.beta_1,
 'deadline_miss_rate':m.deadline_miss_rate,'p95_latency':m.p95_latency,'mean_latency':m.mean_latency,'mean_network_delay':m.mean_network_delay,'p95_network_delay':m.p95_network_delay,
 'total_routing_objective':m.total_routing_objective,'total_realised_objective':float(sum(x.realised_objective for x in b)),'mean_decision_time_ms':m.mean_decision_time_ms,'runtime_s':rt,
 'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,'max_capacity_violation':max((x.capacity_violation for x in b),default=0.0),
 'max_equality_violation':max((x.equality_violation for x in b),default=0.0),'max_workflow_violation':max((d.workflow_violation for d in ds),default=0.0)}

def main():
 require_registered_environment("r4a8_workflow_constrained_baselines.py")
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--scale',choices=SCALES,required=True);ap.add_argument('--seeds',nargs='+',type=int,default=list(range(30)));args=ap.parse_args()
 p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
 with p.open('w',newline='',encoding='utf-8') as f:
  for seed in args.seeds:
   for method in PUBLISHED_METHODS_R4A8:
    r=run_one(args.scale,seed,method)
    if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
    writer.writerow(r);f.flush();print(args.scale,seed,method,flush=True)
if __name__=='__main__':main()
