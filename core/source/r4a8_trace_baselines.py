from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
from harmonic_coop import AlibabaTraceCatalog, harmonic_basis, summarise_dynamic_run, PublishedBaselinePolicyMixin
from harmonic_coop.alibaba_trace import TraceAwareDynamicEngine
from stage3_configs import build_stage3_plant,engine_kwargs
from stage5c_configs import replay_config,MAX_BATCH_SPAN_S
from stage5d_swat_adapter import SWaTTraceCatalog,BoundedBatchDynamicEngine
from harmonic_coop.registered_environment import require_registered_environment

METHODS=("data_msga_sahni2019","mhmt_pco_sahni2021","cec_zhang2022","spbp_zhao2025")
SCALES=("N30","N60")
class TracePublishedEngine(PublishedBaselinePolicyMixin,TraceAwareDynamicEngine): pass
class SWaTPublishedEngine(PublishedBaselinePolicyMixin,BoundedBatchDynamicEngine): pass

def metrics_row(campaign,scale,seed,method,batches,plant,runtime):
 m=summarise_dynamic_run(batches,plant);ds=[d for b in batches for d in b.decisions]
 return {"campaign":campaign,"scale":scale,"seed":seed,"method":method,"n_tasks":m.n_tasks,"n_batches":m.n_batches,"beta_1":m.beta_1,
  "deadline_miss_rate":m.deadline_miss_rate,"p95_latency":m.p95_latency,"mean_latency":m.mean_latency,"mean_network_delay":m.mean_network_delay,
  "p95_network_delay":m.p95_network_delay,"total_routing_objective":m.total_routing_objective,"total_realised_objective":float(sum(b.realised_objective for b in batches)),
  "mean_decision_time_ms":m.mean_decision_time_ms,"runtime_s":runtime,"capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,
  "max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),"max_equality_violation":max((b.equality_violation for b in batches),default=0.0),
  "max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0)}

def run_alibaba(cat,scale,seed,method):
 plant,_=build_stage3_plant(scale,seed);cfg=replay_config(time_compression=21.0,max_workflows=333,selection_mode="contiguous",payload_multiplier=1.0)
 tasks=cat.make_tasks(plant,cfg);bg=cat.background_assignment(plant,seed);H=harmonic_basis(plant.cx)
 eng=TracePublishedEngine(plant,published_mode=method,solver_mode="particular",rng_seed=seed,precomputed_harmonic=H,trace_background=bg,time_compression=cfg.time_compression,min_headroom=cfg.min_headroom,max_batch_span_s=MAX_BATCH_SPAN_S,adaptation_coordinate_passes=0,**engine_kwargs())
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;return metrics_row('alibaba_published_baselines',scale,seed,method,b,plant,rt)

def run_swat(cat,scale,seed,method):
 plant,_=build_stage3_plant(scale,seed);tasks,metadata,face_counts=cat.make_tasks(plant,demand_scale=1.0,include_windows=None);H=harmonic_basis(plant.cx)
 eng=SWaTPublishedEngine(plant,published_mode=method,solver_mode="particular",rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=0,**engine_kwargs())
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;return metrics_row('swat_published_baselines',scale,seed,method,b,plant,rt)

def main():
 require_registered_environment("r4a8_trace_baselines.py")
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['alibaba','swat'],required=True);ap.add_argument('--trace-dir',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int);ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES));args=ap.parse_args()
 seeds=args.seeds if args.seeds is not None else (list(range(300,330)) if args.dataset=='alibaba' else list(range(700,730)))
 cat=AlibabaTraceCatalog.load(args.trace_dir) if args.dataset=='alibaba' else SWaTTraceCatalog.load(args.trace_dir)
 rows=[];p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
 for scale in args.scales:
  for seed in seeds:
   for method in METHODS:
    r=run_alibaba(cat,scale,seed,method) if args.dataset=='alibaba' else run_swat(cat,scale,seed,method);rows.append(r)
    with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(args.dataset,scale,seed,method,flush=True)
if __name__=='__main__':main()
