from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import CellComplex,Plant,Task,DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5a8_final_policy_kwargs
from r5a11_metrics import base_realised_objective,total_tail_realised_objective
from stage3_configs import engine_kwargs,LINK_CAPACITY_SCALE,COMPUTE_LOAD_SCALE,DATA_VOLUME_SCALE,DEADLINE_FACTOR,HORIZON
from harmonic_coop.registered_environment import require_registered_environment

SPECS={'N30':(5,6,6,5),'N60':(6,10,10,8),'N100':(10,10,12,8),'N144':(12,12,12,10)}

def grid(rows,cols):
 nid=lambda r,c:r*cols+c
 edges=[];cells=[]
 for r in range(rows):
  for c in range(cols):
   if c+1<cols:edges.append((nid(r,c),nid(r,c+1)))
   if r+1<rows:edges.append((nid(r,c),nid(r+1,c)))
 for r in range(rows-1):
  for c in range(cols-1):cells.append((nid(r,c),nid(r,c+1),nid(r+1,c+1),nid(r+1,c)))
 return edges,cells

def build(scale,seed):
 rows,cols,ns,beta=SPECS[scale];n=rows*cols;edges,cells=grid(rows,cols);rng=np.random.default_rng(71000+seed+n)
 active=list(range(4));rem=[i for i in range(len(cells)) if i not in active];order=active+[int(i) for i in rng.permutation(rem)];faces=[cells[i] for i in order[:len(cells)-beta]]
 cx=CellComplex(n,edges,faces);cx.check_chain_complex();H=harmonic_basis(cx);assert H.beta_1==beta
 eligible=np.arange(cols,n);servers=sorted(int(x) for x in rng.choice(eligible,ns,replace=False));gateways=[i for i in range(n) if i not in servers]
 speed=np.full(n,.45);speed[servers]=rng.uniform(1,2,len(servers));cap=np.full(n,100.);cap[servers]=rng.uniform(50,80,len(servers));link=LINK_CAPACITY_SCALE*rng.uniform(3,6,cx.n_edges)
 plant=Plant(cx,speed,cap,link,[cells[i] for i in active],gateways,servers)
 arrivals=np.sort(rng.uniform(0,HORIZON,18));tasks=[];ms=float(np.median(speed[servers]));ml=float(np.median(link));ss=set(servers)
 for k,a in enumerate(arrivals):
  wf=int(rng.integers(0,4));face=plant.workflows[wf];load=COMPUTE_LOAD_SCALE*rng.uniform(.8,1.6,len(face));data=DATA_VOLUME_SCALE*rng.uniform(.25,.8,len(face));origin=next(v for v in face if v not in ss);deadline=float(a+DEADLINE_FACTOR*(load.sum()/ms+2.5*data[0]/ml+.6));tasks.append(Task(k,wf,float(a),deadline,load,data,int(origin)))
 return plant,tasks,H

def run_one(scale,seed,method):
 plant,tasks,H=build(scale,seed);kw=dict(engine_kwargs());kw.update(r5a8_final_policy_kwargs(method,timeline_mode='wall_clock'));eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kw)
 t=perf_counter();b=eng.run(tasks);rt=perf_counter()-t;m=summarise_dynamic_run(b,plant);ds=[d for x in b for d in x.decisions]
 return {'campaign':'r5a11_full_algorithm_scaling','scale':scale,'seed':seed,'method':method,'n_nodes':plant.n_nodes,'n_edges':plant.cx.n_edges,'n_faces':plant.cx.n_faces,'n_servers':len(plant.servers),'placement_product':len(plant.servers)**3,'beta_1':m.beta_1,'n_tasks':m.n_tasks,'n_batches':m.n_batches,'wall_p95_latency':m.wall_p95_latency,'wall_mean_latency':m.wall_mean_latency,'mean_network_delay':m.mean_network_delay,'total_realised_objective':total_tail_realised_objective(b),'total_base_realised_objective':base_realised_objective(b),'mean_decision_time_ms':m.mean_decision_time_ms,'p95_batch_decision_time_ms':1000*float(np.percentile([x.decision_time_s for x in b],95)),'runtime_s':rt,'mean_shortlist_size':float(np.mean([x.screen_shortlist_size for x in b])),'split_batches':int(sum(x.split_depth>0 for x in b)),'invariant_pruned_candidates':int(sum(x.invariant_pruned_candidates for x in b)),'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,'max_equality_violation':max((x.equality_violation for x in b),default=0.0),'max_workflow_violation':max((d.workflow_violation for d in ds),default=0.0)}

def main():
 require_registered_environment("r5a11_full_algorithm_scaling.py")
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int,default=list(range(5200,5210)));args=ap.parse_args();p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);w=None
 with p.open('w',newline='',encoding='utf-8') as f:
  for scale in SPECS:
   for seed in args.seeds:
    for method in ('particular','harmonic'):
     r=run_one(scale,seed,method)
     if w is None:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
     w.writerow(r);f.flush();print(scale,seed,method,f"ms={r['mean_decision_time_ms']:.2f}",flush=True)
if __name__=='__main__':main()
