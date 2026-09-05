from __future__ import annotations
import argparse,csv,json,os,platform,time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from r4a4_strong_baselines_scaling import ScaleSpec, build_problem
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import solve_multicommodity_harmonic,solve_multicommodity_full_reference
from harmonic_coop.registered_environment import require_registered_environment

SPECS=(
 ScaleSpec('G30',5,6,5,3,tuple(range(800,810))),
 ScaleSpec('G60',6,10,8,3,tuple(range(800,810))),
 ScaleSpec('G100',10,10,8,3,tuple(range(800,810))),
 ScaleSpec('G144',12,12,10,2,tuple(range(800,810))),
)
REPS=2

def q(arr,p): return float(np.percentile(np.asarray(arr,float),p))
def write_csv(path,rows):
 fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def solve_case(spec,seed):
 cx,commodities,cost,cap,Xp=build_problem(spec,seed)
 t=perf_counter();Hs=harmonic_basis(cx);basis_s=perf_counter()-t
 red_times=[];full_times=[];red_tot=[];full_tot=[];reds=[];fulls=[]
 for rep in range(REPS):
  t=perf_counter();r=solve_multicommodity_harmonic(cx,commodities,cost,cap,harmonic=Hs,X_p=Xp,max_iter=600,tol=1e-6);red_tot.append(perf_counter()-t);red_times.append(r.solve_time_s);reds.append(r)
  t=perf_counter();f=solve_multicommodity_full_reference(cx,commodities,cost,cap,X0=Xp,max_iter=700,tol=1e-6);full_tot.append(perf_counter()-t);full_times.append(f.solve_time_s);fulls.append(f)
 r=reds[int(np.argmin(np.abs(np.asarray(red_times)-np.median(red_times))))]
 f=fulls[int(np.argmin(np.abs(np.asarray(full_times)-np.median(full_times))))]
 red=float(np.median(red_times));full=float(np.median(full_times));rt=float(np.median(red_tot));ft=float(np.median(full_tot))
 return {'scale':spec.name,'seed':seed,'n_nodes':cx.n_nodes,'n_edges':cx.n_edges,'n_faces':cx.n_faces,'beta_1':Hs.beta_1,'K':spec.K,
 'n_repetitions':REPS,'basis_time_s':basis_s,'reduced_solve_median_s':red,'full_solve_median_s':full,'reduced_total_median_s':rt,'full_total_median_s':ft,
 'paired_solve_ratio':full/max(red,1e-12),'paired_total_ratio':ft/max(rt,1e-12),'reduced_objective':r.objective,'full_objective':f.objective,
 'relative_objective_gap':abs(r.objective-f.objective)/max(abs(f.objective),1e-12),'reduced_success':int(all(x.success for x in reds)),'full_success':int(all(x.success for x in fulls)),
 'max_reduced_capacity_violation':max(x.capacity_violation for x in reds),'max_full_capacity_violation':max(x.capacity_violation for x in fulls),
 'max_reduced_equality_violation':max(x.equality_violation for x in reds),'max_full_equality_violation':max(x.equality_violation for x in fulls)}

def summarize(rows):
 out=[]
 for scale in [s.name for s in SPECS]:
  rr=[r for r in rows if r['scale']==scale];red=[r['reduced_solve_median_s'] for r in rr];full=[r['full_solve_median_s'] for r in rr];rat=[r['paired_solve_ratio'] for r in rr]
  out.append({'scale':scale,'n':len(rr),'n_nodes':rr[0]['n_nodes'],'n_edges':rr[0]['n_edges'],'beta_1':rr[0]['beta_1'],'K':rr[0]['K'],
   'reduced_median_ms':1000*float(np.median(red)),'reduced_iqr_low_ms':1000*q(red,25),'reduced_iqr_high_ms':1000*q(red,75),
   'full_median_ms':1000*float(np.median(full)),'full_iqr_low_ms':1000*q(full,25),'full_iqr_high_ms':1000*q(full,75),
   'ratio_of_medians':float(np.median(full))/max(float(np.median(red)),1e-12),'ratio_of_means':float(np.mean(full))/max(float(np.mean(red)),1e-12),
   'median_paired_ratio':float(np.median(rat)),'min_paired_ratio':float(np.min(rat)),'max_paired_ratio':float(np.max(rat)),
   'max_relative_objective_gap':max(r['relative_objective_gap'] for r in rr)})
 return out

def main():
 require_registered_environment("r4a8_scaling_integrity.py")
 ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,required=True);args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
 rows=[]

 for spec in SPECS:
  print('[warmup]',spec.name,flush=True);_ = solve_case(ScaleSpec(spec.name,spec.rows,spec.cols,spec.beta_1,spec.K,(799,)),799)
  for seed in spec.seeds:
   print('[scale]',spec.name,seed,flush=True);rows.append(solve_case(spec,seed));write_csv(args.output_dir/'r4a8_scaling_per_seed.csv',rows)
 summary=summarize(rows);write_csv(args.output_dir/'r4a8_scaling_summary.csv',summary)
 env={'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  'thread_env':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},'repetitions_per_seed':REPS,'warmup_excluded':True}
 (args.output_dir/'r4a8_scaling_environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
