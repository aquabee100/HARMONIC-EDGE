from __future__ import annotations
import itertools,json,time
from pathlib import Path
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis
from harmonic_coop.final_policy import r5_final_policy_kwargs
from stage5b_configs import build_scenario_plant,generate_robust_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

def main():
 require_registered_environment("r5a6_seed1106_exhaustive_certificate.py")
 p,h,m=build_scenario_plant('N60','irregular_unseen',1106);tasksall=generate_robust_tasks(p,h,'N60','irregular_unseen',1106);Hs=harmonic_basis(p.cx)
 kw=dict(engine_kwargs());kw.update(r5_final_policy_kwargs('harmonic',timeline_mode='execution_only'));kw['split_infeasible_batches']=False
 eng=DynamicHarmonicOffloadingEngine(p,solver_mode='harmonic',rng_seed=1106,precomputed_harmonic=Hs,**kw)
 for i in range(3):eng.decide_batch(tasksall[3*i:3*(i+1)])
 tasks=tuple(sorted(tasksall[9:12],key=lambda t:(t.arrival,t.task_id)));dt=max(t.arrival for t in tasks)
 lists=[eng._candidate_servers(t,dt) for t in tasks];placements=list(itertools.product(*lists));cap=eng._batch_capacity();Hnorm=np.linalg.norm(Hs.H,axis=1);invariant=Hnorm<=eng.invariant_edge_tol
 blocked=0;projected_feasible=0;max_row_norm=0.0;worst_over=0.0;start=time.perf_counter()
 for j,pl in enumerate(placements):
  coms=eng._commodities(tasks,pl);bs=np.stack([c.b for c in coms]);cs=np.stack([c.c for c in coms]);Xp=eng._particular_operator.solve_many(bs,cs);cost=eng._routing_cost(dt,tasks,pl);over=cost.load(Xp)-cap
  isblocked=bool(np.any((over>2e-6)&invariant));blocked+=isblocked;worst_over=max(worst_over,float(over.max()))
  if not isblocked:
   ev=eng._evaluate(tasks,tuple(map(int,pl)),dt,solver_tol=eng.search_solver_tol,mode_override='feasibility_projection');projected_feasible+=int(ev.feasible)
  if j%200==0:print(j,blocked,projected_feasible,flush=True)
 elapsed=time.perf_counter()-start
 report={'placements':len(placements),'invariant_blocked':blocked,'nonblocked_projected_feasible':projected_feasible,'all_certified_infeasible':blocked==len(placements),'max_overload':worst_over,'critical_edge_index':int(np.argmax(cost.load(Xp)-cap)),'critical_edge':list(map(int,p.cx.edges[int(np.argmax(cost.load(Xp)-cap))])),'critical_harmonic_row_norm':float(Hnorm[int(np.argmax(cost.load(Xp)-cap))]),'elapsed_s':elapsed}
 out=Path(__file__).resolve().parent/'results/r5a6';out.mkdir(parents=True,exist_ok=True);(out/'seed1106_exhaustive_certificate.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
