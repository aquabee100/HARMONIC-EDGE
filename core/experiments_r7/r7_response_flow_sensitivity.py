from __future__ import annotations
import sys,types
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import numpy as np,pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.multicommodity import MultiCommodityCost
from r5a1_screening_candidate_audit import AuditSpec,REGIMES,build_instance
from r6_m3_mechanism_campaign import r6_engine
from r6_m2_certified_search_audit import exact_evaluate
ETA0=.02
families={'eta_r':[.005,.01,.02,.04,.08],'gamma_b':[.5,.75,1,1.5,2],'gamma_c':[.5,.75,1,1.5,2],'W':[.75,.82,.86,.92,1.0]}
def patch_eta(e,eta):
 def rc(self,decision_time,tasks,placement):
  del tasks,placement
  cap=np.maximum(np.asarray(self.plant.link_capacity,float),1e-9);backlog=np.maximum(self._link_available-decision_time,0.0)
  return MultiCommodityCost(q=2*self.congestion_weight/cap,d=self.backlog_cost*backlog+float(eta)/cap,smooth_eps=self.smooth_eps)
 e._routing_cost=types.MethodType(rc,e);return e
def make(p,kw,ls,ss,fam,val):
 ov={'certified_bound_safety':1e-7}
 if fam=='gamma_b':ov['backlog_cost']=val
 if fam=='gamma_c':ov['congestion_weight']=val
 if fam=='W':ov['routing_window']=val
 e=r6_engine(p,kw,ls,ss,overrides=ov)
 if fam=='eta_r':patch_eta(e,val)
 return e
rows=[];spec=AuditSpec()
for regime in REGIMES:
 for seed in (900,901,902):
  p,tasks,kw,ls,ss=build_instance(spec,seed,regime);tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)));dt=max(t.arrival for t in tasks)
  b=make(p,kw,ls,ss,'eta_r',ETA0).decide_batch(tasks);place=tuple(b.placement)
  base=exact_evaluate(make(p,kw,ls,ss,'eta_r',ETA0),tasks,place,dt);X0=np.asarray(base.routing.X,float);n0=max(np.linalg.norm(X0),1e-12)
  for fam,vals in families.items():
   for val in vals:
    ev=exact_evaluate(make(p,kw,ls,ss,fam,val),tasks,place,dt)
    if not ev.feasible:
     rows.append(dict(regime=regime,seed=seed,family=fam,value=val,feasible=0,rel_flow_diff=np.inf,max_edge_diff=np.inf,capacity_violation=np.nan,equality_violation=np.nan));continue
    X=np.asarray(ev.routing.X,float)
    rows.append(dict(regime=regime,seed=seed,family=fam,value=val,feasible=1,rel_flow_diff=float(np.linalg.norm(X-X0)/n0),max_edge_diff=float(np.max(np.abs(X-X0))),capacity_violation=float(ev.routing.capacity_violation),equality_violation=float(ev.routing.equality_violation)))
df=pd.DataFrame(rows);df.to_csv(str(OUTPUT_DIR / 'r7_response_flow_sensitivity_rows.csv'),index=False)
s=df.groupby(['family','value'],as_index=False).agg(n=('seed','size'),feasible=('feasible','sum'),median_rel_flow_diff=('rel_flow_diff','median'),max_rel_flow_diff=('rel_flow_diff','max'),max_edge_diff=('max_edge_diff','max'),max_capacity_violation=('capacity_violation','max'),max_equality_violation=('equality_violation','max'))
s.to_csv(str(OUTPUT_DIR / 'r7_response_flow_sensitivity_summary.csv'),index=False);print(s.to_string(index=False))
