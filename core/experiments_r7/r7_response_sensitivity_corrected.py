from __future__ import annotations
import argparse, sys, types, time
from pathlib import Path
import numpy as np, pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.multicommodity import MultiCommodityCost
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance
from r6_m3_mechanism_campaign import r6_engine
from r6_m2_certified_search_audit import exact_evaluate
ETA0=0.02
families={
 'eta_r':[0.005,0.01,0.02,0.04,0.08],
 'gamma_b':[0.5,0.75,1.0,1.5,2.0],
 'gamma_c':[0.5,0.75,1.0,1.5,2.0],
 'W':[0.75,0.82,0.86,0.92,1.00],
}

def patch_eta(engine, eta):
    def _routing_cost(self, decision_time, tasks, placement):
        del tasks, placement
        cap=np.maximum(np.asarray(self.plant.link_capacity,float),1e-9)
        backlog=np.maximum(self._link_available-decision_time,0.0)
        q=2.0*self.congestion_weight/cap
        d=self.backlog_cost*backlog + float(eta)/cap
        return MultiCommodityCost(q=q,d=d,smooth_eps=self.smooth_eps)
    engine._routing_cost=types.MethodType(_routing_cost,engine)
    return engine

def make(plant,kw,ls,ss,fam,val):
    ov={'certified_bound_safety':1e-7}
    if fam=='gamma_b': ov['backlog_cost']=float(val)
    elif fam=='gamma_c': ov['congestion_weight']=float(val)
    elif fam=='W': ov['routing_window']=float(val)
    e=r6_engine(plant,kw,ls,ss,overrides=ov)
    if fam=='eta_r': patch_eta(e,val)
    return e

def default_engine(plant,kw,ls,ss):
    return make(plant,kw,ls,ss,'eta_r',ETA0)

ap=argparse.ArgumentParser(); ap.add_argument('--family',choices=list(families)+['all'],default='all');ap.add_argument('--output',required=True);a=ap.parse_args()
selected=families if a.family=='all' else {a.family:families[a.family]}
rows=[];spec=AuditSpec()
for regime in REGIMES:
  for seed in (900,901,902):
    plant,tasks,kw,ls,ss=build_instance(spec,seed,regime)
    tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
    dt=max(t.arrival for t in tasks)
    base=default_engine(plant,kw,ls,ss).decide_batch(tasks)
    basep=tuple(base.placement)
    for fam,vals in selected.items():
      for val in vals:
        opt_engine=make(plant,kw,ls,ss,fam,val)
        t0=time.perf_counter()
        try:
          b=opt_engine.decide_batch(tasks)
          optp=tuple(b.placement); optobj=float(b.objective)
          if optp==basep:
              base_feasible=True; baseobj=optobj; regret=0.0
          else:

              eval_engine=make(plant,kw,ls,ss,fam,val)
              ev=exact_evaluate(eval_engine,tasks,basep,dt)
              base_feasible=bool(ev.feasible)
              baseobj=float(ev.objective) if base_feasible else np.inf
              regret=(baseobj-optobj)/max(abs(optobj),1e-12) if base_feasible else np.inf
          row=dict(regime=regime,seed=seed,family=fam,value=float(val),base_placement=';'.join(map(str,basep)),opt_placement=';'.join(map(str,optp)),placement_match=int(optp==basep),opt_objective=optobj,base_placement_objective=baseobj,base_placement_feasible=int(base_feasible),default_regret_pct=100*regret,closed=int(b.certified_optimal),gap=float(b.certified_relative_gap),evals=int(b.certified_complete_evaluations),runtime_s=time.perf_counter()-t0)
        except Exception as ex:
          row=dict(regime=regime,seed=seed,family=fam,value=float(val),base_placement=';'.join(map(str,basep)),opt_placement='',placement_match=0,opt_objective=np.nan,base_placement_objective=np.nan,base_placement_feasible=0,default_regret_pct=np.inf,closed=0,gap=np.nan,evals=np.nan,runtime_s=time.perf_counter()-t0,error=repr(ex))
        rows.append(row);pd.DataFrame(rows).to_csv(a.output,index=False)
        print(regime,seed,fam,val,'match',row['placement_match'],'regret',row['default_regret_pct'],'closed',row['closed'],flush=True)

df=pd.DataFrame(rows)
summary=[]
for (fam,val),g in df.groupby(['family','value']):
    finite=np.isfinite(g.default_regret_pct)
    summary.append(dict(family=fam,value=val,n=len(g),closed=int(g.closed.sum()),placement_match_rate=float(g.placement_match.mean()),base_feasible_rate=float(g.base_placement_feasible.mean()),median_default_regret_pct=float(g.loc[finite,'default_regret_pct'].median()) if finite.any() else np.inf,max_default_regret_pct=float(g.loc[finite,'default_regret_pct'].max()) if finite.any() else np.inf,median_evals=float(g.evals.median()),median_runtime_s=float(g.runtime_s.median())))
s=pd.DataFrame(summary);s.to_csv(str(Path(a.output).with_name(Path(a.output).stem+'_summary.csv')),index=False)
print('\nSUMMARY\n'+s.to_string(index=False))
