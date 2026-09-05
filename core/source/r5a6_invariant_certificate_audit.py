from __future__ import annotations
import csv,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from r5a1_screening_candidate_audit import AuditSpec,REGIMES,build_instance,make_engine
from harmonic_coop.registered_environment import require_registered_environment


def main():
    require_registered_environment("r5a6_invariant_certificate_audit.py")
    root=Path(__file__).resolve().parent
    old=pd.read_csv(root/'results/r5a1/r5a1_placement_classification.csv')
    rows=[];spec=AuditSpec()
    for regime in REGIMES:
      for seed in sorted(old.query('regime==@regime').seed.unique()):
        plant,tasks,kwargs,link_state,server_state=build_instance(spec,int(seed),regime)
        eng=make_engine(plant,kwargs,link_state,server_state,candidate_pool=None)
        ordered=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
        decision_time=max(float(t.arrival) for t in ordered)
        Hnorm=np.linalg.norm(eng._harmonic.H,axis=1)
        invariant=Hnorm<=1e-10
        cap=eng._batch_capacity()
        for placement in itertools.product(plant.servers,repeat=len(ordered)):
          placement=tuple(map(int,placement))
          coms=eng._commodities(ordered,placement)
          bs=np.stack([c.b for c in coms]);cs=np.stack([c.c for c in coms])
          Xp=eng._particular_operator.solve_many(bs,cs)
          cost=eng._routing_cost(decision_time,ordered,placement)
          over=cost.load(Xp)-cap
          blocked=bool(np.any((over>2e-6)&invariant))
          key=';'.join(map(str,placement))
          rr=old[(old.regime==regime)&(old.seed==seed)&(old.placement==key)].iloc[0]
          rows.append({'regime':regime,'seed':int(seed),'placement':key,'invariant_blocked':int(blocked),'harmonic_feasible':int(rr.harmonic_feasible),'classification':rr.classification,'max_particular_violation':float(max(over.max(),0.0))})
    d=pd.DataFrame(rows)
    out=root/'results/r5a6';out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'invariant_certificate_audit.csv',index=False)
    blocked=d[d.invariant_blocked==1]
    report={'n_placements':int(len(d)),'n_invariant_blocked':int(len(blocked)),'false_positive_feasible':int(blocked.harmonic_feasible.sum()),'certificate_precision':float(1.0-blocked.harmonic_feasible.mean()) if len(blocked) else 1.0,'by_regime':{}}
    for regime,g in d.groupby('regime'):
      b=g[g.invariant_blocked==1]
      report['by_regime'][regime]={'placements':int(len(g)),'blocked':int(len(b)),'false_positive_feasible':int(b.harmonic_feasible.sum())}
    report['gate_no_false_positive']=report['false_positive_feasible']==0
    (out/'invariant_certificate_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
