from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT=Path('results/r6_m5a')
D=pd.read_csv(ROOT/'primary_baselines.csv')
TOL=1e-12
METRICS={
 'base_score':('total_base_realised_objective',False),
 'network_delay':('mean_network_delay',False),
 'execution_p95':('execution_p95_latency',False),
 'wall_p95':('wall_p95_latency',False),
 'wall_miss':('wall_deadline_miss_rate',True),
 'decision_time':('mean_decision_time_ms',False),
}

def boot_ci(x,seed,n=20000):
 x=np.asarray(x,float);rng=np.random.default_rng(seed)
 means=x[rng.integers(0,len(x),(n,len(x)))].mean(axis=1)
 return np.percentile(means,[2.5,97.5])

rows=[]
for scale,g in D.groupby('scale'):
 h=g[g.method=='harmonic_coop'].set_index('seed')
 for method in sorted(set(g.method)-{'harmonic_coop'}):
  b=g[g.method==method].set_index('seed'); idx=h.index.intersection(b.index)
  for mi,(name,(col,absolute)) in enumerate(METRICS.items()):
   hv=h.loc[idx,col].to_numpy(float); bv=b.loc[idx,col].to_numpy(float)
   raw=hv-bv
   effect=100*raw if absolute else 100*raw/np.maximum(np.abs(bv),1e-12)
   lo,hi=boot_ci(effect,abs(hash((scale,method,name)))%(2**32))
   try: p=float(wilcoxon(raw,alternative='less',zero_method='pratt',method='auto').pvalue) if np.any(np.abs(raw)>TOL) else 1.0
   except Exception:p=float('nan')
   rows.append({'scale':scale,'baseline':method,'metric':name,'n':len(idx),
                'harmonic_mean':float(hv.mean()),'baseline_mean':float(bv.mean()),
                'effect_pct':float(effect.mean()),'ci_low':float(lo),'ci_high':float(hi),
                'wins':int((raw<-TOL).sum()),'ties':int((np.abs(raw)<=TOL).sum()),'losses':int((raw>TOL).sum()),
                'wilcoxon_p':p})
R=pd.DataFrame(rows)
R.to_csv(ROOT/'paired_effects.csv',index=False)
summary=[]
for scale in ['N30','N60']:
 q=R[(R.scale==scale)&(R.metric=='base_score')].sort_values('effect_pct')
 closest=q.iloc[-1]
 qn=R[(R.scale==scale)&(R.metric=='network_delay')]
 h=D[(D.scale==scale)&(D.method=='harmonic_coop')]
 summary.append({
  'scale':scale,
  'all_8_lower_mean_base_score':bool((q.effect_pct<0).all()),
  'all_8_base_score_ci_below_zero':bool((q.ci_high<0).all()),
  'closest_baseline':closest.baseline,
  'closest_score_effect_pct':float(closest.effect_pct),
  'closest_score_ci':[float(closest.ci_low),float(closest.ci_high)],
  'network_delay_baselines_beaten_mean':int((qn.effect_pct<0).sum()),
  'network_delay_baselines_ci_below_zero':int((qn.ci_high<0).sum()),
  'mean_decision_ms':float(h.mean_decision_time_ms.mean()),
  'median_decision_ms':float(h.mean_decision_time_ms.median()),
  'max_certified_gap':float(h.max_certified_gap.max()),
  'mean_certified_gap':float(h.mean_certified_gap.mean()),
  'mean_complete_evaluations':float(h.mean_complete_evaluations.mean()),
  'capacity_violations':int(h.capacity_violations.sum()),
  'workflow_violations':int(h.workflow_violations.sum()),
  'max_equality_violation':float(h.max_equality_violation.max()),
 })
S={'summary':summary,'total_rows':len(D),'all_capacity_violations':int(D.capacity_violations.sum()),'all_workflow_violations':int(D.workflow_violations.sum()),'max_equality_violation':float(D.max_equality_violation.max())}
(ROOT/'primary_summary.json').write_text(json.dumps(S,indent=2),encoding='utf-8')
print(json.dumps(S,indent=2))
for scale in ['N30','N60']:
 print('\n',scale,'base score effects')
 print(R[(R.scale==scale)&(R.metric=='base_score')][['baseline','effect_pct','ci_low','ci_high','wins','ties','losses','wilcoxon_p']].sort_values('effect_pct').to_string(index=False))
 print('\n',scale,'network effects')
 print(R[(R.scale==scale)&(R.metric=='network_delay')][['baseline','effect_pct','ci_low','ci_high','wins','ties','losses']].sort_values('effect_pct').to_string(index=False))
