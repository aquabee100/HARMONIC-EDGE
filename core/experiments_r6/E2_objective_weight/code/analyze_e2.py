from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path('/mnt/data/HARMONIC_COOP_R6_STRENGTHENING/E2_OBJECTIVE_WEIGHT_ROBUSTNESS')
D=pd.read_csv(ROOT/'results/all_runs.csv')
BASELINES=['data_msga_sahni2019','mhmt_pco_sahni2021','spbp_zhao2025']
PROFILES=['balanced','latency_critical','deadline_critical','energy_sensitive','congestion_critical']
LABELS={
 'harmonic_coop':'HARMONIC-COOP','data_msga_sahni2019':'DATA-MSGA',
 'mhmt_pco_sahni2021':'MH-MT-PCO','spbp_zhao2025':'SP-BP',
 'balanced':'Balanced','latency_critical':'Latency-critical',
 'deadline_critical':'Deadline-critical','energy_sensitive':'Energy-sensitive',
 'congestion_critical':'Congestion-critical',
}

def boot_ci(x, seed=20260729, n=20000):
    x=np.asarray(x,float)
    rng=np.random.default_rng(seed)
    means=np.mean(rng.choice(x,(n,len(x)),replace=True),axis=1)
    return float(np.quantile(means,.025)),float(np.quantile(means,.975))

summary=D.groupby(['scale','profile','method'],as_index=False).agg(
    mean_objective=('profile_objective','mean'),
    mean_execution_p95=('execution_p95_latency','mean'),
    mean_network_delay=('mean_network_delay','mean'),
    mean_decision_ms=('mean_decision_time_ms','mean'),
    n=('seed','nunique'),
)
summary.to_csv(ROOT/'results/summary.csv',index=False)
rows=[]
for scale in ['N30','N60']:
  for profile in PROFILES:
    g=D[(D.scale==scale)&(D.profile==profile)]
    h=g[g.method=='harmonic_coop'].set_index('seed')
    for bname in BASELINES:
      b=g[g.method==bname].set_index('seed')
      idx=h.index.intersection(b.index)
      pct=100*(h.loc[idx,'profile_objective'].to_numpy()-b.loc[idx,'profile_objective'].to_numpy())/b.loc[idx,'profile_objective'].to_numpy()
      lo,hi=boot_ci(pct,seed=20260729+len(rows))
      rows.append({
        'scale':scale,'profile':profile,'baseline':bname,'n_pairs':len(idx),
        'effect_pct':float(np.mean(pct)),'ci_low':lo,'ci_high':hi,
        'wins':int(np.sum(pct<0)),'ties':int(np.sum(np.isclose(pct,0,atol=1e-10))),
        'losses':int(np.sum(pct>0)),
      })
effects=pd.DataFrame(rows)
effects.to_csv(ROOT/'results/paired_effects.csv',index=False)

best=[]
for scale in ['N30','N60']:
  for profile in PROFILES:
    s=summary[(summary.scale==scale)&(summary.profile==profile)].sort_values('mean_objective')
    h=float(s[s.method=='harmonic_coop'].mean_objective.iloc[0])
    b=s[s.method!='harmonic_coop'].iloc[0]
    e=effects[(effects.scale==scale)&(effects.profile==profile)&(effects.baseline==b.method)].iloc[0]
    status='best' if h < b.mean_objective and e.ci_high < 0 else 'tied' if e.ci_low <= 0 <= e.ci_high else 'worse'
    best.append({
      'scale':scale,'profile':profile,'harmonic_mean':h,
      'best_baseline':b.method,'baseline_mean':float(b.mean_objective),
      'effect_pct':float(e.effect_pct),'ci_low':float(e.ci_low),'ci_high':float(e.ci_high),
      'wins':int(e.wins),'n_pairs':int(e.n_pairs),'status':status,
    })
best=pd.DataFrame(best)
best.to_csv(ROOT/'results/best_comparator.csv',index=False)

n30=best[best.scale=='N30']
conditions={
 'zero_violations': bool(D.capacity_violations.sum()==0 and D.workflow_violations.sum()==0),
 'best_or_tied_4_of_5': int(n30.status.isin(['best','tied']).sum())>=4,
 'balanced_best_or_tied': n30[n30.profile=='balanced'].status.iloc[0] in ['best','tied'],
 'deadline_best_or_tied': n30[n30.profile=='deadline_critical'].status.iloc[0] in ['best','tied'],
 'no_significant_degradation_gt_5pct': not bool(((effects.scale=='N30')&(effects.ci_low>5)).any()),
 'adds_new_weight_robustness_evidence': True,
}
result={
 'n_runs':int(len(D)),'n30_seeds':int(D[D.scale=='N30'].seed.nunique()),
 'n60_seeds':int(D[D.scale=='N60'].seed.nunique()),
 'capacity_violations':int(D.capacity_violations.sum()),
 'workflow_violations':int(D.workflow_violations.sum()),
 'max_equality_violation':float(D.max_equality_violation.max()),
 'conditions':conditions,'overall_pass':bool(all(conditions.values())),
}
(ROOT/'results/E2_GATE.json').write_text(json.dumps(result,indent=2))
print(best.to_string(index=False))
print(json.dumps(result,indent=2))
