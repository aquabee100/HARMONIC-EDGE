from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,binomtest
from harmonic_coop.registered_environment import require_registered_environment

REL_METRICS=['wall_p95_latency','wall_mean_latency','mean_network_delay','total_base_realised_objective','total_realised_objective']
MISS='wall_deadline_miss_rate'
TOL=1e-12

def boot_ci(x,rng,n=10000):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if len(x)==0:return (float('nan'),float('nan'))
 idx=rng.integers(0,len(x),size=(n,len(x)))
 means=x[idx].mean(axis=1)
 return tuple(float(v) for v in np.percentile(means,[2.5,97.5]))

def paired_rows(df,campaign,dataset=None,extra=()):
 groups=['scale']+list(extra);out=[];rng=np.random.default_rng(71027)
 for key,g in df.groupby(groups,dropna=False):
  if not isinstance(key,tuple):key=(key,)
  p=g.pivot_table(index='seed',columns='method',values=[MISS]+REL_METRICS+['mean_decision_time_ms'],aggfunc='first')
  if not {'particular','harmonic'}.issubset(set(p.columns.get_level_values(1))):continue
  base={'campaign':campaign,'dataset':dataset or '',**dict(zip(groups,key)),'n_pairs':len(p)}
  for m in [MISS]+REL_METRICS:
   a=p[m]['particular'].to_numpy(float);h=p[m]['harmonic'].to_numpy(float);raw=h-a
   eff=100*raw if m==MISS else 100*raw/np.maximum(np.abs(a),1e-12)
   ci=boot_ci(eff,rng)
   wins=int(np.sum(raw<-TOL));ties=int(np.sum(np.abs(raw)<=TOL));losses=int(np.sum(raw>TOL))
   try: wp=float(wilcoxon(raw,alternative='less',zero_method='pratt',method='auto').pvalue) if np.any(np.abs(raw)>TOL) else 1.0
   except Exception:wp=float('nan')
   st=float(binomtest(wins,wins+losses,0.5,alternative='greater').pvalue) if wins+losses else 1.0
   pref=(m.replace('total_base_realised_objective','base_complete_score').replace('total_realised_objective','tail_complete_score'))
   base.update({f'{pref}_effect':float(np.mean(eff)),f'{pref}_ci_low':ci[0],f'{pref}_ci_high':ci[1],f'{pref}_wins':wins,f'{pref}_ties':ties,f'{pref}_losses':losses,f'{pref}_wilcoxon_p':wp,f'{pref}_sign_p':st,f'{pref}_particular_mean':float(np.mean(a)),f'{pref}_harmonic_mean':float(np.mean(h))})
  a=p['mean_decision_time_ms']['particular'].to_numpy(float);h=p['mean_decision_time_ms']['harmonic'].to_numpy(float)
  base.update({'particular_decision_ms':float(np.mean(a)),'harmonic_decision_ms':float(np.mean(h)),'decision_overhead_ms':float(np.mean(h-a))})
  out.append(base)
 return out

def correctness(files):
 maxeq=maxcap=maxwf=0.;cap=wf=0;rows=0;harm=0;splits=0
 for p in files:
  if not p.exists():continue
  d=pd.read_csv(p);rows+=len(d)
  if 'method' in d:
   h=d[d.method.astype(str).isin(['harmonic','harmonic_coop'])];harm+=len(h)
  else:h=d
  for c in ['max_equality_violation']:
   if c in h:maxeq=max(maxeq,float(pd.to_numeric(h[c],errors='coerce').fillna(0).max()))
  if 'max_capacity_violation' in h:maxcap=max(maxcap,float(pd.to_numeric(h.max_capacity_violation,errors='coerce').fillna(0).max()))
  if 'max_workflow_violation' in h:maxwf=max(maxwf,float(pd.to_numeric(h.max_workflow_violation,errors='coerce').fillna(0).max()))
  if 'capacity_violations' in h:cap+=int(pd.to_numeric(h.capacity_violations,errors='coerce').fillna(0).sum())
  if 'workflow_violations' in h:wf+=int(pd.to_numeric(h.workflow_violations,errors='coerce').fillna(0).sum())
  if 'split_batches' in h:splits+=int(pd.to_numeric(h.split_batches,errors='coerce').fillna(0).sum())
  elif {'n_batches','n_tasks'}.issubset(h.columns):splits+=int(np.maximum(pd.to_numeric(h.n_batches)-np.ceil(pd.to_numeric(h.n_tasks)/3),0).sum())
 return {'result_rows':rows,'harmonic_rows':harm,'capacity_violations':cap,'workflow_violations':wf,'max_capacity_violation':maxcap,'max_equality_violation':maxeq,'max_workflow_violation':maxwf,'split_or_extra_batches':splits,'pass':cap==0 and wf==0 and maxeq<1e-8 and maxcap<1e-8 and maxwf<1e-8}

def blocked_robust(df):

 out={};rng=np.random.default_rng(71028)
 for m in ['wall_p95_latency','mean_network_delay','total_base_realised_objective']:
  piv=df.pivot_table(index=['seed','scale','scenario'],columns='method',values=m,aggfunc='first').dropna()
  e=100*(piv.harmonic-piv.particular)/np.maximum(np.abs(piv.particular),1e-12)
  by=e.groupby(level='seed').mean().to_numpy(float);obs=float(by.mean());ci=boot_ci(by,rng)
  signs=rng.choice([-1.,1.],size=(200000,len(by)));null=(signs*by).mean(axis=1);p=float((1+np.sum(null<=obs))/(len(null)+1))
  out[m.replace('total_base_realised_objective','base_complete_score')]={'effect':obs,'ci':ci,'one_sided_signflip_p':p,'n_seed_blocks':len(by)}
 return out

def baseline_summary(path):
 if not path.exists():return [],{}
 d=pd.read_csv(path);rows=[];gate={}
 for (scale,method),g in d.groupby(['scale','method']):
  rows.append({'scale':scale,'method':method,'n':len(g),'miss':float(g.wall_deadline_miss_rate.mean()),'p95':float(g.wall_p95_latency.mean()),'net':float(g.mean_network_delay.mean()),'score':float(g.total_base_realised_objective.mean()),'tail_score':float(g.total_realised_objective.mean()),'decision_ms':float(g.mean_decision_time_ms.mean()),'capacity_violations':int(g.capacity_violations.sum()),'workflow_violations':int(g.workflow_violations.sum())})
 s=pd.DataFrame(rows)
 for scale,g in s.groupby('scale'):
  h=g[g.method=='harmonic_coop'].iloc[0];best=float(g.score.min());gap=100*(float(h.score)-best)/max(abs(best),1e-12)
  gate[scale]={'harmonic_score':float(h.score),'best_score':best,'relative_gap_pct':gap,'best_method':str(g.loc[g.score.idxmin(),'method']),'pass':gap<=0.25+1e-12}
 return rows,gate

def scaling_summary(path):
 if not path.exists():return []
 d=pd.read_csv(path);out=[]
 for (scale,method),g in d.groupby(['scale','method']):
  out.append({'scale':scale,'method':method,'n':len(g),'n_nodes':int(g.n_nodes.iloc[0]),'n_edges':int(g.n_edges.iloc[0]),'n_servers':int(g.n_servers.iloc[0]),'placement_product':int(g.placement_product.iloc[0]),'beta_1':int(g.beta_1.iloc[0]),'decision_median_ms':float(g.mean_decision_time_ms.median()),'decision_iqr_low_ms':float(g.mean_decision_time_ms.quantile(.25)),'decision_iqr_high_ms':float(g.mean_decision_time_ms.quantile(.75)),'batch_p95_median_ms':float(g.p95_batch_decision_time_ms.median()),'runtime_median_s':float(g.runtime_s.median()),'score_mean':float(g.total_base_realised_objective.mean()),'tail_score_mean':float(g.total_realised_objective.mean()),'split_batches':int(g.split_batches.sum())})
 return out

def main():
 require_registered_environment("r5a10_analyze.py")
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root;res=root/'source/results/r5a10';outdir=res/'analysis';outdir.mkdir(parents=True,exist_ok=True)
 files={name:res/f'r5a10_{name}.csv' for name in ['primary','robustness','alibaba','swat','wadi','battledim','wustl']}
 effects=[]
 if files['primary'].exists():effects+=paired_rows(pd.read_csv(files['primary']),'primary')
 if files['robustness'].exists():effects+=paired_rows(pd.read_csv(files['robustness']),'robustness',extra=('scenario',))
 for ds in ['alibaba','swat','wadi','battledim','wustl']:
  if files[ds].exists():effects+=paired_rows(pd.read_csv(files[ds]),'external',dataset=ds)
 pd.DataFrame(effects).to_csv(outdir/'paired_effects.csv',index=False)
 blocked=blocked_robust(pd.read_csv(files['robustness'])) if files['robustness'].exists() else {}
 baserows,basegate=baseline_summary(res/'r5a10_common_feasible_baselines.csv');pd.DataFrame(baserows).to_csv(outdir/'baseline_summary.csv',index=False)
 scales=scaling_summary(res/'r5a10_full_algorithm_scaling.csv');pd.DataFrame(scales).to_csv(outdir/'scaling_summary.csv',index=False)
 corr=correctness(list(files.values())+[res/'r5a10_common_feasible_baselines.csv',res/'r5a10_full_algorithm_scaling.csv'])
 eff=pd.DataFrame(effects)
 def rows_for(camp,ds=''):return eff[(eff.campaign==camp)&(eff.dataset.fillna('')==ds)]
 primary_gate={}
 for scale,g in rows_for('primary').groupby('scale'):
  r=g.iloc[0];primary_gate[scale]={'score':r.base_complete_score_effect,'score_ci_high':r.base_complete_score_ci_high,'network':r.mean_network_delay_effect,'network_ci_high':r.mean_network_delay_ci_high,'wall_p95':r.wall_p95_latency_effect,'wall_p95_ci_high':r.wall_p95_latency_ci_high,'pass':bool(r.base_complete_score_ci_high<0 and r.mean_network_delay_ci_high<0 and r.wall_p95_latency_ci_high<0)}
 robust_cells=rows_for('robustness');robust_fav=int(((robust_cells.base_complete_score_effect<0)&(robust_cells.mean_network_delay_effect<0)).sum()) if len(robust_cells) else 0
 external_gate={}
 for ds in ['alibaba','swat','wadi','battledim','wustl']:
  gg=rows_for('external',ds);external_gate[ds]={'cells':len(gg),'favorable_cells':int(((gg.base_complete_score_effect<0)&(gg.mean_network_delay_effect<0)).sum()),'pass':bool(len(gg)==2 and ((gg.base_complete_score_effect<0)&(gg.mean_network_delay_effect<0)).all())}
 gates={'correctness':corr,'primary':primary_gate,'robustness':{'favorable_cells':robust_fav,'blocked':blocked,'pass':robust_fav>=7 and all(v['effect']<0 for v in blocked.values())},'baselines':basegate,'external':external_gate,'external_pass_count':sum(v['pass'] for v in external_gate.values())}
 gates['overall_pass']=bool(corr['pass'] and all(v['pass'] for v in primary_gate.values()) and gates['robustness']['pass'] and all(v['pass'] for v in basegate.values()) and gates['external_pass_count']>=4)
 (outdir/'r5a10_analysis.json').write_text(json.dumps({'gates':gates,'blocked':blocked},indent=2,default=float),encoding='utf-8')

 lines=['# HARMONIC-COOP R5-A10 Confirmatory Analysis','',f"Overall gate: **{'PASS' if gates['overall_pass'] else 'NOT YET PASS'}**",'', '## Correctness',f"- Capacity violations: {corr['capacity_violations']}",f"- Workflow-signature violations: {corr['workflow_violations']}",f"- Maximum equality residual: {corr['max_equality_violation']:.3e}",f"- Split/extra batches recorded: {corr['split_or_extra_batches']}",'','## Primary synthetic']
 for s,v in primary_gate.items():lines.append(f"- {s}: complete score {v['score']:.3f}% (CI upper {v['score_ci_high']:.3f}%), network {v['network']:.3f}%, wall p95 {v['wall_p95']:.3f}% — {'PASS' if v['pass'] else 'FAIL'}")
 lines+=['','## Robustness',f"- Favorable complete-score and network-delay cells: {robust_fav}/8",f"- Blocked complete-score effect: {blocked.get('base_complete_score',{}).get('effect',float('nan')):.3f}%",'','## External datasets']
 for ds,v in external_gate.items():lines.append(f"- {ds}: {v['favorable_cells']}/{v['cells']} favorable scale cells — {'PASS' if v['pass'] else 'FAIL'}")
 lines+=['','## Common-feasible published baselines']
 for s,v in basegate.items():lines.append(f"- {s}: HARMONIC-COOP score gap to best {v['relative_gap_pct']:.4f}% ({v['best_method']}) — {'PASS' if v['pass'] else 'FAIL'}")
 lines+=['','## Interpretation','All trace campaigns are trace-driven simulations under their registered roles. Workflow constraints are modeled workflow-signature invariants, not complete protocol conformance.']
 (outdir/'R5A10_CONFIRMATORY_ANALYSIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print(json.dumps(gates,indent=2,default=float))
if __name__=='__main__':main()
