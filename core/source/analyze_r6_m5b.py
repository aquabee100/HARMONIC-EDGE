from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'/'r6_m5b'
FIG=ROOT/'manuscript_r6_m5b'/'figures'; FIG.mkdir(parents=True,exist_ok=True)
rob=pd.read_csv(RES/'robustness.csv'); top=pd.read_csv(RES/'topology.csv'); ext=pd.read_csv(RES/'external.csv')


def paired(df,groups,metrics):
    rows=[]
    for keys,g in df.groupby(groups):
        if not isinstance(keys,tuple): keys=(keys,)
        p=g[g.method=='harmonic_coop'].set_index('seed'); c=g[g.method=='particular_control'].set_index('seed')
        idx=p.index.intersection(c.index)
        for metric in metrics:
            pv=p.loc[idx,metric].astype(float); cv=c.loc[idx,metric].astype(float)
            diff=pv-cv; rel=100*diff/cv.replace(0,np.nan); vals=rel.dropna(); n=len(idx)
            mean=float(vals.mean()) if len(vals) else 0.0
            if len(vals)>1 and float(vals.std(ddof=1))>0:
                ci=st.t.interval(.95,len(vals)-1,loc=mean,scale=st.sem(vals))
            else: ci=(mean,mean)
            try: pval=float(st.ttest_rel(pv,cv,alternative='less').pvalue)
            except Exception: pval=float('nan')
            row=dict(zip(groups,keys)); row.update(metric=metric,n=n,effect_pct=mean,ci_low=float(ci[0]),ci_high=float(ci[1]),p_value=pval,
                wins=int((diff<0).sum()),ties=int(np.isclose(diff,0,atol=1e-12).sum()))
            rows.append(row)
    return pd.DataFrame(rows)

metrics=['total_base_realised_objective','execution_p95_latency','mean_network_delay','execution_deadline_miss_rate']
rob_eff=paired(rob,['scale','scenario'],metrics); rob_eff.to_csv(RES/'robustness_paired_effects.csv',index=False)
ext_eff=paired(ext,['dataset','scale'],metrics); ext_eff.to_csv(RES/'external_paired_effects.csv',index=False)

rows=[]
for keys,g in top.groupby(['scale','face_mode','target_beta_1']):
    p=g[g.method=='harmonic_coop'].set_index('seed'); c=g[g.method=='particular_control'].set_index('seed'); idx=p.index.intersection(c.index)
    rel=100*(p.loc[idx,'total_base_realised_objective']-c.loc[idx,'total_base_realised_objective'])/c.loc[idx,'total_base_realised_objective']
    rows.append({'scale':keys[0],'face_mode':keys[1],'target_beta_1':keys[2],'n':len(idx),'objective_effect_pct':float(rel.mean()),
        'min_effect_pct':float(rel.min()),'max_effect_pct':float(rel.max()),
        'placement_change_fraction':float((p.loc[idx,'placement_signature']!=c.loc[idx,'placement_signature']).mean()),
        'mean_intended_violations_harmonic':float(p.loc[idx,'intended_workflow_violations'].mean()),
        'mean_intended_violations_particular':float(c.loc[idx,'intended_workflow_violations'].mean()),
        'max_intended_workflow_residual':float(max(p.loc[idx,'max_intended_workflow_residual'].max(),c.loc[idx,'max_intended_workflow_residual'].max()))})
top_eff=pd.DataFrame(rows); top_eff.to_csv(RES/'topology_mechanism_summary.csv',index=False)


scenarios=['irregular_unseen','server_failure','link_degradation','workflow_shift']
labels={'irregular_unseen':'Irregular topology','server_failure':'Server failure','link_degradation':'Link degradation','workflow_shift':'Workflow shift'}
q=rob_eff[rob_eff.metric=='total_base_realised_objective'].copy()
x=np.arange(len(scenarios)); width=.36
fig,ax=plt.subplots(figsize=(8.6,4.7))
for off,scale in [(-width/2,'N30'),(width/2,'N60')]:
    g=q[q.scale==scale].set_index('scenario').loc[scenarios]
    vals=g.effect_pct.to_numpy(); low=vals-g.ci_low.to_numpy(); high=g.ci_high.to_numpy()-vals
    ax.bar(x+off,vals,width,label=scale); ax.errorbar(x+off,vals,yerr=np.vstack([low,high]),fmt='none',capsize=3,linewidth=1)
ax.axhline(0,linewidth=1);ax.set_xticks(x);ax.set_xticklabels([labels[s] for s in scenarios],rotation=18,ha='right')
ax.set_ylabel('Paired complete-objective effect (%)\n(negative is better)');ax.set_title('Frozen HARMONIC-COOP remains favorable under operational shifts')
ax.legend(frameon=False);ax.grid(True,axis='y',linewidth=.5,alpha=.35);fig.tight_layout()
fig.savefig(FIG/'fig14_robustness_objective.pdf',bbox_inches='tight');fig.savefig(FIG/'fig14_robustness_objective.png',dpi=300,bbox_inches='tight');plt.close(fig)


q=rob_eff[rob_eff.metric=='mean_network_delay'].copy();fig,ax=plt.subplots(figsize=(8.6,4.7))
for off,scale in [(-width/2,'N30'),(width/2,'N60')]:
    g=q[q.scale==scale].set_index('scenario').loc[scenarios];vals=g.effect_pct.to_numpy();low=vals-g.ci_low.to_numpy();high=g.ci_high.to_numpy()-vals
    ax.bar(x+off,vals,width,label=scale);ax.errorbar(x+off,vals,yerr=np.vstack([low,high]),fmt='none',capsize=3,linewidth=1)
ax.axhline(0,linewidth=1);ax.set_xticks(x);ax.set_xticklabels([labels[s] for s in scenarios],rotation=18,ha='right')
ax.set_ylabel('Paired network-delay effect (%)\n(negative is better)');ax.set_title('Network-delay gains persist in all eight robustness cells')
ax.legend(frameon=False);ax.grid(True,axis='y',linewidth=.5,alpha=.35);fig.tight_layout()
fig.savefig(FIG/'fig15_robustness_network.pdf',bbox_inches='tight');fig.savefig(FIG/'fig15_robustness_network.png',dpi=300,bbox_inches='tight');plt.close(fig)


q=top_eff[(top_eff.scale=='N30')&(top_eff.face_mode=='operational')].sort_values('target_beta_1')
fig,ax=plt.subplots(figsize=(7.2,4.6));ax.plot(q.target_beta_1,-q.objective_effect_pct,marker='o',linewidth=1.8,label='Complete-objective gain')
ax.plot(q.target_beta_1,100*q.placement_change_fraction,marker='s',linewidth=1.8,label='Placement changes')
ax.set_xticks([0,5,10,15]);ax.set_xlabel('First Betti number beta1 on the fixed one-skeleton');ax.set_ylabel('Gain or changed decisions (%)')
ax.set_title('Higher harmonic freedom changes decisions and increases benefit');ax.grid(True,linewidth=.5,alpha=.35);ax.legend(frameon=False);fig.tight_layout()
fig.savefig(FIG/'fig16_topology_mechanism.pdf',bbox_inches='tight');fig.savefig(FIG/'fig16_topology_mechanism.png',dpi=300,bbox_inches='tight');plt.close(fig)


q=top[top.face_mode=='no_faces'].groupby('method',as_index=False).agg(mean_viol=('intended_workflow_violations','mean'),max_residual=('max_intended_workflow_residual','max'))
fig,ax=plt.subplots(figsize=(6.8,4.5));ax.bar(['HARMONIC-COOP\nwithout registered faces','Particular control\nwithout registered faces'],q.set_index('method').loc[['harmonic_coop','particular_control'],'mean_viol'])
ax.set_ylabel('Mean intended workflow violations per run');ax.set_title('Removing B2 relaxes the objective but violates the intended workflow')
ax.grid(True,axis='y',linewidth=.5,alpha=.35);fig.tight_layout()
fig.savefig(FIG/'fig17_no_face_workflow_violation.pdf',bbox_inches='tight');fig.savefig(FIG/'fig17_no_face_workflow_violation.png',dpi=300,bbox_inches='tight');plt.close(fig)


datasets=['alibaba','swat','wadi','battledim','wustl']; names=['Alibaba','SWaT','WADI','BattLeDIM','WUSTL-IIoT']
q=ext_eff[ext_eff.metric=='total_base_realised_objective'];fig,ax=plt.subplots(figsize=(8.2,4.7));x=np.arange(len(datasets));width=.36
for off,scale in [(-width/2,'N30'),(width/2,'N60')]:
    g=q[q.scale==scale].set_index('dataset').loc[datasets];vals=g.effect_pct.to_numpy()
    ax.bar(x+off,vals,width,label=scale)
    if scale=='N30':
        low=vals-g.ci_low.to_numpy();high=g.ci_high.to_numpy()-vals;ax.errorbar(x+off,vals,yerr=np.vstack([low,high]),fmt='none',capsize=3,linewidth=1)
ax.axhline(0,linewidth=1);ax.set_xticks(x);ax.set_xticklabels(names,rotation=18,ha='right');ax.set_ylabel('Paired complete-objective effect (%)\n(negative is better)')
ax.set_title('Trace-driven workloads remain favorable across five datasets');ax.legend(frameon=False);ax.grid(True,axis='y',linewidth=.5,alpha=.35);fig.tight_layout()
fig.savefig(FIG/'fig18_external_trace_objective.pdf',bbox_inches='tight');fig.savefig(FIG/'fig18_external_trace_objective.png',dpi=300,bbox_inches='tight');plt.close(fig)


summary={
 'robustness_rows':int(len(rob)),'robustness_proposed_runs':int((rob.method=='harmonic_coop').sum()),
 'robustness_objective_favorable_cells':int((rob_eff[rob_eff.metric=='total_base_realised_objective'].effect_pct<0).sum()),
 'robustness_network_favorable_cells':int((rob_eff[rob_eff.metric=='mean_network_delay'].effect_pct<0).sum()),
 'robustness_execution_p95_favorable_cells':int((rob_eff[rob_eff.metric=='execution_p95_latency'].effect_pct<0).sum()),
 'topology_beta0_exact_collapse':bool(abs(top_eff[(top_eff.scale=='N30')&(top_eff.face_mode=='operational')&(top_eff.target_beta_1==0)].objective_effect_pct.iloc[0])<1e-12),
 'external_n30_dataset_seed_pairs':int(len(ext[(ext.scale=='N30')&(ext.method=='harmonic_coop')])),
 'external_objective_favorable_dataset_scale_cells':int((ext_eff[ext_eff.metric=='total_base_realised_objective'].effect_pct<0).sum()),
 'capacity_violations':int(rob.capacity_violations.sum()+top.capacity_violations.sum()+ext.capacity_violations.sum()),
 'workflow_violations':int(rob.workflow_violations.sum()+top.workflow_violations.sum()+ext.workflow_violations.sum()),
 'max_equality_residual':float(max(rob.max_equality_violation.max(),top.max_equality_violation.max(),ext.max_equality_violation.max())),
 'robustness_mean_decision_time_ms_N30':float(rob[(rob.method=='harmonic_coop')&(rob.scale=='N30')].mean_decision_time_ms.mean()),
 'robustness_mean_decision_time_ms_N60':float(rob[(rob.method=='harmonic_coop')&(rob.scale=='N60')].mean_decision_time_ms.mean()),
 'external_mean_decision_time_ms_N30':float(ext[(ext.method=='harmonic_coop')&(ext.scale=='N30')].mean_decision_time_ms.mean()),
 'external_mean_decision_time_ms_N60':float(ext[(ext.method=='harmonic_coop')&(ext.scale=='N60')].mean_decision_time_ms.mean()),
}
(RES/'R6_M5B_SUMMARY.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
