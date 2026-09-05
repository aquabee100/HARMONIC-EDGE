
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

def read(path): return list(csv.DictReader(open(path,newline='')))
def f(x): return float(x)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--reference-dir',required=True); ap.add_argument('--candidate-dir',required=True); ap.add_argument('--output',default='second_platform_comparison.json'); a=ap.parse_args()
 R=Path(a.reference_dir); C=Path(a.candidate_dir)
 rr=read(R/'multistart_rows.csv'); cr=read(C/'multistart_rows.csv')
 rg={(x['scale'],x['seed'],x['start']):x for x in rr}; cg={(x['scale'],x['seed'],x['start']):x for x in cr}
 keys=sorted(set(rg)&set(cg)); objdiff=[]; allsuccess=True
 for k in keys:
  x,y=rg[k],cg[k]; allsuccess &= x['success']=='1' and y['success']=='1'; objdiff.append(abs(f(x['objective'])-f(y['objective']))/max(abs(f(x['objective'])),1e-15))
 rv=np.load(R/'zero_start_vectors.npz'); cv=np.load(C/'zero_start_vectors.npz'); ad=[]; xd=[]
 for scale in ['G30','G60','G100']:
  for seed in [600,601,602]:
   k=f'{scale}_{seed}'; ad.append(float(np.linalg.norm(rv[k+'_alpha']-cv[k+'_alpha']))); xd.append(float(np.linalg.norm(rv[k+'_X']-cv[k+'_X'])))
 re=read(R/'exact_search_rows.csv'); ce=read(C/'exact_search_rows.csv'); re={(x['regime'],x['seed']):x for x in re}; ce={(x['regime'],x['seed']):x for x in ce}; ek=sorted(set(re)&set(ce)); samep=[]; samecounts=[]; eobj=[]
 for k in ek:
  x,y=re[k],ce[k]; samep.append(x['placement']==y['placement']); samecounts.append(all(x[z]==y[z] for z in ['complete_evaluations','expanded_nodes','generated_nodes','pruned_by_bound','pruned_by_queue','pruned_by_invariant'])); eobj.append(abs(f(x['objective'])-f(y['objective']))/max(abs(f(x['objective'])),1e-15))
 out={'matched_multistart_rows':len(keys),'all_multistart_success':allsuccess,'max_multistart_objective_rel_diff':max(objdiff),
      'max_zero_start_alpha_l2_diff':max(ad),'max_zero_start_X_l2_diff':max(xd),'exact_same_placement':sum(samep),'exact_total':len(samep),
      'exact_same_search_counts':sum(samecounts),'max_exact_objective_rel_diff':max(eobj)}
 Path(a.output).write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
