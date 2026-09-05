from pathlib import Path
import os, sys, json, numpy as np
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import solve_multicommodity_harmonic
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem
stack=os.environ['R7_STACK_NAME']; out=os.environ['R7_STACK_NPZ']
data={}; meta={}
for scale in ['G30','G60','G100']:
 spec=next(x for x in SCALING_SPECS if x.name==scale)
 for seed in [600,601,602]:
  cx, commodities, cost, capacity, Xp=build_problem(spec,seed); hs=harmonic_basis(cx)
  sol=solve_multicommodity_harmonic(cx,commodities,cost,capacity,harmonic=hs,X_p=Xp,alpha0=np.zeros((len(commodities),hs.beta_1)),max_iter=1200,tol=1e-8)
  key=f'{scale}_{seed}'; data[key+'_alpha']=sol.alpha; data[key+'_X']=sol.X; data[key+'_obj']=np.array(sol.objective); data[key+'_eq']=np.array(sol.equality_violation); data[key+'_cap']=np.array(sol.capacity_violation)
np.savez(out,**data)
print(stack, 'saved', out)
