from __future__ import annotations
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys, os, csv, json, platform, time
import numpy as np
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import solve_multicommodity_harmonic
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem

OUT=Path(os.environ.get('R7_STACK_OUT',str(OUTPUT_DIR / 'r7_cross_stack_rows.csv')))
STACK=os.environ.get('R7_STACK_NAME','unknown')
NSTART=int(os.environ.get('R7_NSTART','10'))

def analytic_hessian_alpha(cost, X, H):
    K,m=X.shape; beta=H.shape[1]
    eps=cost.smooth_eps
    sabs=np.sqrt(X*X+eps**2)
    r=X/sabs
    load=sabs.sum(axis=0)
    W=cost.commodity_linear if cost.commodity_linear is not None else np.zeros_like(X)
    n=K*beta
    Hess=np.zeros((n,n))
    for e in range(m):
        h=H[e,:]; hh=np.outer(h,h)
        D=cost.q[e]*np.outer(r[:,e],r[:,e])
        diag=(cost.q[e]*load[e]+cost.d[e]+W[:,e])*(eps**2/(sabs[:,e]**3)) + cost.commodity_ridge
        D[np.diag_indices(K)] += diag
        for k in range(K):
            sk=slice(k*beta,(k+1)*beta)
            for j in range(K):
                sj=slice(j*beta,(j+1)*beta)
                Hess[sk,sj] += D[k,j]*hh
    return 0.5*(Hess+Hess.T)

rows=[]
for scale in ['G30','G60','G100']:
    spec=next(x for x in SCALING_SPECS if x.name==scale)
    for seed in [600,601,602]:
        cx, commodities, cost, capacity, Xp=build_problem(spec,seed)
        hs=harmonic_basis(cx); K=len(commodities); b=hs.beta_1
        rng=np.random.default_rng(seed+7000)
        starts=[np.zeros((K,b))]+[rng.normal(0,0.05,size=(K,b)) for _ in range(NSTART-1)]
        sols=[]
        for i,a0 in enumerate(starts):
            sol=solve_multicommodity_harmonic(cx,commodities,cost,capacity,harmonic=hs,X_p=Xp,alpha0=a0,max_iter=1200,tol=1e-8)
            sols.append(sol)
            rows.append(dict(stack=STACK,scale=scale,seed=seed,start=i,success=int(sol.success),objective=float(sol.objective),
                             alpha_norm=float(np.linalg.norm(sol.alpha)),capacity_violation=float(sol.capacity_violation),
                             equality_violation=float(sol.equality_violation),iterations=int(sol.iterations),solve_s=float(sol.solve_time_s),
                             beta_1=int(b)))
        ok=[x for x in sols if x.success]
        if ok:
            Hnum=analytic_hessian_alpha(cost,ok[0].X,hs.H); ev=np.linalg.eigvalsh(Hnum); pos=ev[ev>1e-14]
            cond=float(pos.max()/pos.min()) if len(pos) else float('inf')
            for r in rows[-NSTART:]:
                r['hessian_min_eig']=float(ev.min()); r['hessian_cond_pos']=cond

fields=list(rows[0].keys())
with OUT.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
meta={
 'stack':STACK,'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),
 'numpy':np.__version__
}
try:
 import scipy; meta['scipy']=scipy.__version__; meta['scipy_file']=scipy.__file__
except Exception as e: meta['scipy_error']=repr(e)
Path(str(OUT)+'.meta.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))
print('rows',len(rows),'success',sum(r['success'] for r in rows))
