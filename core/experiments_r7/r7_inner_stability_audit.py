from __future__ import annotations
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys
import numpy as np, pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import solve_multicommodity_harmonic
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem


def obj_grad_alpha(cost, Xp, H, z):
    K=Xp.shape[0]; beta=H.shape[1]
    A=z.reshape(K,beta)
    X=Xp + A@H.T
    return (cost.gradient_x(X)@H).reshape(-1)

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
        h=H[e,:]
        hh=np.outer(h,h)
        D=cost.q[e]*np.outer(r[:,e],r[:,e])
        diag=(cost.q[e]*load[e]+cost.d[e]+W[:,e])*(eps**2/(sabs[:,e]**3)) + cost.commodity_ridge
        D[np.diag_indices(K)] += diag
        for k in range(K):
            sk=slice(k*beta,(k+1)*beta)
            for j in range(K):
                sj=slice(j*beta,(j+1)*beta)
                Hess[sk,sj] += D[k,j]*hh
    return 0.5*(Hess+Hess.T)

rows=[]; summaries=[]
for scale in ['G30','G60','G100']:
    spec=next(x for x in SCALING_SPECS if x.name==scale)
    for seed in [600,601,602]:
        cx, commodities, cost, capacity, Xp=build_problem(spec,seed)
        hs=harmonic_basis(cx); K=len(commodities); b=hs.beta_1
        rng=np.random.default_rng(seed+7000)
        starts=[np.zeros((K,b))]
        starts += [rng.normal(0, 0.05, size=(K,b)) for _ in range(9)]
        sols=[]
        for i,a0 in enumerate(starts):
            sol=solve_multicommodity_harmonic(cx,commodities,cost,capacity,harmonic=hs,X_p=Xp,alpha0=a0,max_iter=1200,tol=1e-8)
            sols.append(sol)
            rows.append(dict(scale=scale,seed=seed,start=i,success=int(sol.success),objective=sol.objective,
                             alpha_norm=float(np.linalg.norm(sol.alpha)),capacity_violation=sol.capacity_violation,
                             equality_violation=sol.equality_violation,iterations=sol.iterations,solve_s=sol.solve_time_s))
        ok=[x for x in sols if x.success]
        objs=np.array([x.objective for x in ok])
        alphas=np.stack([x.alpha for x in ok]) if ok else np.empty((0,K,b))
        Xs=np.stack([x.X for x in ok]) if ok else np.empty((0,K,cx.n_edges))
        base=ok[0]
        z=base.alpha.reshape(-1)
        Hnum=analytic_hessian_alpha(cost, base.X, hs.H)
        ev=np.linalg.eigvalsh(Hnum)

        pos=ev[ev>1e-14]
        cond=float(pos.max()/pos.min()) if len(pos) else float('inf')
        summaries.append(dict(scale=scale,seed=seed,n_starts=len(starts),n_success=len(ok),beta_1=b,
            objective_rel_range=float((objs.max()-objs.min())/max(abs(np.median(objs)),1e-15)) if len(objs) else np.nan,
            max_alpha_delta=float(np.max(np.linalg.norm(alphas-alphas[0],axis=(1,2)))) if len(ok) else np.nan,
            max_X_delta=float(np.max(np.linalg.norm(Xs-Xs[0],axis=(1,2)))) if len(ok) else np.nan,
            max_capacity_violation=float(max(x.capacity_violation for x in ok)) if ok else np.nan,
            max_equality_violation=float(max(x.equality_violation for x in ok)) if ok else np.nan,
            hessian_min_eig=float(ev.min()),hessian_max_eig=float(ev.max()),hessian_cond_pos=cond))

pd.DataFrame(rows).to_csv(str(OUTPUT_DIR / 'r7_inner_stability_rows.csv'),index=False)
pd.DataFrame(summaries).to_csv(str(OUTPUT_DIR / 'r7_inner_stability_summary.csv'),index=False)
print(pd.DataFrame(summaries).to_string(index=False))
