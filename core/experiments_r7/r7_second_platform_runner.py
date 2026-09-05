
from __future__ import annotations
import argparse, csv, io, json, os, platform, sys, hashlib
from pathlib import Path
import numpy as np


def config_text():
    import scipy
    buf=io.StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        print('python',sys.version)
        print('platform',platform.platform())
        print('machine',platform.machine())
        print('processor',platform.processor())
        print('numpy',np.__version__)
        print('scipy',scipy.__version__)
        print('NUMPY_CONFIG')
        np.__config__.show()
        print('SCIPY_CONFIG')
        scipy.show_config()
    return buf.getvalue()

def sha256(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def analytic_hessian_alpha(cost, X, H):
    K,m=X.shape; beta=H.shape[1]; eps=cost.smooth_eps
    sabs=np.sqrt(X*X+eps**2); r=X/sabs; load=sabs.sum(axis=0)
    W=cost.commodity_linear if cost.commodity_linear is not None else np.zeros_like(X)
    Hess=np.zeros((K*beta,K*beta))
    for e in range(m):
        h=H[e,:]; hh=np.outer(h,h); D=cost.q[e]*np.outer(r[:,e],r[:,e])
        diag=(cost.q[e]*load[e]+cost.d[e]+W[:,e])*(eps**2/(sabs[:,e]**3))+cost.commodity_ridge
        D[np.diag_indices(K)] += diag
        for k in range(K):
            sk=slice(k*beta,(k+1)*beta)
            for j in range(K):
                sj=slice(j*beta,(j+1)*beta); Hess[sk,sj]+=D[k,j]*hh
    return 0.5*(Hess+Hess.T)

def write_csv(path, rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description='HARMONIC-COOP R7 independent-platform replication')
    ap.add_argument('--source-root',required=True,help='Path to R7 source directory containing harmonic_coop/')
    ap.add_argument('--output-dir',default='r7_second_platform_output')
    ap.add_argument('--n-starts',type=int,default=10)
    args=ap.parse_args()
    root=Path(args.source_root).resolve(); out=Path(args.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root))
    from harmonic_coop.hodge import harmonic_basis
    from harmonic_coop.multicommodity import solve_multicommodity_harmonic
    from harmonic_coop.final_policy import r6_certified_policy_kwargs
    from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem
    from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine

    (out/'STACK_CONFIG.txt').write_text(config_text())
    metadata={'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),
              'numpy':np.__version__}
    import scipy; metadata['scipy']=scipy.__version__
    metadata['thread_env']={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']}


    rows=[]; vectors={}
    for scale in ['G30','G60','G100']:
        spec=next(x for x in SCALING_SPECS if x.name==scale)
        for seed in [600,601,602]:
            cx, commodities, cost, capacity, Xp=build_problem(spec,seed); hs=harmonic_basis(cx); K=len(commodities); b=hs.beta_1
            rng=np.random.default_rng(seed+7000)
            starts=[np.zeros((K,b))]+[rng.normal(0,0.05,size=(K,b)) for _ in range(args.n_starts-1)]
            for i,a0 in enumerate(starts):
                sol=solve_multicommodity_harmonic(cx,commodities,cost,capacity,harmonic=hs,X_p=Xp,alpha0=a0,max_iter=1200,tol=1e-8)
                ev=np.linalg.eigvalsh(analytic_hessian_alpha(cost,sol.X,hs.H)) if i==0 and sol.success else None
                rows.append({'scale':scale,'seed':seed,'start':i,'success':int(sol.success),'objective':float(sol.objective),
                             'alpha_norm':float(np.linalg.norm(sol.alpha)),'capacity_violation':float(sol.capacity_violation),
                             'equality_violation':float(sol.equality_violation),'iterations':int(sol.iterations),'solve_s':float(sol.solve_time_s),
                             'beta_1':int(b),'hessian_min_eig':float(ev.min()) if ev is not None else '',
                             'hessian_cond_pos':float(ev[ev>1e-14].max()/ev[ev>1e-14].min()) if ev is not None and np.any(ev>1e-14) else ''})
                if i==0:
                    vectors[f'{scale}_{seed}_alpha']=sol.alpha; vectors[f'{scale}_{seed}_X']=sol.X; vectors[f'{scale}_{seed}_obj']=np.array(sol.objective)
    write_csv(out/'multistart_rows.csv',rows); np.savez(out/'zero_start_vectors.npz',**vectors)

    def make_r7_engine(plant, kwargs, link_state, server_state):
        merged=dict(kwargs); merged.update(r6_certified_policy_kwargs('harmonic', time_budget_s=None))
        merged['routing_window']=kwargs['routing_window']; merged['precomputed_harmonic']=kwargs['precomputed_harmonic']; merged['backlog_cost']=kwargs['backlog_cost']
        return make_engine(plant,merged,link_state,server_state,candidate_pool=None)

    exact=[]; spec=AuditSpec()
    for regime in REGIMES:
        for seed in [900,901,902]:
            plant,tasks,kwargs,link_state,server_state=build_instance(spec,seed,regime)
            tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
            batch=make_r7_engine(plant,kwargs,link_state,server_state).decide_batch(tasks)
            exact.append({'regime':regime,'seed':seed,'placement':';'.join(map(str,batch.placement)),'objective':float(batch.objective),
                          'certified_optimal':int(batch.certified_optimal),'gap':float(batch.certified_relative_gap),
                          'complete_evaluations':int(batch.certified_complete_evaluations),'expanded_nodes':int(batch.certified_expanded_nodes),
                          'generated_nodes':int(batch.certified_generated_nodes),'pruned_by_bound':int(batch.certified_pruned_by_bound),
                          'pruned_by_queue':int(batch.certified_pruned_by_queue),'pruned_by_invariant':int(batch.certified_pruned_by_invariant),
                          'capacity_violation':float(batch.capacity_violation),'equality_violation':float(batch.equality_violation)})
    write_csv(out/'exact_search_rows.csv',exact)
    metadata['multistart_rows']=len(rows); metadata['multistart_successes']=sum(r['success'] for r in rows)
    metadata['exact_rows']=len(exact); metadata['exact_optimal']=sum(r['certified_optimal'] for r in exact)
    (out/'METADATA.json').write_text(json.dumps(metadata,indent=2))

    manifest=[]
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name!='SHA256.txt': manifest.append(f'{sha256(f)}  {f.name}')
    (out/'SHA256.txt').write_text('\n'.join(manifest)+'\n')
    print(json.dumps(metadata,indent=2))
    print('Output:',out)

if __name__=='__main__': main()
