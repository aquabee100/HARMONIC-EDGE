from pathlib import Path
from time import perf_counter
import pandas as pd

from r5a1_screening_candidate_audit import AuditSpec, build_instance
from r6_m3_mechanism_campaign import (
    build_queue_stress, build_bridge_stress, r6_engine,
    exhaustive_oracle, batch_row,
)
import argparse as _argparse
from pathlib import Path as _Path


def _reject_precanonical(paths, allow_historical):
    """Refuse inputs marked PRE_CANONICAL_NOTICE.md.

    Those directories were produced before the canonical-response and oracle-map
    corrections; aggregating them would silently rebuild a stale dataset beside
    the current zero-gap results.
    """
    marked = []
    for q in paths:
        q = _Path(q)
        d = q if q.is_dir() else q.parent
        if (d / "PRE_CANONICAL_NOTICE.md").exists():
            marked.append(str(q))
    if marked and not allow_historical:
        raise SystemExit(
            "refusing to aggregate pre-canonical inputs:\n  "
            + "\n  ".join(marked)
            + "\n\nRegenerate with:\n"
            "  PYTHONPATH=. python r6_m3_mechanism_campaign.py "
            "--output-dir results/r6_m3_r6a9\n"
            "or pass --allow-historical to build a deliberately historical dataset."
        )
    return marked


_ap = _argparse.ArgumentParser(add_help=False)
_ap.add_argument("--allow-historical", action="store_true")
_ARGS, _ = _ap.parse_known_args()



root=Path('results/r6_m3_final_r6a9'); root.mkdir(parents=True,exist_ok=True)

files=[Path('results/r6_m3/r6_m3_standard_rows.csv'),Path('results/r6_m3_seed931/r6_m3_standard_rows.csv'),Path('results/r6_m3_seed932/r6_m3_standard_rows.csv')]
_reject_precanonical(files, _ARGS.allow_historical)
standard=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
standard.to_csv(root/'r6_m3_standard_rows.csv',index=False)


rows=[]
p,t,k,l,s,spec=build_queue_stress(960)
for name,use in [('Queue LP on',True),('Queue LP off',False)]:
    b=r6_engine(p,k,l,s,overrides={'certified_use_queue_lp':use}).decide_batch(t)
    rows.append(batch_row(b,family='queue_stress',variant=name,regime='queue_hall',seed=960,K=4,n_servers=4))
p,t,k,l,s,branches=build_bridge_stress(1030)
for name,use in [('Invariant certificate on',True),('Invariant certificate off',False)]:
    ov={'certified_bound_model':'zero','certified_use_invariant_certificate':use,'certified_use_queue_lp':False,'certified_use_greedy_warm_start':False,'certified_branching_rule':'fixed'}
    b=r6_engine(p,k,l,s,overrides=ov).decide_batch(t)
    r=batch_row(b,family='invariant_stress',variant=name,regime='bridge_capacity',seed=1030,K=3,n_servers=4)
    r['n_invariant_edges']=len(branches);rows.append(r)
stress=pd.DataFrame(rows);stress.to_csv(root/'r6_m3_certificate_stress_rows.csv',index=False)


rows=[]
for K in [3,4,5]:
    spec=AuditSpec(K=K,n_servers=4)
    p,t,k,l,s=build_instance(spec,1130,'tight')
    oracle=exhaustive_oracle(p,t,k,l,s)
    for name,ov in [
        ('HARMONIC-COOP',{}),
        ('Graph-relaxed B&B',{'certified_bound_model':'graph','certified_use_invariant_certificate':False}),
        ('Zero-bound B&B',{'certified_bound_model':'zero','certified_use_invariant_certificate':False,'certified_branching_rule':'fixed','certified_use_greedy_warm_start':False}),
    ]:
        b=r6_engine(p,k,l,s,overrides=ov).decide_batch(t)
        rows.append(batch_row(b,family='scaling',variant=name,regime='tight',seed=1130,oracle=oracle,K=K,n_servers=4))
scaling=pd.DataFrame(rows);scaling.to_csv(root/'r6_m3_scaling_rows.csv',index=False)


_reject_precanonical(['results/r6_m3_anytime/r6_m3_anytime_rows.csv'], _ARGS.allow_historical)
anytime=pd.read_csv('results/r6_m3_anytime/r6_m3_anytime_rows.csv')
anytime.to_csv(root/'r6_m3_anytime_rows.csv',index=False)
print('standard',standard.shape,'stress',stress.shape,'scaling',scaling.shape,'anytime',anytime.shape)
