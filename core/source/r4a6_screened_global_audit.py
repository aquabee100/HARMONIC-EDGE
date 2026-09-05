from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
from r4a5_global_placement_surrogate import (
    PLACEMENT_SPECS,PLACEMENT_REGIMES,build_small_instance,make_engine,
    enumerate_landscape,cached_coordinate_search,cached_pairwise_search,
)
from harmonic_coop.registered_environment import require_registered_environment

def main():
    require_registered_environment("r4a6_screened_global_audit.py")
    out=Path('results/r4a6'); out.mkdir(parents=True,exist_ok=True); rows=[]
    for spec in PLACEMENT_SPECS:
        for regime in PLACEMENT_REGIMES:
            for seed in spec.seeds:
                plant,tasks,kwargs,ls,ss=build_small_instance(spec,seed,regime)
                harmonic=make_engine(plant,kwargs,ls,ss,pairwise=True)
                particular=make_engine(plant,kwargs,ls,ss,pairwise=True); particular.solver_mode='particular'
                lh=enumerate_landscape(harmonic,tasks); lp=enumerate_landscape(particular,tasks)
                start,_=cached_coordinate_search(particular,tasks,lp)
                selected,_=cached_pairwise_search(particular,tasks,lp,start)
                optimum=min(lh,key=lambda p: lh[p].objective)
                gap=(lh[selected].objective-lh[optimum].objective)/max(abs(lh[optimum].objective),1e-12)
                rows.append({
                    'scale':spec.name,'regime':regime,'seed':seed,
                    'selected_placement':str(selected),'global_placement':str(optimum),
                    'hit_global':int(selected==optimum),'relative_score_gap':gap,
                    'extra_misses':lh[selected].misses-lh[optimum].misses,
                    'selected_p95_latency':lh[selected].p95_latency,
                    'global_p95_latency':lh[optimum].p95_latency,
                })
    with (out/'r4a6_screened_global_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    gaps=np.asarray([r['relative_score_gap'] for r in rows],float)
    report={
        'n_instances':len(rows),'global_hit_rate':float(np.mean([r['hit_global'] for r in rows])),
        'mean_relative_gap':float(np.mean(gaps)),'median_relative_gap':float(np.median(gaps)),
        'p95_relative_gap':float(np.quantile(gaps,0.95)),'max_relative_gap':float(np.max(gaps)),
        'extra_miss_cases':int(np.sum([r['extra_misses']>0 for r in rows])),
    }
    (out/'r4a6_screened_global_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
