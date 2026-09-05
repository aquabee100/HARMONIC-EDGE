from pathlib import Path
import os, sys, csv, json
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
from harmonic_coop.final_policy import r6_certified_policy_kwargs

def make_r7_engine(plant, kwargs, link_state, server_state):
    merged=dict(kwargs); merged.update(r6_certified_policy_kwargs('harmonic', time_budget_s=None))
    merged['routing_window']=kwargs['routing_window']; merged['precomputed_harmonic']=kwargs['precomputed_harmonic']; merged['backlog_cost']=kwargs['backlog_cost']
    return make_engine(plant,merged,link_state,server_state,candidate_pool=None)

stack=os.environ['R7_STACK_NAME']; out=Path(os.environ['R7_STACK_OUT']); rows=[]; spec=AuditSpec()
for regime in REGIMES:
    for seed in [900,901,902]:
        plant,tasks,kwargs,link_state,server_state=build_instance(spec,seed,regime)
        tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
        eng=make_r7_engine(plant,kwargs,link_state,server_state)
        b=eng.decide_batch(tasks)
        rows.append(dict(stack=stack,regime=regime,seed=seed,placement=';'.join(map(str,b.placement)),objective=float(b.objective),certified_optimal=int(b.certified_optimal),gap=float(b.certified_relative_gap),complete_evaluations=int(b.certified_complete_evaluations),expanded_nodes=int(b.certified_expanded_nodes),generated_nodes=int(b.certified_generated_nodes),pruned_by_bound=int(b.certified_pruned_by_bound),pruned_by_queue=int(b.certified_pruned_by_queue),pruned_by_invariant=int(b.certified_pruned_by_invariant),capacity_violation=float(b.capacity_violation),equality_violation=float(b.equality_violation)))
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(stack, len(rows), 'all optimal', all(r['certified_optimal'] for r in rows))
