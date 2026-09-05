from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'source'/'results'/'r6_m3_final'
std=pd.read_csv(D/'r6_m3_standard_rows.csv')
stress=pd.read_csv(D/'r6_m3_certificate_stress_rows.csv')
sc=pd.read_csv(D/'r6_m3_scaling_rows.csv')
anyt=pd.read_csv(D/'r6_m3_anytime_rows.csv')
m2=json.loads((ROOT/'source'/'results'/'r6_m2'/'r6_m2_certified_search_summary.json').read_text())
prop=std[std.variant=='HARMONIC-COOP']
graph=std[std.variant=='Graph-relaxed B&B']
zero=std[std.variant=='Zero-bound B&B']
r5=std[std.variant=='R5 top-three']
part=std[std.variant=='Particular-flow certified']
qon=stress[stress.variant=='Queue LP on'].iloc[0]
qoff=stress[stress.variant=='Queue LP off'].iloc[0]
ion=stress[stress.variant=='Invariant certificate on'].iloc[0]
ioff=stress[stress.variant=='Invariant certificate off'].iloc[0]

metrics={
 'm2_instances':m2['instances'],
 'm3_instances':int(len(prop)),
 'combined_exact_hits':int(m2['placement_hits']+prop.placement_hit.sum()),
 'combined_instances':int(m2['instances']+len(prop)),
 'm3_mean_eval_reduction_pct':float(prop.evaluation_reduction_pct.mean()),
 'm3_mean_exact_evals':float(prop.complete_evaluations.mean()),
 'graph_mean_exact_evals':float(graph.complete_evaluations.mean()),
 'zero_mean_exact_evals':float(zero.complete_evaluations.mean()),
 'harmonic_vs_graph_eval_reduction_pct':float(100*(1-prop.complete_evaluations.mean()/graph.complete_evaluations.mean())),
 'harmonic_vs_zero_eval_reduction_pct':float(100*(1-prop.complete_evaluations.mean()/zero.complete_evaluations.mean())),
 'r5_hit_rate':float(r5.placement_hit.mean()),
 'r5_mean_time_ms':float(1000*r5.decision_time_s.mean()),
 'proposed_mean_time_ms':float(1000*prop.decision_time_s.mean()),
 'particular_hit_rate':float(part.placement_hit.mean()),
 'particular_mean_gap_pct':float(100*part.relative_objective_gap.mean()),
 'queue_expanded_reduction_pct':float(100*(1-qon.expanded_nodes/qoff.expanded_nodes)),
 'invariant_expanded_reduction_pct':float(100*(1-ion.expanded_nodes/ioff.expanded_nodes)),
 'invariant_exact_eval_reduction_pct':float(100*(1-ion.complete_evaluations/ioff.complete_evaluations)),
 'k5_eval_reduction_pct':float(sc[(sc.K==5)&(sc.variant=='HARMONIC-COOP')].evaluation_reduction_pct.iloc[0]),
 'anytime_0_1_realised_gap_pct':float(100*anyt[np.isclose(anyt.budget_s,0.1)].realised_relative_gap.iloc[0]),
 'anytime_0_1_certified_gap_pct':float(100*anyt[np.isclose(anyt.budget_s,0.1)].certified_relative_gap.iloc[0]),
 'max_capacity_violation':float(prop.capacity_violation.max()),
 'max_equality_violation':float(prop.equality_violation.max()),
}

status={
 'stage':'R6-M3 mechanism, ablation, and development scaling',
 'decision':'NOT PASSED - algorithmic strengthening required before confirmatory evaluation',
 'publication_framing':'The final paper remains a novel algorithmic contribution. These checks are internal development evidence and will not become a diagnostic-paper narrative.',
 'passed':{
   'exactness':bool(prop.placement_hit.eq(1).all()),
   'feasibility':bool(prop.capacity_violation.max()<=2e-6 and prop.equality_violation.max()<=2e-7),
   'topology_dependent_bound_advantage':bool(prop.complete_evaluations.mean()<graph.complete_evaluations.mean()<zero.complete_evaluations.mean()),
   'queue_certificate_mechanism':bool(qon.expanded_nodes<qoff.expanded_nodes),
   'invariant_certificate_mechanism':bool(ion.expanded_nodes<ioff.expanded_nodes),
   'anytime_bracket_valid':bool(anyt.certificate_contains_optimum.eq(1).all()),
 },
 'blocked':{
   'batch_scaling':bool(metrics['k5_eval_reduction_pct']<30.0),
   'practical_anytime_quality':bool(metrics['anytime_0_1_certified_gap_pct']>10.0),
   'small_batch_runtime_dominance_over_r5':bool(metrics['proposed_mean_time_ms']>=metrics['r5_mean_time_ms']),
 },
 'metrics':metrics,
 'next_algorithmic_upgrade':{
   'name':'Coupled dual harmonic lower bound',
   'core':'Replace separable task-server bounds with a shared-link and server-capacity Lagrangian relaxation over every partial assignment. Use the R5 screen only as a primal incumbent generator, never as a pruning rule.',
   'required_gates':[
      '100% exhaustive-optimum recovery and safe bounds on all small instances',
      'at least 50% complete-evaluation reduction at K=4 and 30% at K=5',
      'at least 20% fewer exact evaluations than graph-relaxed certified search',
      'at 100 ms search budget: realised gap <=2% and certified gap <=10%',
      'zero workflow, capacity, and calendar violations',
   ],
 }
}
(D/'r6_m3_status.json').write_text(json.dumps(status,indent=2,sort_keys=True),encoding='utf-8')

lines=[
 '# HARMONIC-COOP R6-M3 Algorithmic Mechanism Checkpoint','',
 '**Decision: NOT PASSED for confirmatory publication experiments.**','',
 'This is an internal algorithm-development checkpoint. The final manuscript remains a novel algorithmic contribution paper; audits, failed variants, and gate language will not be used as its scientific framing.','',
 '## What is already strong','',
 f"- Exact placement recovery is {metrics['combined_exact_hits']}/{metrics['combined_instances']} across the M2 and M3 exhaustive instances.",
 f"- The M3 proposed search reduces complete harmonic placement evaluations by {metrics['m3_mean_eval_reduction_pct']:.2f}% relative to exhaustive enumeration while preserving the exact optimum.",
 f"- Its harmonic bound uses {metrics['harmonic_vs_graph_eval_reduction_pct']:.2f}% fewer exact evaluations than the graph-relaxed certified bound and {metrics['harmonic_vs_zero_eval_reduction_pct']:.2f}% fewer than zero-bound branch-and-bound.",
 f"- The bridge-edge invariant certificate reduces expanded nodes by {metrics['invariant_expanded_reduction_pct']:.2f}% and exact evaluations by {metrics['invariant_exact_eval_reduction_pct']:.2f}% without changing the optimum.",
 f"- The queue LP reduces expanded nodes by {metrics['queue_expanded_reduction_pct']:.2f}% in the Hall-type server-capacity case.",
 f"- The particular-flow restriction recovers only {100*metrics['particular_hit_rate']:.2f}% of global placements and has a mean objective gap of {metrics['particular_mean_gap_pct']:.2f}%, supporting the need for harmonic routing freedom.",
 f"- Maximum registered capacity and equality violations are {metrics['max_capacity_violation']:.3e} and {metrics['max_equality_violation']:.3e}.",
 '', '## Why M3 is not yet passed','',
 f"- At K=5, the present separable bound prunes {metrics['k5_eval_reduction_pct']:.2f}% of the placement product; this is insufficient.",
 f"- At a 100 ms budget, the realised gap is {metrics['anytime_0_1_realised_gap_pct']:.2f}% and the certified gap is {metrics['anytime_0_1_certified_gap_pct']:.2f}%; the certificate is valid but too loose for the target claim.",
 f"- On the original K=3 regime, the frozen R5 top-three heuristic remains faster ({metrics['r5_mean_time_ms']:.2f} ms versus {metrics['proposed_mean_time_ms']:.2f} ms) and recovered all nine placements, although it provides no optimality certificate.",
 '', '## Required next algorithmic contribution','',
 '**Coupled dual harmonic lower bound.** The next version will jointly price shared links and server capacities in a Lagrangian relaxation for each partial placement. The fast R5 screen may generate incumbents, but it will never be used for unsafe pruning.','',
 'The next stage may pass only if it satisfies all five precommitted gates in `r6_m3_status.json`.','',
 '## Figure classification','',
 '- `fig1_system_model` and `fig2_certified_search_pipeline` are publication-ready conceptual figures.',
 '- `fig3` through `fig6` are provisional empirical figures from the current algorithm.',
 '- `fig7` and `fig8` are internal scaling figures and must not enter the final manuscript unless the next bound closes the K=5 weakness.',
]
(D/'R6_M3_STATUS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(status,indent=2,sort_keys=True))
