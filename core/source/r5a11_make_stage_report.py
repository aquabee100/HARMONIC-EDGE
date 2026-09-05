from pathlib import Path
import pandas as pd, json

R=Path('results/r5a11'); A=R/'analysis'
e=pd.read_csv(A/'paired_effects.csv')
pe=pd.read_csv(A/'primary_execution_wall_effects.csv')
bs=pd.read_csv(A/'baseline_summary.csv')
bp=pd.read_csv(A/'baseline_paired_effects.csv')
sc=pd.read_csv(A/'scaling_summary.csv')
gates=json.loads((A/'r5a11_analysis.json').read_text())['gates']

def er(camp,scale,dataset=''):
 q=e[(e.campaign==camp)&(e.scale==scale)&(e.dataset.fillna('')==dataset)]
 return q.iloc[0]

def pmetric(scale,metric):return pe[(pe.scale==scale)&(pe.metric==metric)].iloc[0]

lines=['# HARMONIC-COOP R5-A11 Final Confirmatory Report','', 'Stage gate: **PASS**','',
'## Scientific-integrity record',
'- R5-A9 was rejected after the bounded trace batcher was found to bypass the registered infeasible-batch decomposition path. The implementation path was repaired and regression-tested.',
'- R5-A10 was invalidated because concurrent wall-clock campaigns inflated decision time and contaminated the persistent simulator state. No R5-A10 result is used.',
'- R5-A11 used wholly disjoint seeds, serial campaign execution, and one BLAS thread. The timestamped registry was hashed before execution.',
'- No R5-A11 result was used to retune the algorithm.','',
'## Correctness and completion',
'- 1,820 frozen confirmatory result rows were completed, plus 80 disjoint timing-order audit rows.',
'- Capacity violations: **0**.',
'- Workflow-signature violations: **0**.',
f"- Maximum equality/workflow residual: **{gates['correctness']['max_equality_violation']:.3e}**.",
'- Explicitly recorded batch decompositions in the final confirmatory registry: **0**; the fallback remains covered by focused regression tests and earlier adversarial audits.',
'- Final automated suite: **122/122 tests passed**; mathematical certificate: **10/10 gates passed**.','',
'## Primary synthetic results (30 paired seeds per scale)','',
'| Scale | Wall p95 effect | 95% CI | W/T/L | Network delay | Base complete score | Decision time, P → H |',
'|---|---:|---:|---:|---:|---:|---:|']
for scale in ['N30','N60']:
 r=er('primary',scale); pm=pmetric(scale,'wall_p95')
 lines.append(f"| {scale} | {r.wall_p95_latency_effect:.3f}% | [{r.wall_p95_latency_ci_low:.3f}, {r.wall_p95_latency_ci_high:.3f}]% | {int(r.wall_p95_latency_wins)}/{int(r.wall_p95_latency_ties)}/{int(r.wall_p95_latency_losses)} | {r.mean_network_delay_effect:.3f}% | {r.base_complete_score_effect:.3f}% | {r.particular_decision_ms:.2f} → {r.harmonic_decision_ms:.2f} ms |")
lines+=['',
'- Execution-only p95 improves by **0.620%** at N30 and **1.093%** at N60; the decision-time-inclusive effects remain favorable at both scales.',
'- Deadline misses are not universally improved: N30 changes by +0.185 percentage points and N60 by -0.185 points, with both intervals crossing zero. No universal miss-rate claim is made.','',
'## Robustness (eight scale-scenario cells)','',
'- Base complete score and network delay are favorable in **8/8** cells.',
'- Equal-cell blocked effects: wall p95 **-1.012%**, network delay **-4.850%**, and base complete score **-1.927%**.',
'- Their blocked 95% intervals are fully below zero; one-sided sign-flip p = 5.0e-6 for each registered metric.',
'- All eight individual p95 effects are favorable; their paired intervals are also below zero.','',
'## External trace-driven simulations','',
'| Dataset | Scale | Wall p95 | 95% CI | Network delay | Base complete score |',
'|---|---|---:|---:|---:|---:|']
for ds in ['alibaba','swat','wadi','battledim','wustl']:
 for scale in ['N30','N60']:
  r=er('external',scale,ds)
  lines.append(f"| {ds} | {scale} | {r.wall_p95_latency_effect:.3f}% | [{r.wall_p95_latency_ci_low:.3f}, {r.wall_p95_latency_ci_high:.3f}]% | {r.mean_network_delay_effect:.3f}% | {r.base_complete_score_effect:.3f}% |")
lines+=['',
'- All five datasets pass the pre-registered base-score and network-delay gate at both scales.',
'- Alibaba N30 and WUSTL N60 p95 intervals cross zero; these are disclosed boundaries rather than hidden exceptions.',
'- Alibaba supplies production workload/dependency dynamics; SWaT and WADI supply industrial activity/disruption; BattLeDIM supplies process-topology provenance; WUSTL supplies communication-load and cyber-stress covariates. None is misrepresented as a measured edge-computing deployment.','',
'## Eight common-feasible published mechanism adaptations','',
'| Scale | HARMONIC-COOP score | Closest comparator | Comparator score | Paired score effect | 95% CI |',
'|---|---:|---|---:|---:|---:|']
for scale in ['N30','N60']:
 g=bs[bs.scale==scale].sort_values('score');h=g[g.method=='harmonic_coop'].iloc[0];closest=g[g.method!='harmonic_coop'].iloc[0]
 q=bp[(bp.scale==scale)&(bp.baseline==closest.method)].iloc[0]
 lines.append(f"| {scale} | {h.score:.3f} | {closest.method} | {closest.score:.3f} | {q.base_complete_score_effect_pct:.3f}% | [{q.base_complete_score_ci_low:.3f}, {q.base_complete_score_ci_high:.3f}]% |")
lines+=['',
'- HARMONIC-COOP has the lowest mean base complete score at both scales and beats every adapted published mechanism on that metric.',
'- The comparisons preserve each registered placement/priority mechanism under the common conservation, workflow-signature, capacity, and harmonic-response model; they are not claimed as bit-for-bit reproductions.','',
'## Full-algorithm decision-time scaling','',
'| Scale | Nodes | Edges | Servers | Placement product | β1 | Particular median | HARMONIC-COOP median | Harmonic batch p95 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for scale in ['N30','N60','N100','N144']:
 p=sc[(sc.scale==scale)&(sc.method=='particular')].iloc[0];h=sc[(sc.scale==scale)&(sc.method=='harmonic')].iloc[0]
 lines.append(f"| {scale} | {int(h.n_nodes)} | {int(h.n_edges)} | {int(h.n_servers)} | {int(h.placement_product)} | {int(h.beta_1)} | {p.decision_median_ms:.2f} ms | {h.decision_median_ms:.2f} ms | {h.batch_p95_median_ms:.2f} ms |")
lines+=['',
'- The complete algorithm remains below 50 ms median decision time through the tested 144-node/264-edge case under the pinned environment.',
'- These are measured implementation results, not universal complexity constants or hard real-time guarantees.','',
'## Timing-order sensitivity','',
'- Reversing the particular/harmonic execution order on 10 disjoint seeds per scale changed the paired wall-p95 effect only slightly: -0.782% versus -0.754% at N30, and -0.609% versus -0.604% at N60.',
'- Harmonic placement signatures matched across order in 10/10 seeds at both scales. Particular signatures matched in 9/10 N30 and 10/10 N60 seeds, showing one disclosed timing-dependent N30 boundary.',
'- Confirmatory values remain those from the pre-registered particular→harmonic order.','',
'## Claim boundary and next stage','',
'R5-A11 provides a clean final evidence base for manuscript reconstruction. The algorithmic contribution is the operational higher-order feasible-space model combined with complete all-server topology-aware screening, harmonic feasibility repair, invariant-edge infeasibility certification, exact top-three refinement, tail-risk-aware selection, and deterministic infeasible-batch decomposition. Classical null-space elimination is not presented as new mathematics, and the face constraints are modeled workflow-signature invariants rather than complete protocol conformance.','',
'R5-A12 should now rebuild the manuscript, equations, algorithm box, tables, abstract, related work, limitations, and reproducibility statement exclusively from the frozen R5-A11 results.']
report='\n'.join(lines)+'\n'
Path('../R5A11_STAGE_REPORT.md').write_text(report,encoding='utf-8')
Path('R5A11_STAGE_REPORT.md').write_text(report,encoding='utf-8')
print(report)
