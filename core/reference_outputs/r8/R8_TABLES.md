## Routing cost (R1.1)

| Scale | |E| | β1 | K | Iter. harm/full | ms/iter harm | ms/iter full | Basis ms | Particular ms | Recon µs | E2E speedup (incl. basis + particular) | Basis / one full solve |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G30 | 49 | 5 | 3 | 38/38 | 0.18 | 1.8 | 0.41 | 0.89 | 1.6 | 8.2× | 0.61% |
| G60_K2 | 104 | 8 | 2 | 31/31 | 0.20 | 4.5 | 1.49 | 2.33 | 1.7 | 14.0× | 1.08% |
| G60 | 104 | 8 | 3 | 60/62 | 0.20 | 12.1 | 1.52 | 3.50 | 1.7 | 41.2× | 0.23% |
| G60_K4 | 104 | 8 | 4 | 71/70 | 0.22 | 27.0 | 1.55 | 4.51 | 1.8 | 85.9× | 0.08% |
| G60_K6 | 104 | 8 | 6 | 102/112 | 0.26 | 114.4 | 1.63 | 7.42 | 2.1 | 325.5× | 0.01% |
| G100 | 180 | 8 | 3 | 48/48 | 0.24 | 62.7 | 4.69 | 12.89 | 2.3 | 105.2× | 0.16% |
| G144 | 264 | 10 | 2 | 35/35 | 0.27 | 61.1 | 12.16 | 14.47 | 2.2 | 57.8× | 0.55% |
| G225 | 420 | 12 | 4 | 89/89 | 0.50 | 3064.5 | 33.69 | 83.24 | 3.9 | 1672.5× | 0.01% |

Seeds per scale: 5; runs: 40.

## Component ablation (R1.5)

| K | Variant | n | Closed | Evals (med) | Time s (med) | ms/route (med) | Optimum found | Max gap % |
|---|---|---|---|---|---|---|---|---|
| 4 | Full HARMONIC-EDGE | 12 | 12/12 | 29.5 | 0.63 | 3.4 | 12/12 | 0.000 |
| 4 | - harmonic routing (full edge-space) | 12 | 12/12 | 29.5 | 2.29 | 28.1 | 12/12 | 0.000 |
| 4 | - topology-aware screening (graph-cycle bounds) | 12 | 12/12 | 39.5 | 0.63 | 6.5 | 12/12 | 0.000 |
| 4 | - all three (generic B&B, full routing) | 12 | 9/12 | 260.5 | 29.64 | 56.5 | 12/12 | 0.000 |
| 4 | - certified search (exhaustive enumeration) | 12 | 12/12 | 256.0 | 5.51 | 10.4 | 12/12 | 0.000 |
| 4 | Fast mode (no certified search) | 12 | – | – | 0.41 | 10.5 | 12/12 | 0.000 |
| 5 | Full HARMONIC-EDGE | 12 | 12/12 | 156.0 | 4.07 | 5.0 | 12/12 | 0.000 |
| 5 | - harmonic routing (full edge-space) | 12 | 12/12 | 156.0 | 24.23 | 72.0 | 12/12 | 0.000 |
| 5 | - topology-aware screening (graph-cycle bounds) | 12 | 12/12 | 206.0 | 3.40 | 7.6 | 12/12 | 0.000 |
| 5 | - all three (generic B&B, full routing) | 12 | 0/12 | 191.5 | 62.18 | 163.9 | 8/12 | 11.872 |
| 5 | - certified search (exhaustive enumeration) | 12 | 12/12 | 1024.0 | 42.57 | 20.6 | 12/12 | 0.000 |
| 5 | Fast mode (no certified search) | 12 | – | – | 6.10 | 20.9 | 11/12 | 2.513 |

- K=4, without harmonic routing: paired median routing-call ratio 8.56×, decision-time ratio 3.41×, extra evaluations 0.0% (medians of medians: 0.0%)
- K=4, without screening: paired median routing-call ratio 1.84×, decision-time ratio 1.26×, extra evaluations 15.9% (medians of medians: 33.9%)
- K=4: Certified evaluations vs exhaustive: 29.5 vs 256 (88.5% fewer)
- K=5, without harmonic routing: paired median routing-call ratio 14.24×, decision-time ratio 6.44×, extra evaluations 0.0% (medians of medians: 0.0%)
- K=5, without screening: paired median routing-call ratio 1.54×, decision-time ratio 0.97×, extra evaluations 18.3% (medians of medians: 32.1%)
- K=5: Certified evaluations vs exhaustive: 156.0 vs 1024 (84.8% fewer)
- Max relative gap of any closed variant to the exhaustive optimum: 0.0e+00.

## Smoothing parameter ε (R1.3)

| ε | withheld K=2 | withheld K=6 | obj dev (s=1) | withheld s=0.01 abs | withheld s=0.01 norm | solved s=0.01 abs | iters (med) | exact cap. viol. |
|---|---|---|---|---|---|---|---|---|
| 1e-03 | 3.5e-03 | 8.2e-03 | 8.4e-04 | 1.2 | 8.1e-03 | 25/30 | 31 | 0e+00 |
| 1e-04 | 2.6e-04 | 7.6e-04 | 9.6e-05 | 0.1 | 7.7e-04 | 30/30 | 48 | 0e+00 |
| 1e-05 | 2.0e-05 | 7.3e-05 | 1.0e-05 | 0.0081 | 6.8e-05 | 30/30 | 68 | 0e+00 |
| 1e-06 | 2.1e-06 | 7.5e-06 | 1.1e-06 | 0.00071 | 6.1e-06 | 30/30 | 76 | 0e+00 |
| 1e-07 | 1.9e-07 | 7.7e-07 | 8.3e-07 | 7.3e-05 | 2.1e-07 | 30/30 | 93 | 0e+00 |

Routing instances per policy and ε: 90. Decision level: 120/120 runs keep the ε=1e-5 placement; 120/120 closed; max objective change 0.016% for ε≤1e-4 and 0.189% overall.

## Non-grid topologies (R2.2)

| Family | Inst. | Nodes | Links | β1 | Basis ms | Route speedup | Cert. closed | Cert. evals | Generic closed | Generic evals | Fast optimal | Fast max gap % | Baselines W/T/L (feasible only) | Baseline placements infeasible | Native viol./returned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GENIND-S | 10 | 59-79 | 65-87 | 2-5 | 0.82 | 104× | 10/10 | 14.0 | 10/10 | 261.0 | 9/10 | 0.66 | 33/7/0 | 0 | 38/38 |
| GENIND-L | 12 | 96-120 | 107-131 | 5-8 | 2.17 | 383× | 12/12 | 8.5 | 12/12 | 260.5 | 12/12 | 0.00 | 43/5/0 | 0 | 46/46 |
| Ring-of-rings | 12 | 40-48 | 48-56 | 4-4 | 0.55 | 49× | 12/12 | 8.0 | 12/12 | 261.0 | 10/12 | 11.76 | 44/2/0 | 2 | 47/47 |
| Mesh-40 | 12 | 40-40 | 78-98 | 12-18 | 0.97 | 107× | 12/12 | 12.5 | 9/12 | 249.0 | 12/12 | 0.00 | 44/4/0 | 0 | 48/48 |
| Mesh-70 | 11 | 70-70 | 145-161 | 23-28 | 2.77 | 394× | 11/11 | 10.0 | 7/11 | 226.0 | 11/11 | 0.00 | 32/12/0 | 0 | 44/44 |
| GeNESIS-SWaT | 5 | 143-143 | 166-166 | 6-6 | 4.03 | 1042× | 5/5 | 13.0 | 0/5 | 67.0 | 5/5 | 0.00 | 8/0/0 | 12 | 8/8 |
| GeNESIS-EPIC | 8 | 101-101 | 113-113 | 7-7 | 1.57 | 224× | 8/8 | 6.0 | 0/8 | 101.5 | 7/8 | 0.13 | 17/1/0 | 14 | 18/18 |
| GeNESIS-SWaT-rings | 4 | 215-215 | 238-238 | 6-6 | 9.52 | 2959× | 4/4 | 4.5 | 0/4 | 59.0 | 3/4 | no solution in 1 | 4/2/0 | 10 | 6/6 |
| GeNESIS-SWaT-mixed | 1 | 199-204 | 206-213 | 2-3 | 8.16 | 3797× | 1/1 | 82.0 | 0/1 | 243.0 | 1/1 | 0.00 | 4/0/0 | 0 | 4/4 |
| GeNESIS-EPIC-deep | 3 | 197-197 | 233-233 | 7-7 | 7.12 | 2990× | 3/3 | 28.0 | 0/3 | 57.0 | 2/3 | 0.13 | 5/0/0 | 7 | 4/4 |
| GeNESIS-EPIC-wide | 4 | 125-125 | 143-143 | 10-10 | 2.38 | 546× | 4/4 | 3.5 | 0/4 | 79.0 | 3/4 | 0.27 | 4/1/0 | 11 | 5/5 |

Instances skipped because the intact batch is certified infeasible: {'GENIND-S': 2, 'GeNESIS-EPIC-deep': 1, 'GeNESIS-SWaT': 3, 'GeNESIS-SWaT-mixed': 3, 'Mesh-70': 1}.

## Topology characterisation (R2.2)

| Family | Plants | Distinct link structures | Nodes | Links | Registered (rank B2) | Cycle rank | β1 | Bridges | Bridge share % |
|---|---|---|---|---|---|---|---|---|---|
| GENIND-S | 6 | 6 | 59-79 | 65-87 | 1-4 | 3-9 | 2-5 | 33-54 | 51-76 |
| GENIND-L | 6 | 6 | 96-120 | 107-131 | 2-7 | 8-13 | 5-8 | 59-83 | 52-67 |
| Ring-of-rings | 6 | 6 | 40-48 | 48-56 | 5 | 9 | 4 | 11-15 | 22-27 |
| Mesh-40 | 6 | 6 | 40 | 78-98 | 27-41 | 39-59 | 12-18 | 4-10 | 5-13 |
| Mesh-70 | 6 | 6 | 70 | 145-161 | 53-64 | 76-92 | 23-28 | 6-8 | 4-6 |
| GeNESIS-SWaT | 4 | 1 | 143 | 166 | 18 | 24 | 6 | 83 | 50-50 |
| GeNESIS-EPIC | 4 | 1 | 101 | 113 | 6 | 13 | 7 | 61 | 54-54 |
| GeNESIS-SWaT-rings | 2 | 2 | 215 | 238 | 18 | 24 | 6 | 131 | 55-55 |
| GeNESIS-SWaT-mixed | 2 | 2 | 199-204 | 206-213 | 6-7 | 8-10 | 2-3 | 166-169 | 78-82 |
| GeNESIS-EPIC-deep | 2 | 1 | 197 | 233 | 30 | 37 | 7 | 109 | 47-47 |
| GeNESIS-EPIC-wide | 2 | 1 | 125 | 143 | 9 | 19 | 10 | 72 | 50-50 |

Ranges over the generated members (seeds 1-6) or stored GeNESIS plants.

## Failures, optimizer level (R2.1)

| Plant | Failure | Events | Disrupted | Rebuild ms (med) | Re-route ok | Re-route ms (med) | Re-route = optimum | Re-decide ok | Re-decide s (med) |
|---|---|---|---|---|---|---|---|---|---|
| GENIND-S | 1 link | 40 | 79% | 0.98 | 36/40 | 8.0 | 30 | 36/40 | 0.22 |
| GENIND-S | 2 links | 25 | 93% | 0.93 | 23/25 | 7.3 | 16 | 23/25 | 0.21 |
| GENIND-S | server node | 15 | 91% | 0.96 | – | – | – | 12/15 | 0.16 |
| GeNESIS-EPIC | 1 link | 32 | 41% | 1.62 | 32/32 | 2.7 | 30 | 32/32 | 0.23 |
| GeNESIS-EPIC | 2 links | 20 | 58% | 1.66 | 20/20 | 2.5 | 19 | 20/20 | 0.20 |
| GeNESIS-EPIC | server node | 12 | 33% | 1.66 | – | – | – | 12/12 | 0.17 |
| GeNESIS-SWaT | 1 link | 32 | 33% | 3.52 | 32/32 | 2.6 | 32 | 32/32 | 0.29 |
| GeNESIS-SWaT | 2 links | 20 | 48% | 3.52 | 20/20 | 2.4 | 20 | 20/20 | 0.26 |
| GeNESIS-SWaT | server node | 12 | 33% | 3.61 | – | – | – | 12/12 | 0.23 |
| Grid S16 | 1 link | 48 | 99% | 0.30 | 48/48 | 6.1 | 31 | 48/48 | 0.18 |
| Grid S16 | 2 links | 30 | 100% | 0.27 | 29/30 | 6.3 | 20 | 29/30 | 0.18 |
| Grid S16 | server node | 18 | 98% | 0.30 | – | – | – | 18/18 | 0.13 |

Instances skipped (intact batch infeasible): 1.

## Recovery guarantees and transit switches (R2.1)

| Failure | Events | Strict | Degraded (merged rings) | Connectivity only | Not recovered | By re-routing | By re-decision | Basis rebuild ms (med) | Re-route ms (med) |
|---|---|---|---|---|---|---|---|---|---|
| link (1 or 2) | 247 | 72 | 25 | 143 | 7 | 240 | 0 | 0.89 | 3.74 |
| server node | 57 | 46 | 0 | 8 | 3 | 0 | 54 | 0.92 | – |
| transit switch | 57 | 11 | 0 | 45 | 1 | 56 | 0 | 0.92 | 3.81 |

Same events as the failure study (identical random stream) plus transit-switch failures.

## Failures in ns-3, relation-dropping recovery (R2.1)

| Plants | Policy | Failure events | Interrupted tasks | Interrupted delivered | Interrupted deadline met | All tasks delivered | All deadlines met | Recovery ms (med) | Tasks moved |
|---|---|---|---|---|---|---|---|---|---|
| GeNESIS-EPIC | none | 8 | 9 | 9 | 6 | 24/24 | 16/24 | – | 0 |
| GeNESIS-EPIC | redecide | 8 | 9 | 9 | 4 | 24/24 | 13/24 | 222.6 | 3 |
| GeNESIS-EPIC | reroute | 8 | 9 | 9 | 6 | 24/24 | 16/24 | 10.9 | 0 |
| GeNESIS-EPIC | static | 8 | 9 | 0 | 0 | 15/24 | 10/24 | – | 0 |
| GeNESIS-SWaT | none | 8 | 8 | 8 | 2 | 24/24 | 10/24 | – | 0 |
| GeNESIS-SWaT | redecide | 8 | 8 | 8 | 2 | 24/24 | 10/24 | 335.6 | 1 |
| GeNESIS-SWaT | reroute | 8 | 8 | 8 | 2 | 24/24 | 10/24 | 20.6 | 0 |
| GeNESIS-SWaT | static | 8 | 8 | 0 | 0 | 16/24 | 8/24 | – | 0 |
| S16 | none | 60 | 95 | 95 | 90 | 180/180 | 164/180 | – | 0 |
| S16 | redecide | 60 | 95 | 95 | 63 | 180/180 | 129/180 | 397.4 | 23 |
| S16 | reroute | 60 | 95 | 95 | 88 | 180/180 | 159/180 | 7.9 | 0 |
| S16 | static | 60 | 95 | 0 | 0 | 85/180 | 74/180 | – | 0 |

Instances skipped: 0.

## Failures in ns-3, implied-relation recovery (R2.1)

| Plants | Policy | Failure events | Interrupted tasks | Interrupted delivered | Interrupted deadline met | All tasks delivered | All deadlines met | Recovery ms (med) | Tasks moved |
|---|---|---|---|---|---|---|---|---|---|
| GeNESIS-EPIC | none | 8 | 9 | 9 | 6 | 24/24 | 16/24 | – | 0 |
| GeNESIS-EPIC | redecide | 8 | 9 | 9 | 4 | 24/24 | 13/24 | 205.1 | 3 |
| GeNESIS-EPIC | reroute | 8 | 9 | 9 | 6 | 24/24 | 16/24 | 10.4 | 0 |
| GeNESIS-EPIC | static | 8 | 9 | 0 | 0 | 15/24 | 10/24 | – | 0 |
| GeNESIS-SWaT | none | 8 | 8 | 8 | 2 | 24/24 | 10/24 | – | 0 |
| GeNESIS-SWaT | redecide | 8 | 8 | 8 | 2 | 24/24 | 10/24 | 277.0 | 1 |
| GeNESIS-SWaT | reroute | 8 | 8 | 8 | 2 | 24/24 | 10/24 | 19.8 | 0 |
| GeNESIS-SWaT | static | 8 | 8 | 0 | 0 | 16/24 | 8/24 | – | 0 |
| S16 | none | 60 | 95 | 95 | 90 | 180/180 | 164/180 | – | 0 |
| S16 | redecide | 60 | 95 | 95 | 66 | 180/180 | 132/180 | 361.4 | 24 |
| S16 | reroute | 60 | 95 | 95 | 88 | 180/180 | 159/180 | 6.6 | 0 |
| S16 | static | 60 | 95 | 0 | 0 | 85/180 | 74/180 | – | 0 |

Instances skipped: 0.

## Stochastic congestion (R2.1)

| Plants | ρ | Plan | Derate used | Draws | P(overload) | Repaired by recourse (all draws) | Repaired (overloaded draws) | Feasible placement exists (ref. draws) | Repaired given feasible (ref. draws) | Recourse gap % (mean) | Nominal obj. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GENIND-S | 0.1 | headroom | 0.025,0.05 | 300 | 0.51 | 0.66 | 0.32 | 0.70 | 1.00 | 0.03 | 33.57 |
| GENIND-S | 0.1 | nominal | 0 | 300 | 0.51 | 0.66 | 0.32 | 0.70 | 1.00 | 0.03 | 32.37 |
| GENIND-S | 0.2 | headroom | 0.025,0.1 | 300 | 0.74 | 0.45 | 0.25 | 0.53 | 1.00 | 0.25 | 34.07 |
| GENIND-S | 0.2 | nominal | 0 | 300 | 0.82 | 0.45 | 0.33 | 0.53 | 1.00 | 0.25 | 32.37 |
| GENIND-S | 0.3 | headroom | 0.0375,0.15 | 300 | 0.81 | 0.37 | 0.23 | 0.47 | 1.00 | 0.28 | 35.04 |
| GENIND-S | 0.3 | nominal | 0 | 300 | 0.92 | 0.37 | 0.32 | 0.47 | 1.00 | 0.28 | 32.37 |
| GeNESIS-EPIC | 0.1 | headroom | 0.025,0.05 | 400 | 0.33 | 0.78 | 0.32 | 0.80 | 0.97 | 4.14 | 81.60 |
| GeNESIS-EPIC | 0.1 | nominal | 0 | 400 | 0.56 | 0.49 | 0.09 | 0.80 | 0.62 | 0.00 | 72.96 |
| GeNESIS-EPIC | 0.2 | headroom | 0.025,0.05,0.1 | 400 | 0.55 | 0.48 | 0.05 | 0.60 | 0.75 | 0.31 | 83.57 |
| GeNESIS-EPIC | 0.2 | nominal | 0 | 400 | 0.87 | 0.19 | 0.06 | 0.60 | 0.17 | 0.01 | 72.96 |
| GeNESIS-EPIC | 0.3 | headroom | 0.0375,0.15 | 400 | 0.81 | 0.20 | 0.02 | 0.33 | 0.46 | 0.61 | 81.14 |
| GeNESIS-EPIC | 0.3 | nominal | 0 | 400 | 0.94 | 0.08 | 0.02 | 0.33 | 0.15 | 0.00 | 72.96 |
| GeNESIS-SWaT | 0.1 | headroom | 0.025,0.05 | 400 | 0.44 | 0.65 | 0.21 | 0.62 | 0.96 | 4.86 | 90.47 |
| GeNESIS-SWaT | 0.1 | nominal | 0 | 400 | 0.52 | 0.48 | 0.00 | 0.62 | 0.64 | 0.00 | 82.13 |
| GeNESIS-SWaT | 0.2 | headroom | 0.025,0.05,0.1 | 400 | 0.76 | 0.37 | 0.17 | 0.35 | 1.00 | 2.14 | 91.73 |
| GeNESIS-SWaT | 0.2 | nominal | 0 | 400 | 0.82 | 0.17 | 0.00 | 0.35 | 0.50 | 0.00 | 82.13 |
| GeNESIS-SWaT | 0.3 | headroom | 0.0375,0.15 | 400 | 0.89 | 0.14 | 0.03 | 0.25 | 0.70 | 1.44 | 89.47 |
| GeNESIS-SWaT | 0.3 | nominal | 0 | 400 | 0.93 | 0.07 | 0.00 | 0.25 | 0.40 | 0.00 | 82.13 |
| Grid S16 | 0.1 | headroom | 0.05 | 600 | 0.56 | 1.00 | 1.00 | 1.00 | 1.00 | 0.56 | 36.74 |
| Grid S16 | 0.1 | nominal | 0 | 600 | 0.58 | 1.00 | 1.00 | 1.00 | 1.00 | 0.56 | 34.85 |
| Grid S16 | 0.2 | headroom | 0.05,0.1 | 600 | 0.64 | 0.81 | 0.70 | 0.88 | 0.92 | 4.56 | 43.17 |
| Grid S16 | 0.2 | nominal | 0 | 600 | 0.82 | 0.65 | 0.57 | 0.88 | 0.74 | 11.86 | 34.85 |
| Grid S16 | 0.3 | headroom | 0.075,0.15 | 600 | 0.82 | 0.51 | 0.40 | 0.60 | 0.81 | 4.37 | 48.02 |
| Grid S16 | 0.3 | nominal | 0 | 600 | 0.92 | 0.33 | 0.27 | 0.60 | 0.47 | 7.49 | 34.85 |

Total draws: 10200; reference re-decisions (first 10 draws per setting): 1020. 'Derate used' lists the capacity derating actually applied (fallback when the derated batch is infeasible).

## Chance-constrained robust mode (R2.1)

| Plants | ρ | Plan | Instances | Draws | P(no feasible re-routing) | Deadlines met | Tasks deferred | P(committed routes overload) | Nominal obj. (mean) | Admissible / fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| Grid S16 | 0.1 | nominal | 6 | 600 | 0.00 | 1162/1800 (65%) | 0 | 0.51 | 19.03 | – |
| Grid S16 | 0.1 | headroom | 6 | 600 | 0.00 | 1162/1800 (65%) | 0 | 0.49 | 19.03 | – |
| Grid S16 | 0.1 | robust | 6 | 600 | 0.00 | 1162/1800 (65%) | 0 | 0.51 | 19.03 | 6/0 |
| Grid S16 | 0.2 | nominal | 6 | 600 | 0.31 | 692/1800 (38%) | 0 | 0.81 | 19.03 | – |
| Grid S16 | 0.2 | headroom | 6 | 600 | 0.21 | 758/1800 (42%) | 0 | 0.65 | 20.64 | – |
| Grid S16 | 0.2 | robust | 6 | 600 | 0.18 | 812/1800 (45%) | 0 | 0.67 | 21.66 | 4/2 |
| Grid S16 | 0.3 | nominal | 6 | 600 | 0.65 | 427/1800 (24%) | 0 | 0.90 | 19.03 | – |
| Grid S16 | 0.3 | headroom | 6 | 600 | 0.46 | 473/1800 (26%) | 0 | 0.79 | 22.49 | – |
| Grid S16 | 0.3 | robust | 6 | 600 | 0.57 | 449/1800 (25%) | 0 | 0.84 | 19.79 | 1/5 |
| GENIND-S | 0.1 | nominal | 3 | 300 | 0.35 | 450/900 (50%) | 104 | 0.52 | 18.01 | – |
| GENIND-S | 0.1 | headroom | 3 | 300 | 0.35 | 450/900 (50%) | 104 | 0.52 | 18.01 | – |
| GENIND-S | 0.1 | robust | 3 | 300 | 0.35 | 450/900 (50%) | 104 | 0.52 | 18.01 | 1/2 |
| GENIND-S | 0.2 | nominal | 3 | 300 | 0.54 | 457/900 (51%) | 163 | 0.83 | 18.01 | – |
| GENIND-S | 0.2 | headroom | 3 | 300 | 0.54 | 457/900 (51%) | 163 | 0.71 | 18.01 | – |
| GENIND-S | 0.2 | robust | 3 | 300 | 0.54 | 466/900 (52%) | 163 | 0.83 | 18.01 | 1/2 |
| GENIND-S | 0.3 | nominal | 3 | 300 | 0.62 | 452/900 (50%) | 185 | 0.90 | 18.01 | – |
| GENIND-S | 0.3 | headroom | 3 | 300 | 0.62 | 452/900 (50%) | 185 | 0.80 | 18.01 | – |
| GENIND-S | 0.3 | robust | 3 | 300 | 0.62 | 450/900 (50%) | 185 | 0.90 | 18.01 | 1/2 |
| GeNESIS (6 designs) | 0.1 | nominal | 6 | 600 | 0.43 | 0/1800 (0%) | 132 | 0.56 | 75.88 | – |
| GeNESIS (6 designs) | 0.1 | headroom | 6 | 600 | 0.29 | 0/1800 (0%) | 132 | 0.41 | 76.30 | – |
| GeNESIS (6 designs) | 0.1 | robust | 6 | 600 | 0.29 | 0/1800 (0%) | 132 | 0.41 | 76.30 | 3/3 |
| GeNESIS (6 designs) | 0.2 | nominal | 6 | 600 | 0.81 | 0/1800 (0%) | 284 | 0.87 | 75.88 | – |
| GeNESIS (6 designs) | 0.2 | headroom | 6 | 600 | 0.60 | 0/1800 (0%) | 284 | 0.67 | 76.30 | – |
| GeNESIS (6 designs) | 0.2 | robust | 6 | 600 | 0.68 | 0/1800 (0%) | 284 | 0.74 | 76.17 | 1/5 |
| GeNESIS (6 designs) | 0.3 | nominal | 6 | 600 | 0.89 | 0/1800 (0%) | 401 | 0.91 | 75.88 | – |
| GeNESIS (6 designs) | 0.3 | headroom | 6 | 600 | 0.81 | 0/1800 (0%) | 401 | 0.85 | 76.30 | – |
| GeNESIS (6 designs) | 0.3 | robust | 6 | 600 | 0.76 | 0/1800 (0%) | 401 | 0.78 | 76.17 | 1/5 |

Instances skipped (intact batch infeasible): 0.

## Robust mode, computational cost (R2.1/R1.1)

| Plants | Variant | Designs | Candidates P (med, range) | Scenario checks (med) | LP solves (med) | Time s (med) | Time s (p95) | Time s (max) |
|---|---|---|---|---|---|---|---|---|
| Grid S16 | full | 18 | 19 (6-50) | 7600 | 5638 | 17.2 | 34.3 | 35.4 |
| Grid S16 | early-stop | 18 | 19 (6-50) | 1110 | 954 | 2.9 | 14.1 | 18.8 |
| GENIND-S | full | 9 | 57 (47-62) | 22800 | 21450 | 81.6 | 107.7 | 107.7 |
| GENIND-S | early-stop | 9 | 57 (47-62) | 2237 | 1927 | 9.2 | 98.8 | 104.3 |
| GeNESIS (6 designs) | full | 18 | 22 (1-51) | 9000 | 5922 | 33.8 | 117.1 | 123.7 |
| GeNESIS (6 designs) | early-stop | 18 | 22 (1-51) | 873 | 518 | 2.9 | 21.2 | 75.2 |
| All | full | 45 | 24 (1-62) | 9600 | 8796 | 30.9 | 110.0 | 123.7 |
| All | early-stop | 45 | 24 (1-62) | 1239 | 940 | 4.6 | 73.8 | 104.3 |

K = 3, 64 placements before screening, N = 400 design scenarios, single thread.

## Robust mode, complete policy and non-certification (R2.1)

| subset | policy | cases | no recourse % | deadlines | mean objective |
|---|---|---|---|---|---|
| all 45 cases | nominal | 45 | 51.1 | 3640/13500 | 41.57 |
| all 45 cases | headroom | 45 | 41.7 | 3752/13500 | 42.41 |
| all 45 cases | robust | 45 | 42.9 | 3789/13500 | 42.15 |
| 19 certified cases | nominal | 19 | 19.7 | 2286/5700 | 29.63 |
| 19 certified cases | headroom | 19 | 4.7 | 2378/5700 | 30.69 |
| 19 certified cases | robust | 19 | 0.2 | 2435/5700 | 31.02 |
| 26 non-certified cases | nominal | 26 | 74.1 | 1354/7800 | 50.29 |
| 26 non-certified cases | headroom | 26 | 68.7 | 1374/7800 | 50.98 |
| 26 non-certified cases | robust | 26 | 74.1 | 1354/7800 | 50.29 |

Non-certified cases by cause: {'structural (proven)': 16, 'risk above target (statistical)': 10}.

## Robust mode, correlated and mismatched congestion (R2.1)

| Model | Policy | cases | no recourse % | deadlines | certified designs |
|---|---|---|---|---|---|
| U1 independent | headroom | 45 | 41.0 | 3748/13500 | – |
| U1 independent | nominal | 45 | 51.1 | 3644/13500 | – |
| U1 independent | robust (designed U1) | 45 | 42.4 | 3794/13500 | 19 |
| U1 independent | robust (designed true) | 45 | 42.4 | 3777/13500 | 19 |
| U2 cell (a=0.5) | headroom | 45 | 40.3 | 3985/13500 | – |
| U2 cell (a=0.5) | nominal | 45 | 51.1 | 3802/13500 | – |
| U2 cell (a=0.5) | robust (designed U1) | 45 | 43.7 | 3919/13500 | 19 |
| U2 cell (a=0.5) | robust (designed true) | 45 | 43.8 | 3903/13500 | 19 |
| U3 cell (a=0.9) | headroom | 45 | 39.4 | 3900/13500 | – |
| U3 cell (a=0.9) | nominal | 45 | 49.8 | 3719/13500 | – |
| U3 cell (a=0.9) | robust (designed U1) | 45 | 41.6 | 3865/13500 | 19 |
| U3 cell (a=0.9) | robust (designed true) | 45 | 41.6 | 3873/13500 | 19 |
| U4 backbone | headroom | 45 | 40.0 | 3766/13500 | – |
| U4 backbone | nominal | 45 | 50.5 | 3626/13500 | – |
| U4 backbone | robust (designed U1) | 45 | 41.8 | 3790/13500 | 19 |
| U4 backbone | robust (designed true) | 45 | 41.8 | 3800/13500 | 19 |
| U5 bursts | headroom | 45 | 43.6 | 3701/13500 | – |
| U5 bursts | nominal | 45 | 53.3 | 3602/13500 | – |
| U5 bursts | robust (designed U1) | 45 | 43.7 | 3727/13500 | 19 |
| U5 bursts | robust (designed true) | 45 | 43.7 | 3740/13500 | 19 |

Mean over cases of the per-case failure rate (100 fresh draws per case and model).

## Routing vs competitive solvers (R1.1)

| Instance | n | |E| | β1 | cycle rank | K | HARMONIC-EDGE ms | full IPM ms | cycle IPM ms | harmonic IPM ms | full dense SQP ms | sparse IPM / ours | dense / ours | cold ours ms | cold full IPM ms | iters ours/IPM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G30 | 5 | 49 | 5 | 20 | 3 | 9.6 | 4.4 | 4.8 | 3.2 | 79.0 | 0.47 | 10 | 10.5 | 16.9 | 38/12 |
| G60 | 5 | 104 | 8 | 45 | 3 | 13.6 | 11.9 | 15.3 | 9.3 | 806.3 | 0.88 | 59 | 16.7 | 25.9 | 57/13 |
| G60_K6 | 5 | 104 | 8 | 45 | 6 | 39.0 | 37.5 | 39.8 | 28.9 | 11719.7 | 1.06 | 319 | 42.2 | 52.0 | 112/14 |
| G100 | 5 | 180 | 8 | 81 | 3 | 13.6 | 25.1 | 27.2 | 18.5 | 3048.1 | 1.82 | 218 | 25.4 | 39.6 | 48/14 |
| G144 | 5 | 264 | 10 | 121 | 2 | 10.5 | 23.2 | 27.7 | 19.6 | 2207.8 | 2.19 | 210 | 32.2 | 37.0 | 35/15 |
| G225 | 5 | 420 | 12 | 196 | 4 | 51.3 | 194.7 | 480.9 | 106.1 | 290144.2 | 3.70 | 5388 | 127.6 | 215.6 | 88/16 |
| Mesh-70 | 5 | 151 | 25 | 82 | 4 | 117.7 | 25.6 | 24.4 | 133.6 | 19017.4 | 0.24 | 133 | 124.8 | 41.1 | 172/13 |
| GENIND-L | 5 | 113 | 6 | 12 | 4 | 18.6 | 13.0 | 8.9 | 24.7 | 2192.6 | 0.87 | 119 | 22.3 | 27.0 | 67/11 |
| GeNESIS-SWaT-mixed | 2 | 209 | 2.5 | 9 | 4 | 12.9 | 24.9 | 17.0 | 37.6 | 13679.9 | 2.00 | 1069 | 28.8 | 43.0 | 34/11 |
| GeNESIS-EPIC-wide | 2 | 143 | 10 | 19 | 4 | 32.4 | 18.9 | 13.3 | 38.2 | 7226.8 | 0.59 | 223 | 37.5 | 35.8 | 96/12 |

Same problem for every method; warm = per evaluation with topology preprocessing cached (conic solvers: Clarabel solve time only, excluding model construction, which favours them); cold = one evaluation with all preprocessing.

## Independent certificate audit (R1.5)

| Check | Result |
|---|---|
| Instances (distinct) | 65 |
| Complete placements enumerated | 17408 |
| Partial placements checked / lower-bound violations | 44625 / 0 |
| Infeasibility tests removing a feasible placement | 0 |
| Capacity LP rejecting a feasible complete placement | 0 |
| Optimality claims matching the exhaustive optimum | 55 / 55 |
| Reported interval contains the optimum | 55 / 55 |
| Infeasibility claims confirmed | 10 / 10 |
| Routing problems re-solved independently | 29320 |
| Reference solver unresolved (numerical) | 6 |
| Feasibility disagreements engine vs reference | 0 |
| Max relative routing-objective difference | 1.0e-04 |
| Max equality residual / capacity violation | 1.1e-14 / 1.5e-08 |

Grid exact-search instances (K=3,4 all 12; K=5 4), non-grid (GENIND-S, Ring-of-rings, Mesh-40, GeNESIS-SWaT, GeNESIS-EPIC; 3 members x 2 regimes, K=4) and all 10 instances reported infeasible.

## Complete decision with competitive routing engines (R1.1)

| Instances | Variant | n | closed | time s (med) | evaluations (med) | time / A (med) |
|---|---|---|---|---|---|---|
| S16 grid K=4 | A harmonic/SQP, Certified | 5 | 5 | 0.55 | 30 | 1.00 |
| S16 grid K=4 | B full/sparse IPM, Certified | 5 | 5 | 1.16 | 30 | 2.10 |
| S16 grid K=4 | C cycle/sparse IPM, Certified | 5 | 5 | 1.09 | 30 | 1.87 |
| S16 grid K=4 | D full/sparse IPM, generic B&B | 5 | 5 | 8.20 | 261 | 14.76 |
| S16 grid K=5 | A harmonic/SQP, Certified | 5 | 5 | 3.13 | 181 | 1.00 |
| S16 grid K=5 | B full/sparse IPM, Certified | 5 | 5 | 7.04 | 181 | 2.14 |
| S16 grid K=5 | C cycle/sparse IPM, Certified | 5 | 5 | 6.70 | 181 | 2.04 |
| S16 grid K=5 | D full/sparse IPM, generic B&B | 5 | 5 | 34.44 | 1026 | 11.02 |
| Mesh-70 K=4 | A harmonic/SQP, Certified | 5 | 5 | 2.79 | 10 | 1.00 |
| Mesh-70 K=4 | B full/sparse IPM, Certified | 5 | 5 | 2.40 | 10 | 0.85 |
| Mesh-70 K=4 | C cycle/sparse IPM, Certified | 5 | 5 | 2.45 | 10 | 0.83 |
| Mesh-70 K=4 | D full/sparse IPM, generic B&B | 5 | 4 | 23.11 | 253 | 8.17 |
| GeNESIS-SWaT-mixed K=4 | A harmonic/SQP, Certified | 1 | 1 | 10.80 | 82 | 1.00 |
| GeNESIS-SWaT-mixed K=4 | B full/sparse IPM, Certified | 1 | 1 | 17.50 | 81 | 1.62 |
| GeNESIS-SWaT-mixed K=4 | C cycle/sparse IPM, Certified | 1 | 1 | 14.99 | 81 | 1.39 |
| GeNESIS-SWaT-mixed K=4 | D full/sparse IPM, generic B&B | 1 | 1 | 32.41 | 258 | 3.00 |
| GeNESIS-EPIC-wide K=4 | A harmonic/SQP, Certified | 2 | 2 | 0.56 | 4 | 1.00 |
| GeNESIS-EPIC-wide K=4 | B full/sparse IPM, Certified | 2 | 2 | 0.65 | 4 | 1.22 |
| GeNESIS-EPIC-wide K=4 | C cycle/sparse IPM, Certified | 2 | 2 | 0.59 | 4 | 1.14 |
| GeNESIS-EPIC-wide K=4 | D full/sparse IPM, generic B&B | 2 | 2 | 45.84 | 260 | 88.94 |

Certified-infeasible instance(s): 1; times there: A harmonic/SQP, Certified: 0.28 s; B full/sparse IPM, Certified: 0.28 s; C cycle/sparse IPM, Certified: 0.28 s; D full/sparse IPM, generic B&B: 57.46 s.

## Certificate audit: placement scores and unresolved cases (R1.5)

| Check | Result |
|---|---|
| Instances / placements scored twice | 65 / 17408 |
| Feasibility disagreements engine vs reference | 0 |
| Reference unresolved after retry | 0 |
| Same optimal placement (feasible instances) | 55 / 55 |
| Max rel. J difference at the optimum | 1.3e-04 |
| Max rel. J difference over all placements | 4.5e-02 |
| Placements tied with the optimum (1e-6) | 0 |
| Smallest rel. gap optimum to runner-up | 6.1e-05 |

Reference: Clarabel on the full model, retried with tighter settings, then SCS.

## Policy-aware recovery (R2.1)

| policy | events | tasks_served | tasks_deferred | not_recoverable | unauthorised_relaxations | events_with_unauthorised | recovery_ms_median |
|---|---|---|---|---|---|---|---|
| unrestricted | 361 | 1050 | 0 | 33 | 225 | 181 | 10.3 |
| strict-only | 361 | 387 | 675 | 21 | 0 | 0 | 14.7 |
| policy-aware | 361 | 830 | 232 | 21 | 0 | 0 | 8.0 |

Tags: own workflow ring hard; rings sharing a link with a hard ring degradable; others best effort.

## Robust mode: simultaneous lower bounds, non-certified cases (R2.1)

| instance | seed | rho | P | N | min_lower_bound | all_above_eps |
|---|---|---|---|---|---|---|
| Grid S16 | 8110 | 0.3 | 12 | 2000 | 0.4442489008698588 | 1 |
| Grid S16 | 8111 | 0.2 | 6 | 2000 | 0.3556581509140263 | 1 |
| Grid S16 | 8111 | 0.3 | 6 | 2000 | 0.7345788220475002 | 1 |
| Grid S16 | 8113 | 0.2 | 9 | 2000 | 0.5735379315572315 | 1 |
| Grid S16 | 8113 | 0.3 | 9 | 2000 | 0.8263082521430822 | 1 |
| Grid S16 | 8114 | 0.3 | 26 | 2000 | 0.1859653726942478 | 1 |
| Grid S16 | 8115 | 0.3 | 29 | 2000 | 0.3254072353894419 | 1 |
| GeNESIS-EPICdeep | 637 | 0.2 | 24 | 2000 | 0.4949002610058677 | 1 |
| GeNESIS-EPICdeep | 637 | 0.3 | 24 | 2000 | 0.7461676836823462 | 1 |
| GeNESIS-SWaTrings | 821 | 0.2 | 12 | 2000 | 0.2273941807328184 | 1 |

Bonferroni over P candidates, one-sided 99% CP lower bounds, N=2000, exact capacities. min = 0.186.

