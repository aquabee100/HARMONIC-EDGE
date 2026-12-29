# Revision experiments (R8)

Experiments added during the revision phase. They use the unchanged
engine in `core/source`.

## Requirements

Python packages from `requirements.txt`, plus ns-3.47 for the packet-level runs.

ns-3: copy `ns3/ns3/harmonic-edge-replay.cc` and
`ns3/ns3/harmonic-edge-failure-replay.cc` into `scratch/` of ns-3.47, then

```bash
./ns3 configure --build-profile=optimized --enable-modules="core;network;internet;point-to-point;applications"
./ns3 build
```

## Run

```bash
cd core/experiments_r8
export NS3_DIR=/path/to/ns-3.47
export LD_LIBRARY_PATH=$NS3_DIR/build/lib
bash run_all_r8.sh $NS3_DIR/build/scratch/ns3.47-harmonic-edge-failure-replay-optimized
```

To run the final and audit steps separately:

```bash
bash run_final_r8.sh
bash run_audit3_r8.sh
```

These two scripts skip finished steps on a rerun. To repeat a step, delete its
`.done` file in `core/generated_outputs/r8/`.

Outputs go to `core/generated_outputs/r8/`. The last step of `run_all_r8.sh`
writes `R8_TABLES.md` from the CSV files. The outputs used in the paper are in
`core/reference_outputs/r8/`.

All runs are single-threaded and sequential. Timings were measured on a 2-vCPU
machine; absolute times will differ on other hardware.

## Scripts

| Script                                                      | Content                                                  | Comment |
| ----------------------------------------------------------- | -------------------------------------------------------- | ------- |
| `r8_complexity_timing.py`                                   | harmonic vs full routing cost                            | R1.1    |
| `r8_routing_baselines.py`                                   | sparse IPM and cycle-coordinate baselines                | R1.1    |
| `r8_search_solvers.py`                                      | complete search with each routing engine                 | R1.1    |
| `r8_component_ablation.py`                                  | component ablation                                       | R1.5    |
| `r8_certificate_audit.py`                                   | bound and certificate checks                             | R1.5    |
| `r8_certificate_followup.py`, `r8_certificate_optimum_J.py` | placement scores with an independent solver              | R1.5    |
| `r8_fallback_check.py`                                      | Certified decisions with and without the solver fallback | R1.5    |
| `r8_epsilon_sensitivity.py`                                 | smoothing parameter                                      | R1.3    |
| `r8_topologies.py`                                          | topology generators and GeNESIS loader                   | R2.2    |
| `r8_topology_generalization.py`, `r8_topology_analyze.py`   | non-grid evaluation                                      | R2.2    |
| `r8_topology_characterize.py`                               | topology statistics                                      | R2.2    |
| `r8_robustness.py`                                          | failures (part A), congestion (part B)                   | R2.1    |
| `r8_recovery_tiers.py`                                      | recovery classification                                  | R2.1    |
| `r8_recovery_policy.py`                                     | policy-aware recovery                                    | R2.1    |
| `r8_ns3_failure.py`                                         | ns-3 failure replay                                      | R2.1    |
| `r8_robust.py`                                              | robust planning mode                                     | R2.1    |
| `r8_robust_timing.py`                                       | robust planning cost                                     | R2.1    |
| `r8_robust_diagnose.py`, `r8_robust_simultaneous.py`        | non-certified cases                                      | R2.1    |
| `r8_robust_fallback.py`                                     | fallback variant                                         | R2.1    |
| `r8_robust_correlated.py`                                   | correlated congestion                                    | R2.1    |
| `r8_common.py`                                              | shared helpers                                           |         |
| `r8_make_tables.py`                                         | summary tables                                           |         |

`genesis_topologies/` holds the 16 GeNESIS plants (SWaT, EPIC and four
variants) with their configuration files and generator tags.

## Notes

- No public GENIND implementation was found; `genind()` follows the
  construction in Alrumaih and Alenazi (2023).
- GeNESIS: Bechtel et al. (2024), `pip install hses_genesis` (v1.2).
- Instances with no feasible placement are reported and excluded for all methods.
- Heuristic placements are re-scored with the same evaluator before comparison.
