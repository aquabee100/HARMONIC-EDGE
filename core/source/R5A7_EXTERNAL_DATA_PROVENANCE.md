# R5-A7 External Dataset Provenance and Claim Boundaries

## Alibaba Microservices 2021
- Inputs: frozen compact replay in `data/alibaba` generated from call-graph and
  resource partitions.
- Role: production service dependencies, chronological arrivals, and compute
  background dynamics.
- Not supplied: communication topology, link capacities, workflow faces,
  payloads, or deadlines.

## SWaT
- Inputs: 20 documented logical sensor/actuator workflows across 250
  chronological one-minute windows in `data/swat`.
- Role: industrial activity and operational/attack strata.
- Attack labels are post-hoc only and do not enter task generation or control.
- Not supplied: the modeled edge-computing communication network.

## WADI
- Inputs: `WADI_14days_new.csv`, `WADI_attackdataLABLE.csv`, and the published
  attack-time table. The adapter creates 60-second windows from sensor and
  actuator change magnitudes and retains 250 chronological/stratified windows.
- Role: independent water-distribution activity and disruption validation.
- Attack labels define only post-hoc strata; task emission and load use sensor
  and actuator values, not the label.
- Not supplied: the modeled edge-computing communication network.

## BattLeDIM / L-Town
- Inputs: 2019 SCADA flow, pressure, level, and leakage time series plus the
  EPANET `L-TOWN.inp` process network.
- The process network contains 785 nodes, 909 links, one connected component,
  ordinary cycle rank 125, and 34 sensor-annotated nodes.
- Role: hydraulic process-topology context and SCADA load/pressure transitions.
- The hydraulic topology is not asserted to be the physical communication
  topology. The offloading network remains a paired modeled edge network.

## WUSTL-IIoT-2021
- Inputs: flow timestamps, byte/rate/load, loss, jitter, duration, traffic type,
  and target label aggregated to one-minute windows.
- Role: realistic communication-load and cyber-stress covariates.
- The target label defines post-hoc strata only. Task load uses observed traffic
  metrics, not the target label.
- WUSTL is not used as evidence for workflow-face semantics.

## Common mapping
All three new adapters use a frozen deterministic mapping from four trace
feature groups to twelve logical workflow classes and then to the existing
engineer-registered modeled workflow faces. The mapping is method-independent,
uses no outcome information, and is identical for paired methods. The datasets
therefore test generalization of the offloading policy under external activity
and stress dynamics; they do not independently validate complete protocol
conformance or reconstruct an industrial communication network.
