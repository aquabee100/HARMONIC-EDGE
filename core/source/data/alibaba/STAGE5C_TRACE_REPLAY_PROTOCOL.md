# HARMONIC-COOP Stage 5C — Pre-registered Alibaba Trace-Replay Protocol

## Purpose

Use Alibaba Microservices 2021 only for workload and background-load dynamics.
The experiment remains an IIoT cooperative-offloading study; Alibaba does not
supply the IIoT network, deadlines, payload bytes, link capacities, or operational
2-cells.

## Frozen data roles

### Trace-derived

- workflow arrival order and inter-arrival variation;
- number of services, dependency depth, and branching;
- per-service CPU and memory utilization;
- time-varying node CPU/memory background load;
- RPC call-rate and response-time context.

### IIoT replay-model inputs

- N30 and N60 plant communication topologies;
- operational closed-loop workflow faces B2;
- server/link capacities before background-load adjustment;
- payload-size classes;
- industrial deadline formula;
- HARMONIC-COOP algorithm and all solver parameters.

## Workflow mapping

Each clean Alibaba DAG is assigned to one existing operational IIoT workflow
face using only its precomputed class:

- small_chain
- small_branched
- medium_chain
- medium_branched
- large_chain
- large_branched

The mapping is deterministic and balanced across available faces. Alibaba
triangles and service cliques are never converted into B2 faces.

## Compute demand

For every service stage, CPU utilization is converted to a normalized compute
load using the empirical percentile among the 117 services in the clean catalog:

\[
\ell_s = \ell_{\min}+(\ell_{\max}-\ell_{\min})F_{\rm CPU}(u_s).
\]

The scale multiplier is fixed per offered-load condition and is applied equally
to every method.

## Background server load

The 60 representative Alibaba node traces supply 30-second CPU headroom:

\[
v_i(t)=v_i^{(0)}\max\{1-u_i(t),h_{\min}\}.
\]

Node profiles are assigned deterministically to IIoT servers. The same profile,
time alignment, and topology are used for all compared methods.

## Payload calibration

Alibaba does not contain message bytes. Payload is therefore not inferred from
response time.

Use the already validated IIoT payload profile as the central condition:

- small workflow: 1.00 normalized unit;
- medium workflow: 1.35 units;
- large workflow: 1.70 units.

Sensitivity controls multiply all values by 0.75 and 1.25. These values are
environment parameters, not algorithm parameters.

## Arrival replay

The 333 clean workflow arrival offsets are replayed in their observed order.
A single predeclared time-compression factor sets offered load. The primary
factor is chosen on validation seeds only to place the particular-flow baseline
near saturation. Test seeds never change it.

## Deadlines

Deadlines use the frozen IIoT formula based on expected compute and communication
service, not Alibaba cloud response time:

\[
D_u=A_u+\kappa\left(T^{\rm exp}_{u,\rm comp}
+T^{\rm exp}_{u,\rm net}+0.6\right).
\]

The same \(\kappa\) is used for all methods.

## Primary methods

1. workflow-feasible particular flow;
2. HARMONIC-COOP.

Graph-only relaxations are contextual because they violate B2 constraints.
Full-space exact optimization is used for spot checks.

## Confirmatory design

- scales: N30 and N60;
- methods: particular and harmonic;
- test seeds: 300--329;
- central payload condition plus two sensitivity controls;
- paired tasks, plants, background load, and initial state;
- no algorithm retuning.

## Primary endpoints

- p95 task latency;
- mean network delay.

## Secondary endpoints

- deadline-miss risk difference;
- mean latency;
- routing objective;
- workflow/capacity residuals;
- decision time;
- exact-oracle objective gap.

## Pass criteria

- zero capacity and workflow violations;
- maximum exact-oracle relative gap <= 1e-5;
- p95 latency superiority after multiplicity correction;
- mean network-delay superiority;
- failure noninferiority: upper 95% CI <= +1 percentage point;
- improvements present at both N30 and N60 in the central payload condition.

## Anti-leakage rule

No parameter is changed after observing seeds 300--329.
