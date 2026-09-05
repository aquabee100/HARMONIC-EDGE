# Alibaba Microservices 2021 Slice — Independent Data Audit and Clean Replay Catalog

## Verdict

The extraction completed successfully and the archive is usable, but the original
`workflow_replay.csv` and `dependency_edges.csv` must **not** be used directly for
latency or workflow modelling.

The source trace deliberately records caller-side RPC/HTTP response time as a
positive value and provider-side response time as a negative value. The original
extractor summed both sides. Consequently, 1,253
of 2,000 workflow summaries have a negative total response time even
though negative latency is physically impossible.

This release repairs that problem without rescanning the 260 GB raw dataset.

## Source slice

- 30-minute window: 6:00–6:30 h of the 12-hour trace
- Reservoir-sampled workflows: 2,000
- Selected call rows: 38,244
- Selected service identifiers: 1,034
- Services with complete resource and RT/QPS coverage in the matched production cluster: 222
- Hosting nodes represented: 12,298
- Service/node resource samples: 60 time points at 30-second intervals
- RT/QPS samples: 30 time points at 60-second intervals

## Defects found in the raw extracted catalog

1. **Signed RT was misinterpreted.**
   - Negative call rows: 8,190
   - Workflows with negative summed RT: 1,253
   - The sign identifies the provider-side observation; it is not negative latency.

2. **Duplicate call records remain.**
   - Exact duplicate rows: 1,505
   - RPC/HTTP calls may appear from both caller and provider perspectives.

3. **Unknown proxy endpoints are common.**
   - `(?)` caller endpoints: 2,741
   - `(?)` downstream endpoints: 3,474
   - Empty inferred roots in the raw summary: 1,168

4. **Call-graph and resource coverage are from different scopes.**
   The call-graph trace spans several clusters, while the resource and RT/QPS
   tables cover one production cluster. Only 222 of the 1,034 extracted
   service identifiers have matched resource traces.

5. **Payload size is absent.**
   Payload bytes must not be inferred from response time.

6. **Alibaba does not provide operational IIoT 2-cells.**
   Recurring service triangles are not valid higher-order faces by themselves.

## Cleaning rules

The clean catalog:

- retains RPC and HTTP caller-side rows with nonnegative response time;
- requires both endpoints to have matched resource and RT/QPS coverage;
- removes self-loops and exact duplicates;
- retains one caller-side record per workflow/RPC identity;
- keeps the largest weakly connected component;
- requires at least three services and two dependency edges;
- preserves only directed acyclic workflow graphs;
- does not infer payload size;
- does not construct any B2 faces from Alibaba motifs.

## Clean catalog

- Usable workflows: 333
- Clean call edges: 940
- Resource-covered services used: 117
- DAG fraction: 1.000
- Representative Alibaba node profiles: 60

Workflow classes:

trace_workflow_class
medium_branched    175
small_branched      89
small_chain         55
large_branched       7
medium_chain         6
large_chain          1

## Correct role in HARMONIC-COOP

Alibaba should drive:

- empirical workflow arrival timing;
- workflow size, depth, and branching;
- service CPU/memory demand profiles;
- time-varying background compute utilization;
- RPC call-rate and response-time context.

Alibaba must **not** define:

- the IIoT communication topology;
- operational higher-order faces B2;
- payload bytes;
- industrial deadlines;
- link capacities.

Those remain frozen components of the IIoT replay protocol. Every Alibaba DAG is
mapped to a declared closed-loop IIoT workflow face; it is not itself converted
into a cell.

## Files

- `clean_workflow_catalog.csv`: cleaned workflow instances and structural features
- `clean_call_edges.csv`: caller-side resource-covered RPC/HTTP dependencies
- `clean_dependency_edges.csv`: aggregate clean dependencies
- `service_profiles.csv`: trace-derived service demand profiles
- `service_resource_timeseries.csv`: 60-point service resource traces
- `service_rtqps_timeseries.csv`: 30-point service call-rate/RT traces
- `representative_node_profiles.csv`: 60 representative hosting-node profiles
- `representative_node_timeseries.csv`: their 30-second background-load traces
- `cleaning_manifest.json`: machine-readable cleaning contract
- `prepare_alibaba_hcoop_replay.py`: reproducible cleaning script
