# w-iLab.t adapter

Use the same common manifest and workload files as FIT IoT-LAB.

Recommended initial physical experiment:

- reserve Linux wireless nodes at w-iLab.2 for the controlled/interference-light run;
- configure a fixed Wi-Fi topology or application-level forwarding overlay;
- use iperf/ping to calibrate every physical edge in the manifest;
- run `harmonic_testbed.edge_worker` on candidate edge nodes;
- collect execution-only end-to-end task completion times;
- where available, add EnvEmu sensor power measurements.

After the controlled run, repeat on w-iLab.1 to expose the same workloads to a more
realistic office radio environment. A mobility experiment can be added only after
the static cross-testbed protocol is stable.

Keep physical and model measurements separate: the controller consumes calibrated
capacity/speed values, while measured execution latency/power are retained as
independent validation outcomes.
