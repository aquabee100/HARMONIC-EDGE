# FIT IoT-LAB adapter

Recommended first deployment:

1. Reserve 8–16 nodes on one site.
2. Run FIT's radio-characterization workflow on the selected 802.15.4 nodes.
3. Parse `recv-logs.csv` with `parse_radio_characterization.py`.
4. Run the common CPU benchmark on Linux-capable candidate edge nodes.
5. Build the physical HARMONIC-EDGE `Plant` from those measurements.
6. Run the frozen certified controller.
7. Execute the selected placements physically and collect task latency/deadline logs.
8. Compare prediction versus physical measurement with `harmonic_testbed.analysis`.

The included `submit_a8_example.sh` is a starting template only; exact node selection
should be pinned after checking current availability and radio adjacency.

For stronger wireless-system validation, use the testbed's native 802.15.4
characterization/sniffer path and later move application payloads onto an actual
multi-hop 802.15.4 stack. Do not describe Ethernet-only A8 execution as wireless
routing validation.
