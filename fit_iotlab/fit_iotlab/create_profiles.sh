#!/usr/bin/env bash
set -euo pipefail
RSSI_PROFILE="${1:-harmonic_edge_rssi}"
POWER_PROFILE="${2:-harmonic_edge_power}"

iotlab-profile addm3 -n "$RSSI_PROFILE" -rssi -channels 11 -num 1 -rperiod 10
iotlab-profile addm3 -n "$POWER_PROFILE" -p dc -current -voltage -cpower -period 8244 -avg 4

echo "Created profiles: $RSSI_PROFILE and $POWER_PROFILE"
