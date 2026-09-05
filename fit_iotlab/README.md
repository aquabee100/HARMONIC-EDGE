# HARMONIC-EDGE FIT IoT-LAB validation

This directory contains the physical-testbed harness, wireless firmware,
reliability-campaign executors, and analysis code used for the fixed multihop
route `17 -> 4 -> 8`.

The reliability campaign uses one source transmission per trial and no
application-layer retries. Three valid 50-transmission blocks are represented by
the campaign design and analysis material.

## Python tests

```bash
cd fit_iotlab
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
pytest -q
```

## Components

- `firmware/`: 802.15.4 multihop forwarding source and frozen ELF artifact.
- `harmonic_testbed/`: controller/testbed adapter and execution support.
- `scripts/`: campaign preparation, execution, and analysis utilities.
- `reliability_campaign/`: fixed campaign design and final executors.
- `tests/`: testbed-harness unit tests.

No testbed transmission is initiated by cloning, installing, or testing this
repository.
