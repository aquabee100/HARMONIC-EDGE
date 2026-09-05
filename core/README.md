# Core HARMONIC-EDGE implementation

The core implementation lives in `source/harmonic_coop`. The internal Python
package retains its historical `harmonic_coop` import name for compatibility.

`source/tests` contains the mathematical-contract, certified-search,
numerical-hardening, policy, baseline, and statistics tests. The complete core
suite contains 134 tests.

`experiments_r7` contains the current routing, topology, search, robustness,
packetization, and comparison drivers.
`experiments_r6/E2_objective_weight` contains the frozen objective-weight robustness campaign and its result records.
The frozen E2 label `energy_sensitive` corresponds to the load-sensitive profile used in the HARMONIC-EDGE presentation.
 `source` also retains earlier campaign
entry points used to produce the frozen result records under `source/results`.

## Run the core tests

```bash
cd core/source
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
pytest -q
```

For deterministic numerical runs, set BLAS/OpenMP thread counts to one.


`reference_outputs/ten_baselines` contains the complete frozen ten-baseline
result records. `reference_outputs/exact_search` separates the earlier timing
capture from the later equal-budget closure rerun.
