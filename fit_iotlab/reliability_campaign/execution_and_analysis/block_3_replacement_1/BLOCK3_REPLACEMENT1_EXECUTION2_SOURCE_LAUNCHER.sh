#!/bin/sh
set -e

exec python3 -u '/home/root/shared/.iotlabsshcli/BLOCK3_REPLACEMENT1_TRIAL_EXECUTOR_PERSISTENT.py' \
    --source-log '/home/root/shared/reliability_v1_block3_replacement1_exec2_exp448571_source.log' \
    --ledger '/home/root/shared/reliability_v1_block3_replacement1_exec2_exp448571_source_ledger.csv' \
    --guard-dir '/home/root/shared/reliability_v1_block3_replacement1_exec2_exp448571_source_guards'
