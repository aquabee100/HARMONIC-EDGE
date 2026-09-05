"""R5-A11 objective reporting helpers.

The frozen R5-A8 policy selects actions with a conventional tail-risk term.
For clean scientific reporting we retain both the tail-aware selected score
and the original base complete score with that term removed.
"""
from __future__ import annotations
from collections.abc import Sequence
from harmonic_coop.dynamic_offloading import BatchDecision
from harmonic_coop.final_policy import R5A8_TAIL_LATENCY_WEIGHT


def total_tail_realised_objective(batches: Sequence[BatchDecision]) -> float:
    return float(sum(batch.realised_objective for batch in batches))


def base_realised_objective(batches: Sequence[BatchDecision]) -> float:
    total = 0.0
    for batch in batches:
        tail = max((decision.latency for decision in batch.decisions), default=0.0)
        total += float(batch.realised_objective) - R5A8_TAIL_LATENCY_WEIGHT * float(tail)
    return float(total)
