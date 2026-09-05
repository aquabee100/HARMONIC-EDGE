from types import SimpleNamespace
import pytest

from stage5d_swat_adapter import BoundedBatchDynamicEngine
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def _engine(split: bool):
    eng = object.__new__(BoundedBatchDynamicEngine)
    eng.max_batch_span_s = 1.0
    eng.batch_size = 3
    eng.split_infeasible_batches = split
    eng._split_event_count = 0
    eng._max_split_depth = 0

    def decide(chunk):
        if len(chunk) > 1:
            raise InfeasibleBatchError("test infeasible group")
        return SimpleNamespace(split_depth=0, original_batch_size=0, task_ids=(chunk[0].task_id,))

    eng.decide_batch = decide
    return eng


def _tasks(n=3):
    return [SimpleNamespace(arrival=0.1 * i, task_id=i) for i in range(n)]


def test_bounded_batcher_applies_registered_split_rule():
    eng = _engine(True)
    out = eng.run(_tasks())
    assert [x.task_ids for x in out] == [(0,), (1,), (2,)]
    assert all(x.split_depth > 0 for x in out)
    assert all(x.original_batch_size == 1 for x in out)
    assert eng._split_event_count == 2
    assert eng._max_split_depth == 2


def test_bounded_batcher_raises_when_split_disabled():
    eng = _engine(False)
    with pytest.raises(InfeasibleBatchError):
        eng.run(_tasks())
