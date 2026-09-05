from types import SimpleNamespace
from r5a11_metrics import base_realised_objective,total_tail_realised_objective
from harmonic_coop.final_policy import R5A8_TAIL_LATENCY_WEIGHT


def test_base_score_removes_only_registered_tail_term():
    b1=SimpleNamespace(realised_objective=12.0,decisions=(SimpleNamespace(latency=2.0),SimpleNamespace(latency=5.0)))
    b2=SimpleNamespace(realised_objective=7.0,decisions=(SimpleNamespace(latency=4.0),))
    assert total_tail_realised_objective([b1,b2]) == 19.0
    expected=19.0-R5A8_TAIL_LATENCY_WEIGHT*(5.0+4.0)
    assert base_realised_objective([b1,b2]) == expected
