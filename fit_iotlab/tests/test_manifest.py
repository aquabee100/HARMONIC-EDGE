import pytest
from harmonic_testbed.manifest import validate_manifest


def test_manifest_valid():
    validate_manifest({
        "nodes": [{"id":0},{"id":1},{"id":2},{"id":3}],
        "gateways": [0],
        "servers": [1,2,3],
        "edges": [[0,1],[1,2],[2,3],[3,0]],
        "workflows": [{"name":"w","loop":[0,1,2,3]}],
    })


def test_workflow_origin_must_be_gateway():
    with pytest.raises(ValueError):
        validate_manifest({
            "nodes": [{"id":0},{"id":1},{"id":2},{"id":3}],
            "gateways": [0],
            "servers": [1,2,3],
            "edges": [[0,1],[1,2],[2,3],[3,0]],
            "workflows": [{"name":"bad","loop":[1,2,3,0]}],
        })
