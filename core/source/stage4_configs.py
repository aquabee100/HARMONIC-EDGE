"""Stage 4A deterministic published-baseline configuration."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib, json
from pathlib import Path

from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs

SCALES = ("N30", "N60")
LOAD = 1.2
OVERLAP = "high"
SEEDS = tuple(range(30))
METHODS = ("nearest_edge", "delay_greedy", "spbp_adapted", "cec_ca_matched")





PAPER_REFERENCES = {
    "spbp_adapted": {
        "title": "Joint Task Offloading and Routing in Wireless Multi-hop Networks Using Biased Backpressure Algorithm",
        "authors": "Z. Zhao, J. Perazzone, G. Verma, K. Chan, A. Swami, S. Segarra",
        "year": 2025,
        "scope": "whole-task matched adaptation of extended-graph SP-BP",
    },
    "cec_ca_matched": {
        "title": "Result and Congestion Aware Optimal Routing and Partial Offloading in Collaborative Edge Computing",
        "authors": "J. Zhang, Y. Liu, E. Yeh",
        "year": 2022,
        "scope": "whole-task, negligible-result-flow, graph-only objective-matched special case",
    },
}


def baseline_engine_kwargs() -> dict:
    kw = dict(engine_kwargs())
    kw["max_coordinate_passes"] = 0
    return kw


def config_payload() -> dict:
    return {
        "scales": SCALES,
        "load": LOAD,
        "overlap": OVERLAP,
        "seeds": SEEDS,
        "methods": METHODS,
        "engine": baseline_engine_kwargs(),
        "references": PAPER_REFERENCES,
    }


def config_hash() -> str:
    return hashlib.sha256(json.dumps(config_payload(), sort_keys=True).encode()).hexdigest()[:16]


def release_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    h = hashlib.sha256()
    files = sorted((root / "harmonic_coop").glob("*.py"))
    files += [root / "stage3_configs.py", root / "stage4_configs.py", root / "stage4_run.py", root / "stage4_analyze.py"]
    for p in files:
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
