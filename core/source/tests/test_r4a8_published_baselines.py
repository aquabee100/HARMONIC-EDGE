from __future__ import annotations
import json
from pathlib import Path
from harmonic_coop import (
    PUBLISHED_METHODS_R4A8, PublishedBaselineEngineR4A8,
    WorkflowConstrainedPublishedEngineR4A8, harmonic_basis, summarise_dynamic_run,
)
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs

ROOT=Path(__file__).resolve().parents[1]

def test_registry_contains_eight_unique_published_works():
 d=json.loads((ROOT/'R4A8_PUBLISHED_BASELINE_REGISTRY.json').read_text())
 assert len(d['baselines'])==8
 assert len({x['id'] for x in d['baselines']})==8
 assert len({x['doi'] for x in d['baselines']})==8
 assert tuple(x['id'] for x in d['baselines'])==PUBLISHED_METHODS_R4A8

def _case(cls,method):
 plant,hot=build_stage3_plant('N30',0);tasks=generate_stage3_tasks(plant,hot,'N30',1.2,'high',0);H=harmonic_basis(plant.cx)
 eng=cls(plant,published_mode=method,solver_mode='harmonic' if cls is WorkflowConstrainedPublishedEngineR4A8 else 'particular',rng_seed=0,precomputed_harmonic=H,adaptation_coordinate_passes=0,**engine_kwargs())
 b=eng.run(tasks);return summarise_dynamic_run(b,plant)

def test_native_adaptations_complete_and_preserve_capacity():
 for method in PUBLISHED_METHODS_R4A8:
  m=_case(PublishedBaselineEngineR4A8,method)
  assert m.n_tasks==18
  assert m.capacity_violations==0
  assert m.workflow_violations>0

def test_constrained_adaptations_complete_and_preserve_workflows():
 for method in PUBLISHED_METHODS_R4A8:
  m=_case(WorkflowConstrainedPublishedEngineR4A8,method)
  assert m.n_tasks==18
  assert m.capacity_violations==0
  assert m.workflow_violations==0
