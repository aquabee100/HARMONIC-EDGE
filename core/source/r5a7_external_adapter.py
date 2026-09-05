"""Frozen external-window trace adapter for WADI, BattLeDIM, and WUSTL-IIoT.

The source datasets provide chronological activity/stress covariates only.
They do not provide or reconstruct the edge-computing communication topology.
Attack/leak labels are retained for post-hoc strata and never enter task
selection, placement, routing, or objective values.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from harmonic_coop import Plant,Task
from stage5d_swat_adapter import BoundedBatchDynamicEngine

SALT='HCOOP-R5A7-EXTERNAL-20260727'

def unit_hash(s:str)->float:
    return int(hashlib.sha256((SALT+'|'+s).encode()).hexdigest()[:16],16)/16**16

@dataclass(frozen=True)
class ExternalTaskMeta:
    task_id:int;window_id:str;dataset:str;stratum:str;activity_score:float;stress_score:float;logical_workflow:int;face_id:int

@dataclass
class ExternalWindowCatalog:
    dataset:str
    windows:pd.DataFrame

    @classmethod
    def load(cls,folder:str|Path)->'ExternalWindowCatalog':
        folder=Path(folder);p=folder/'external_windows.csv'
        if not p.exists(): raise FileNotFoundError(p)
        d=pd.read_csv(p)
        req={'dataset','window_id','timestamp','stratum','activity_score','stress_score','g0_score','g1_score','g2_score','g3_score'}
        if not req.issubset(d.columns): raise RuntimeError(f'missing columns {req-set(d.columns)}')
        if len(d)<100: raise RuntimeError('external replay requires at least 100 windows')
        vals=d[['activity_score','stress_score','g0_score','g1_score','g2_score','g3_score']].to_numpy(float)
        if not np.isfinite(vals).all() or vals.min()<-1e-12 or vals.max()>1+1e-12: raise RuntimeError('scores outside [0,1]')
        dataset=str(d.dataset.iloc[0]);
        if not d.dataset.astype(str).eq(dataset).all(): raise RuntimeError('mixed datasets')
        return cls(dataset,d.reset_index(drop=True))

    def make_tasks(self,plant:Plant,demand_scale:float=1.0,task_rate:float=0.52,window_spacing_s:float=0.55):
        if demand_scale<=0: raise ValueError('demand_scale')
        server_set=set(plant.servers);median_speed=float(np.median(plant.server_speed[plant.servers]));median_link=float(np.median(plant.link_capacity))
        selected=[]
        covered=set()
        for i,row in self.windows.iterrows():
            activity=float(row.activity_score);stress=float(row.stress_score)
            probability=min(task_rate*(0.35+0.85*activity+0.35*stress),0.95)
            group=int(np.argmax([row.g0_score,row.g1_score,row.g2_score,row.g3_score]))
            variant=i%3;logical=3*group+variant
            if unit_hash(f'{self.dataset}|{row.window_id}')<probability:
                selected.append((i,row,logical,False));covered.add(logical)

        for logical in range(12):
            if logical in covered: continue
            group=logical//3;variant=logical%3
            cand=self.windows.iloc[np.arange(variant,len(self.windows),3)]
            if cand.empty: cand=self.windows
            score=cand[f'g{group}_score'].astype(float)+0.25*cand.activity_score.astype(float)
            idx=int(score.idxmax());selected.append((idx,self.windows.loc[idx],logical,True))
        selected.sort(key=lambda x:(x[0],x[2],x[3]))
        tasks=[];meta={}
        stage_weights=np.array([0.25,0.30,0.28,0.17],float)
        dataset_payload={'wadi':1.05,'battledim':0.95,'wustl':1.25}.get(self.dataset,1.0)
        dataset_compute={'wadi':1.0,'battledim':1.10,'wustl':0.9}.get(self.dataset,1.0)
        for i,row,logical,_floor in selected:
            activity=float(row.activity_score);stress=float(row.stress_score)
            face_id=logical%len(plant.workflows);face=plant.workflows[face_id]
            origin=next((int(v) for v in face if int(v) not in server_set),int(plant.gateways[0]))
            total_compute=demand_scale*dataset_compute*(0.65+1.15*activity+0.60*stress)
            payload=demand_scale*dataset_payload*(0.60+1.20*activity+1.00*stress)
            weights=np.roll(stage_weights,logical%4);stage_load=total_compute*weights/weights.sum();data_size=payload*np.array([1.0,0.82,0.58,0.36])
            arrival=float(i*window_spacing_s)
            expected=total_compute/max(median_speed,1e-9)+2.5*payload/max(median_link,1e-9)+0.45
            slack=1.85-0.45*stress+0.15*(logical%3)
            deadline=arrival+max(slack,1.05)*expected
            tid=len(tasks);tasks.append(Task(tid,face_id,arrival,float(deadline),stage_load.astype(float),data_size.astype(float),origin))
            meta[tid]=ExternalTaskMeta(tid,str(row.window_id),self.dataset,str(row.stratum),activity,stress,logical,face_id)
        if not tasks: raise RuntimeError('no external tasks')
        return tasks,meta
