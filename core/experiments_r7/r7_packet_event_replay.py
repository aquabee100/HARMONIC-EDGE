from __future__ import annotations
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys, csv, math
import numpy as np
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
from harmonic_coop.final_policy import r6_certified_policy_kwargs

def make_r7_engine(plant, kwargs, link_state, server_state):
    merged=dict(kwargs); merged.update(r6_certified_policy_kwargs('harmonic', time_budget_s=None))
    merged['routing_window']=kwargs['routing_window']; merged['precomputed_harmonic']=kwargs['precomputed_harmonic']; merged['backlog_cost']=kwargs['backlog_cost']
    return make_engine(plant, merged, link_state, server_state, candidate_pool=None)

def packetized_edge_replay(flows, volumes, cap, link_available, decision_time, packets_per_volume):
    K,m=flows.shape
    last=np.full((K,m), decision_time, dtype=float)
    edge_end=np.full(m, decision_time, dtype=float)
    packet_count=0
    for e in range(m):
        amounts=np.abs(flows[:,e])
        if np.max(amounts)<=1e-14:
            edge_end[e]=max(float(link_available[e]), decision_time)
            continue
        chunks=[]
        rem=[]
        for k in range(K):
            if amounts[k]<=1e-14:
                chunks.append(0.0); rem.append(0); continue
            q=max(volumes[k]/packets_per_volume,1e-12)
            n=max(1,int(math.ceil(amounts[k]/q)))
            chunks.append(float(amounts[k]/n)); rem.append(n); packet_count += n
        t=max(float(link_available[e]), decision_time)
        while any(n>0 for n in rem):
            for k in range(K):
                if rem[k]<=0: continue
                t += chunks[k] / max(float(cap[e]),1e-12)
                rem[k]-=1; last[k,e]=t
        edge_end[e]=t
    hop=np.abs(flows)/np.maximum(volumes[:,None],1e-12)
    event_delay=np.sum(hop*np.maximum(last-decision_time,0.0),axis=1)
    return event_delay,last,edge_end,packet_count

def server_replay(tasks, placement, network_delay, decision_time, server_available, server_speed, task_compute):
    arr=np.asarray([t.arrival for t in tasks],float)
    nf=np.maximum(arr,decision_time)+network_delay
    temp=np.asarray(server_available,float).copy(); comp=np.zeros(len(tasks)); starts=np.zeros(len(tasks))
    for k,(task,s) in enumerate(zip(tasks,placement)):
        s=int(s); starts[k]=max(nf[k],temp[s],task.arrival); comp[k]=starts[k]+task_compute[k]/max(server_speed[s],1e-12); temp[s]=comp[k]
    return nf,starts,comp

rows=[]; spec=AuditSpec()
for regime in REGIMES:
  for seed in range(900,910):
    plant,tasks,kwargs,link_state,server_state=build_instance(spec,seed,regime)
    tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
    decision_time=max(float(t.arrival) for t in tasks)
    eng=make_r7_engine(plant,kwargs,link_state,server_state)
    batch=eng.decide_batch(tasks)
    flows=np.stack([d.commodity_flow for d in batch.decisions])
    vols=np.array([d.data_volume for d in batch.decisions],float)
    model_nd=np.array([d.network_delay for d in batch.decisions],float)
    model_comp=np.array([d.completion for d in batch.decisions],float)
    compute=np.array([d.compute_load for d in batch.decisions],float)
    deadlines=np.array([d.deadline for d in batch.decisions],float)
    for ppv in (16,64,256):
      ev_nd,last,edge_end,npack=packetized_edge_replay(flows,vols,np.asarray(plant.link_capacity,float),np.asarray(link_state,float),decision_time,ppv)
      nf,cs,ev_comp=server_replay(tasks,batch.placement,ev_nd,decision_time,np.asarray(server_state,float),np.asarray(plant.server_speed,float),compute)
      for k,d in enumerate(batch.decisions):
        rows.append(dict(regime=regime,seed=seed,packets_per_volume=ppv,task=k,placement=';'.join(map(str,batch.placement)),packet_count_batch=npack,
          model_network_delay=model_nd[k],event_network_delay=ev_nd[k],delay_ratio_event_over_model=ev_nd[k]/max(model_nd[k],1e-15),
          model_completion=model_comp[k],event_completion=ev_comp[k],completion_delta_event_minus_model=ev_comp[k]-model_comp[k],
          model_deadline_met=int(model_comp[k]<=deadlines[k]+1e-12),event_deadline_met=int(ev_comp[k]<=deadlines[k]+1e-12),
          model_objective=batch.objective,capacity_violation=batch.capacity_violation,equality_violation=batch.equality_violation,
          max_edge_finish=float(np.max(edge_end)),decision_time=decision_time))
with open(str(OUTPUT_DIR / 'r7_packet_event_rows.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print('rows',len(rows),'batches',len(REGIMES)*10)
