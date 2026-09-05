from __future__ import annotations

import itertools, sys, time
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd

CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))

from harmonic_coop import CellComplex, Plant, Task, harmonic_basis
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from harmonic_coop.multicommodity import CommodityDemand, particular_flows
from harmonic_coop.certified_numerics import verified_capacity_infeasible
from harmonic_coop.final_policy import r6_certified_policy_kwargs


class DuplicationEngine(DynamicHarmonicOffloadingEngine):
    """MRPD/FRER-style aggregate duplication: two copies per original payload.

    Node balance transports 2v from source to selected server.  Every registered
    duplication face has target c=0, so the two oriented redundant branches of
    each diamond have equal aggregate signed volume.  B2 therefore acts as a
    necessary redundancy-balance invariant, not complete packet semantics.
    """
    def _commodities(self, tasks, placement):
        out=[]
        for task, server in zip(tasks, placement):
            v=self._task_volume(task)
            b=np.zeros(self.plant.n_nodes)
            b[task.origin]-=2.0*v
            b[int(server)]+=2.0*v
            c=np.zeros(self.plant.cx.n_faces) if self.plant.cx.n_faces else None
            out.append(CommodityDemand(b=b,c=c,name=f'dup-task-{task.task_id}'))
        return out


def build_duplication_plant(seed:int) -> tuple[Plant, dict[int,int], dict[int,tuple[int,int,int,int]]]:
    rng=np.random.default_rng(71_000+seed)
    n=30
    source=0
    servers=list(range(1,7))


    relays={}
    edges=[]
    faces=[]
    server_face={}
    face_edge_ids={}
    next_node=7
    for fi,s in enumerate(servers):
        a,b=next_node,next_node+1; next_node+=2
        relays[s]=(a,b)


        diamond=[(source,a),(a,s),(source,b),(b,s)]
        base=len(edges); edges.extend(diamond)

        faces.append((source,a,s,b))
        server_face[s]=fi
        face_edge_ids[s]=(base,base+1,base+2,base+3)




    extras=list(range(19,30))
    for u,v in zip(extras[:-1],extras[1:]): edges.append((u,v))
    edges += [(source,19),(29,1),(20,2),(22,3),(24,4),(26,5),(28,6)]


    for s in servers[:-1]:
        a,_=relays[s]; a2,_=relays[s+1]
        edges.append((min(a,a2),max(a,a2)))
    edges += [(1,2),(2,3),(3,4),(4,5),(5,6)]


    seen=set(); ded=[]
    for e in edges:
        if e not in seen:
            seen.add(e); ded.append(e)
    edges=ded
    cx=CellComplex(n_nodes=n,edges=edges,faces=faces)
    cx.check_chain_complex()

    server_speed=np.full(n,0.45)
    server_speed[servers]=rng.uniform(1.15,1.85,size=len(servers))
    server_capacity=np.full(n,100.0)
    server_capacity[servers]=rng.uniform(55.0,78.0,size=len(servers))

    cap=np.full(cx.n_edges,2.2)


    for s in servers:
        eA1,eA2,eB1,eB2=face_edge_ids[s]
        cap[[eA1,eA2]]=rng.uniform(5.2,6.5)
        cap[[eB1,eB2]]=rng.uniform(3.0,4.0)

    if 24 < cx.n_edges:
        cap[24:]=rng.uniform(1.8,3.0,size=cx.n_edges-24)

    plant=Plant(cx=cx,server_speed=server_speed,server_capacity=server_capacity,
                link_capacity=cap,workflows=faces,gateways=[source],servers=servers)
    return plant,server_face,face_edge_ids


def build_tasks(plant:Plant,seed:int,n_tasks:int=9) -> list[Task]:
    rng=np.random.default_rng(81_000+seed)
    arrivals=np.sort(rng.uniform(0.0,7.0,size=n_tasks))
    med_speed=float(np.median(plant.server_speed[plant.servers]))
    med_cap=float(np.median(plant.link_capacity[:24]))
    tasks=[]
    for k,a in enumerate(arrivals):
        v=float(rng.uniform(0.38,0.70))
        stage_load=0.42*rng.uniform(0.8,1.5,size=4)
        data=np.array([v,0.65*v,0.45*v,0.30*v])

        expected_net=4.0*v/max(med_cap,1e-9)
        expected_comp=float(np.sum(stage_load))/max(med_speed,1e-9)
        deadline=float(a+1.30*(expected_net+expected_comp+0.55))
        tasks.append(Task(task_id=k,workflow_id=0,arrival=float(a),deadline=deadline,
                          stage_load=stage_load,data_size=data,origin=0))
    return tasks


def engine(plant:Plant,seed:int,*,exact=True) -> DuplicationEngine:
    kw=dict(batch_size=3,routing_window=1.5,candidate_pool=None,
            deadline_penalty=8.0,weight_network=0.25,weight_energy=0.02,
            backlog_cost=1.0,congestion_weight=1.0,control_fraction=0.0)
    kw.update(r6_certified_policy_kwargs('harmonic',timeline_mode='execution_only',time_budget_s=None if exact else 30.0))
    return DuplicationEngine(plant,solver_mode='harmonic',rng_seed=seed,
                             precomputed_harmonic=harmonic_basis(plant.cx),**kw)


def graph_plant(plant:Plant)->Plant:
    cx=CellComplex(n_nodes=plant.n_nodes,edges=list(plant.cx.edges),faces=[])
    return Plant(cx=cx,server_speed=plant.server_speed.copy(),server_capacity=plant.server_capacity.copy(),
                 link_capacity=plant.link_capacity.copy(),workflows=[],gateways=list(plant.gateways),servers=list(plant.servers))


def topology_certificate_batch(plant:Plant,tasks:list[Task], eng: DuplicationEngine):
    Hf=harmonic_basis(plant.cx).H
    gp=graph_plant(plant)
    Hg=harmonic_basis(gp.cx).H
    cap=np.asarray(plant.link_capacity)*eng.routing_window
    servers=list(plant.servers)
    hf=hg=both=harm_only=graph_only=0
    checked=0
    for assn in itertools.product(servers, repeat=len(tasks)):

        com=eng._commodities(tasks,assn)
        Xp=particular_flows(plant.cx,com)

        if np.all(np.sum(np.abs(Xp),axis=0) <= cap+1e-12):
            checked+=1; continue
        inf_f,_=verified_capacity_infeasible(Xp,Hf,cap,safety=0.0)
        inf_g,_=verified_capacity_infeasible(Xp,Hg,cap,safety=0.0)
        checked+=1
        hf+=int(inf_f); hg+=int(inf_g); both+=int(inf_f and inf_g)
        harm_only+=int(inf_f and not inf_g); graph_only+=int(inf_g and not inf_f)
    return dict(placements_checked=checked,harmonic_rejects=hf,graph_rejects=hg,
                both_reject=both,harmonic_only=harm_only,graph_only=graph_only,
                strength_ratio=(hf/hg if hg else np.inf))


def run(seed:int):
    plant,server_face,face_edges=build_duplication_plant(seed)
    tasks=build_tasks(plant,seed,n_tasks=3)
    H=harmonic_basis(plant.cx)
    face_eng=engine(plant,seed)
    t0=time.perf_counter(); batches=face_eng.run(tasks); tface=time.perf_counter()-t0

    gp=graph_plant(plant)
    graph_eng=engine(gp,seed)
    t0=time.perf_counter(); gbatches=graph_eng.run(tasks); tgraph=time.perf_counter()-t0

    rows=[]

    gd={d.task_id:d for b in gbatches for d in b.decisions}
    for b in batches:
        for d in b.decisions:
            g=gd[d.task_id]

            graph_res=float(np.linalg.norm(plant.cx.B2.T @ g.commodity_flow))
            reg_res=float(np.linalg.norm(plant.cx.B2.T @ d.commodity_flow))
            fi=server_face[d.server]

            eA1,eA2,eB1,eB2=face_edges[d.server]
            xa=d.commodity_flow[eA1]+d.commodity_flow[eA2]
            xb=d.commodity_flow[eB1]+d.commodity_flow[eB2]
            gxa=g.commodity_flow[eA1]+g.commodity_flow[eA2]
            gxb=g.commodity_flow[eB1]+g.commodity_flow[eB2]
            v=float(d.data_volume)
            graph_node_res=float(np.linalg.norm(gp.cx.B1 @ g.commodity_flow - graph_eng._commodities([tasks[d.task_id]],[g.server])[0].b))
            reg_node_res=float(np.linalg.norm(plant.cx.B1 @ d.commodity_flow - face_eng._commodities([tasks[d.task_id]],[d.server])[0].b))
            rows.append(dict(seed=seed,task=d.task_id,batch=b.batch_id,server=d.server,payload=v,graph_node_residual=graph_node_res,registered_node_residual=reg_node_res,
                             beta_1=H.beta_1,registered_residual=reg_res,
                             graph_only_residual=graph_res,
                             registered_assigned_face_imbalance=abs(xa-xb),
                             graph_assigned_face_imbalance=abs(gxa-gxb),
                             graph_branch_imbalance_over_payload=abs(gxa-gxb)/(2.0*max(v,1e-12)),
                             registered_deadline_hit=int(d.met_deadline),graph_deadline_hit=int(g.met_deadline)))

    cert=dict(placements_checked=0,harmonic_rejects=0,graph_rejects=0,both_reject=0,harmonic_only=0,graph_only=0,strength_ratio=float('nan'))
    summary=dict(seed=seed,n_nodes=plant.n_nodes,n_edges=plant.cx.n_edges,n_faces=plant.cx.n_faces,
                 beta_1=H.beta_1,registered_tasks=len(rows),registered_violations=sum(r['registered_residual']>1e-8 for r in rows),
                 graph_tasks=len(rows),graph_violations=sum(r['graph_only_residual']>1e-8 for r in rows),
                 max_registered_residual=max(r['registered_residual'] for r in rows),
                 median_graph_residual=float(np.median([r['graph_only_residual'] for r in rows])),
                 max_graph_residual=max(r['graph_only_residual'] for r in rows),
                 median_graph_assigned_face_imbalance=float(np.median([r['graph_assigned_face_imbalance'] for r in rows])),
                 registered_runtime_s=tface,graph_runtime_s=tgraph,
                 registered_closed=sum(int(b.certified_optimal) for b in batches),graph_closed=sum(int(b.certified_optimal) for b in gbatches),
                 n_batches=len(batches),**cert)
    return rows,summary


def main():
    allrows=[]; sums=[]
    for seed in range(10):
        rows,s=run(seed); allrows.extend(rows); sums.append(s)
        pd.DataFrame(allrows).to_csv(str(OUTPUT_DIR / 'r7_mrpd_duplication_rows.csv'),index=False)
        pd.DataFrame(sums).to_csv(str(OUTPUT_DIR / 'r7_mrpd_duplication_summary_by_seed.csv'),index=False)
        print('seed',seed,s,flush=True)
    df=pd.DataFrame(allrows); sd=pd.DataFrame(sums)
    agg={
        'seeds':len(sd),'tasks':len(df),'batches':int(sd.n_batches.sum()),
        'n_nodes':int(sd.n_nodes.iloc[0]),'n_edges':int(sd.n_edges.iloc[0]),'n_faces':int(sd.n_faces.iloc[0]),
        'beta_1':int(sd.beta_1.iloc[0]),
        'registered_violations':int((df.registered_residual>1e-8).sum()),
        'graph_violations':int((df.graph_only_residual>1e-8).sum()),
        'max_registered_residual':float(df.registered_residual.max()),
        'median_graph_residual':float(df.graph_only_residual.median()),
        'max_graph_residual':float(df.graph_only_residual.max()),
        'median_graph_assigned_face_imbalance':float(df.graph_assigned_face_imbalance.median()),
        'median_graph_branch_imbalance_over_payload':float(df.graph_branch_imbalance_over_payload.median()),
        'max_graph_node_residual':float(df.graph_node_residual.max()),
        'max_registered_node_residual':float(df.registered_node_residual.max()),
        'registered_batches_closed':int(sd.registered_closed.sum()),
        'graph_batches_closed':int(sd.graph_closed.sum()),
        'harmonic_rejects':int(sd.harmonic_rejects.sum()),'graph_rejects':int(sd.graph_rejects.sum()),
        'harmonic_only':int(sd.harmonic_only.sum()),'graph_only':int(sd.graph_only.sum()),
    }
    agg['certificate_strength_ratio']=agg['harmonic_rejects']/max(agg['graph_rejects'],1)
    pd.DataFrame([agg]).to_csv(str(OUTPUT_DIR / 'r7_mrpd_duplication_campaign_summary.csv'),index=False)
    print('\nAGG',agg)

if __name__=='__main__': main()
