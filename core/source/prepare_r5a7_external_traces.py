from __future__ import annotations
import argparse, csv, io, json, math, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment


def robust01(x):
    a=np.asarray(x,float)
    finite=np.isfinite(a)
    if not finite.any(): return np.zeros_like(a)
    lo,hi=np.nanpercentile(a[finite],[5,95])
    if not np.isfinite(lo): lo=0.0
    if not np.isfinite(hi) or hi<=lo+1e-12: return np.zeros_like(a)
    return np.clip((a-lo)/(hi-lo),0,1)

def even_select(df,n):
    if len(df)<=n: return df.copy()
    idx=np.unique(np.linspace(0,len(df)-1,n).round().astype(int))
    return df.iloc[idx].copy()

def finalize(df,out,dataset,n=250):
    df=df.sort_values('timestamp').reset_index(drop=True)
    if 'stratum' not in df: df['stratum']='unknown'

    groups=[]
    vals=list(df['stratum'].dropna().astype(str).unique())
    if len(vals)>1:
        quota=max(1,n//len(vals))
        for s in vals: groups.append(even_select(df[df.stratum.astype(str)==s],quota))
        sel=pd.concat(groups,ignore_index=True).drop_duplicates('timestamp').sort_values('timestamp')
        if len(sel)<n:
            rest=df[~df.timestamp.isin(sel.timestamp)]
            sel=pd.concat([sel,even_select(rest,n-len(sel))],ignore_index=True)
        sel=even_select(sel.sort_values('timestamp'),n)
    else: sel=even_select(df,n)
    for c in ['activity_raw','stress_raw','g0_raw','g1_raw','g2_raw','g3_raw']:
        if c not in sel: sel[c]=0.0
        sel[c.replace('_raw','_score')]=robust01(sel[c].to_numpy(float))
    sel['dataset']=dataset
    sel['window_id']=[f'{dataset}_{i:04d}' for i in range(len(sel))]
    cols=['dataset','window_id','timestamp','stratum','activity_score','stress_score','g0_score','g1_score','g2_score','g3_score']
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    sel[cols].to_csv(out,index=False)
    summary={'dataset':dataset,'n_windows':len(sel),'strata':sel.stratum.value_counts().to_dict(),
             'activity_range':[float(sel.activity_score.min()),float(sel.activity_score.max())],
             'stress_range':[float(sel.stress_score.min()),float(sel.stress_score.max())]}
    Path(out).with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))

def window_metrics(frame,prefix_groups=None):
    num=frame.select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan)
    if num.empty: return dict(activity_raw=0,stress_raw=0,g0_raw=0,g1_raw=0,g2_raw=0,g3_raw=0)
    arr=num.to_numpy(float)
    med=np.nanmedian(np.abs(arr),axis=0)+1.0
    dif=np.diff(arr,axis=0) if len(arr)>1 else np.zeros_like(arr)
    change=float(np.nanmean(np.abs(dif)/med))
    variation=float(np.nanmean(np.nanstd(arr,axis=0)/med))
    names=list(num.columns)
    stat=[i for i,n in enumerate(names) if any(k in n.upper() for k in ('STATUS','_CO','TARGET','LABEL'))]
    dynamic=float(np.nanmean(np.abs(dif[:,stat])>1e-9)) if stat and len(dif) else 0.0
    activity=change+0.5*variation+0.5*dynamic
    gs=[]
    groups=prefix_groups or [names[::4],names[1::4],names[2::4],names[3::4]]
    for grp in groups[:4]:
        ii=[names.index(n) for n in grp if n in names]
        gs.append(float(np.nanmean(np.nanstd(arr[:,ii],axis=0)/(np.nanmedian(np.abs(arr[:,ii]),axis=0)+1))) if ii else 0.0)
    while len(gs)<4:gs.append(0.0)
    return dict(activity_raw=activity,stress_raw=variation+dynamic,g0_raw=gs[0],g1_raw=gs[1],g2_raw=gs[2],g3_raw=gs[3])

def prepare_wadi(zip_path,out):
    rows=[]
    with zipfile.ZipFile(zip_path) as z:
        for name,is_attack in [('WADI_14days_new.csv',False),('WADI_attackdataLABLE.csv',True)]:
            with z.open(name) as raw:
                kwargs=dict(chunksize=60000,low_memory=False)
                if is_attack: kwargs['skiprows']=1
                leftover=None
                for chunk in pd.read_csv(raw,**kwargs):
                    chunk.columns=[str(c).strip() for c in chunk.columns]
                    if leftover is not None:
                        chunk=pd.concat([leftover,chunk],ignore_index=True);leftover=None
                    n=(len(chunk)//60)*60
                    if n==0:
                        leftover=chunk;continue
                    work=chunk.iloc[:n].copy();leftover=chunk.iloc[n:].copy() if n<len(chunk) else None
                    label_col=next((c for c in work.columns if 'attack' in c.lower()),None)
                    date_col=next((c for c in work.columns if c.lower()=='date'),work.columns[1])
                    time_col=next((c for c in work.columns if c.lower()=='time'),work.columns[2])
                    exclude={work.columns[0],date_col,time_col}
                    if label_col: exclude.add(label_col)
                    cols=[c for c in work.columns if c not in exclude]
                    X=work[cols].apply(pd.to_numeric,errors='coerce').to_numpy(float).reshape(-1,60,len(cols))
                    med=np.nanmedian(np.abs(X),axis=1)+1.0
                    D=np.diff(X,axis=1)
                    change=np.nanmean(np.abs(D)/med[:,None,:],axis=(1,2))
                    variation=np.nanmean(np.nanstd(X,axis=1)/med,axis=1)
                    stat=np.array([any(k in c.upper() for k in ('STATUS','_CO')) for c in cols])
                    dynamic=np.nanmean(np.abs(D[:,:,stat])>1e-9,axis=(1,2)) if stat.any() else np.zeros(len(X))
                    def gscore(mask):
                        if not np.any(mask): return np.zeros(len(X))
                        return np.nanmean(np.nanstd(X[:,:,mask],axis=1)/(np.nanmedian(np.abs(X[:,:,mask]),axis=1)+1),axis=1)
                    masks=[np.array([c.startswith('1_') for c in cols]),np.array([c.startswith('2_') or c.startswith('2A_') or c.startswith('2B_') for c in cols]),np.array([c.startswith('3_') for c in cols]),np.array([any(k in c for k in ('FIT','PIT','LT','AIT')) for c in cols])]
                    gs=[gscore(m) for m in masks]
                    dates=work[date_col].astype(str).to_numpy().reshape(-1,60)[:,0]
                    times=work[time_col].astype(str).to_numpy().reshape(-1,60)[:,0]
                    if label_col:
                        labs=work[label_col].astype(str).str.strip().isin(['-1','-1.0']).to_numpy().reshape(-1,60).any(axis=1)
                    else: labs=np.zeros(len(X),dtype=bool)
                    for j in range(len(X)):
                        rows.append({'timestamp':f'{dates[j]} {times[j]}','stratum':'attack' if labs[j] else 'normal','activity_raw':float(change[j]+0.5*variation[j]+0.5*dynamic[j]),'stress_raw':float(variation[j]+dynamic[j]),'g0_raw':float(gs[0][j]),'g1_raw':float(gs[1][j]),'g2_raw':float(gs[2][j]),'g3_raw':float(gs[3][j])})
    finalize(pd.DataFrame(rows),out,'wadi')

def prepare_wustl(zip_path,out):
    acc={}
    with zipfile.ZipFile(zip_path) as z, z.open('wustl_iiot_2021.csv') as raw:
        for chunk in pd.read_csv(raw,chunksize=100000):
            ts=pd.to_datetime(chunk['StartTime'],errors='coerce').dt.floor('min')
            chunk=chunk.assign(_ts=ts)
            numeric=['TotBytes','Load','Rate','Loss','pLoss','SrcJitter','DstJitter','Dur','Target']
            for c in numeric: chunk[c]=pd.to_numeric(chunk[c],errors='coerce').fillna(0)
            g=chunk.groupby('_ts',dropna=True).agg(n=('TotBytes','size'),bytes=('TotBytes','mean'),load=('Load','mean'),rate=('Rate','mean'),loss=('Loss','mean'),ploss=('pLoss','mean'),sj=('SrcJitter','mean'),dj=('DstJitter','mean'),dur=('Dur','mean'),target=('Target','max'))
            for t,r in g.iterrows():
                key=pd.Timestamp(t)
                if key not in acc: acc[key]=np.zeros(11,float)

                n=float(r.n); acc[key][:9]+=n*np.array([r.bytes,r.load,r.rate,r.loss,r.ploss,r.sj,r.dj,r.dur,r.target]);acc[key][9]+=n;acc[key][10]=max(acc[key][10],r.target)
    rows=[]
    for t,v in sorted(acc.items()):
        n=max(v[9],1); x=v[:9]/n
        bytes_,load,rate,loss,ploss,sj,dj,dur,target=x
        rows.append({'timestamp':t.isoformat(),'stratum':'attack' if v[10]>0 else 'normal',
                     'activity_raw':math.log1p(max(bytes_,0))+0.25*math.log1p(max(rate,0)),
                     'stress_raw':math.log1p(max(load,0))+math.log1p(max(loss,0))+0.1*math.log1p(max(sj+dj,0)),
                     'g0_raw':math.log1p(max(bytes_,0)),'g1_raw':math.log1p(max(load,0)),'g2_raw':math.log1p(max(loss+ploss,0)),'g3_raw':math.log1p(max(sj+dj+dur,0))})
    finalize(pd.DataFrame(rows),out,'wustl')

def read_semicolon(z,name):
    with z.open(name) as raw:
        return pd.read_csv(raw,sep=';',decimal=',')

def prepare_battledim(zip_path,out):
    with zipfile.ZipFile(zip_path) as z:
        flows=read_semicolon(z,'2019_SCADA_Flows.csv');press=read_semicolon(z,'2019_SCADA_Pressures.csv');levels=read_semicolon(z,'2019_SCADA_Levels.csv');leaks=read_semicolon(z,'2019_Leakages.csv')
    for d in (flows,press,levels,leaks): d['Timestamp']=pd.to_datetime(d['Timestamp'],errors='coerce')
    df=flows.merge(press,on='Timestamp',how='inner',suffixes=('_flow','_pressure')).merge(levels,on='Timestamp',how='inner').merge(leaks,on='Timestamp',how='inner',suffixes=('','_leak'))
    flowcols=[c for c in flows if c!='Timestamp'];presscols=[c for c in press if c!='Timestamp'];levelcols=[c for c in levels if c!='Timestamp'];leakcols=[c for c in leaks if c!='Timestamp']
    rows=[]; step=12
    for i in range(0,len(df)-step+1,step):
        w=df.iloc[i:i+step]
        def sc(cols):
            a=w[cols].to_numpy(float);return float(np.nanmean(np.nanstd(a,axis=0)/(np.nanmedian(np.abs(a),axis=0)+1)))
        fs,ps,ls=sc(flowcols),sc(presscols),sc(levelcols);leak=float(np.nanmean(w[leakcols].to_numpy(float)))
        rows.append({'timestamp':pd.Timestamp(w.Timestamp.iloc[0]).isoformat(),'stratum':'leak' if leak>1e-9 else 'normal','activity_raw':fs+ps+ls,'stress_raw':leak+ps,
                     'g0_raw':fs,'g1_raw':ps,'g2_raw':ls,'g3_raw':leak})
    finalize(pd.DataFrame(rows),out,'battledim')

def main():
    require_registered_environment("prepare_r5a7_external_traces.py")
    ap=argparse.ArgumentParser();ap.add_argument('--wadi');ap.add_argument('--wustl');ap.add_argument('--battledim');ap.add_argument('--out-root',required=True);args=ap.parse_args()
    root=Path(args.out_root);root.mkdir(parents=True,exist_ok=True)
    if args.wadi: prepare_wadi(args.wadi,root/'wadi'/'external_windows.csv')
    if args.wustl: prepare_wustl(args.wustl,root/'wustl'/'external_windows.csv')
    if args.battledim: prepare_battledim(args.battledim,root/'battledim'/'external_windows.csv')
if __name__=='__main__':main()
