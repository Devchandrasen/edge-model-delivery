"""Reconstruct exact study slot resolutions from European development logs, prior to scoring any destination requests."""
import numpy as np,pandas as pd,sys,os
from pathlib import Path
home=Path(__file__).resolve().parent
root=Path(os.getenv('STUDY_ROOT',home.parent)).resolve()
os.chdir(root/'replication')
sys.path.insert(0,str(root/'replication'))
import external_replay as e
frozen=pd.read_csv('results/frozen.csv')
rows=[];score=[]
for task,keys,ms,U in [('CIFAR',e.OLD,500,16384),('Large',e.NEW,5000,65536)]:
    jobs,bs=e.prepare(keys,U)
    scores={'BE':[],'IE':[]}
    for src,sid,dt,r,gap in e.training():
        win=e.phases(src,sid,dt,r,gap,ms)
        if win is None:continue
        t,c,x=win
        req=e.calc(sid,x,t,c,jobs,ms)
        scores[src].append([np.searchsorted(rr,np.minimum(b,np.arange((b+U-1)//U+1)*U),'right')/len(rr) for b,rr in zip(bs,req)])
    util=[np.mean([np.mean([z[j] for z in L],axis=0) for L in scores.values()],axis=0) for j in range(len(keys))]
    for j,k in enumerate(keys):
        for u,prob in enumerate(util[j]):
            rows.append(dict(task=task,key=k,file_bytes=bs[j],unit=U,slots=u,prefix_bytes=min(bs[j],u*U),utility=prob))
    for pct in [5,10]:
        b=int(bs.sum()*pct//(100*U))
        plans=e.alloc(util,bs,U,b)
        # Independent strict updates on the reconstructed utility grid, no tolerance.
        best=np.zeros(b+1)
        for v in util:
            future=np.full_like(best,-1.)
            for h,val in enumerate(v[:b+1]):future[h:]=np.maximum(future[h:],best[:b+1-h]+val)
            best=future
        for pol,p in plans.items():
            old=frozen.query('task==@task and pct==@pct and policy==@pol').set_index('key').loc[keys].cache_bytes
            assert np.array_equal(old.to_numpy(),p)
            s=sum(v[int((y+U-1)//U)] for y,v in zip(p,util))
            if pol=='Multi':assert abs(s-best[b])<1e-12
            score.append(dict(task=task,pct=pct,policy=pol,training_success=s/len(keys),training_gap_pp=(best[b]-s)*100/len(keys)))
        print(task,pct,'verified',flush=True)
pd.DataFrame(rows).to_csv(home/'records'/'source_utilities.csv',index=False)
pd.DataFrame(score).to_csv(home/'records'/'source_allocations.csv',index=False)
