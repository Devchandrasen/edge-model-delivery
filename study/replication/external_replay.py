"""Train in BE+IE, freeze the plan, test US without allocation tuning. Use ns and bytes."""
import sys,math,hashlib,zipfile,itertools,io,json
from pathlib import Path
from datasets import IN,OUT,download
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import solver,traces
from cache import optimize
import numpy as np,pandas as pd
traces.inp=Path('../inputs')
OLD=['C10_192_133','C100_448_203','M10_int8','M100_int8','V10_int8','V100_int8']
NEW=['R50','CN','ViT']
def seed(s):return int(hashlib.sha256(s.encode()).hexdigest()[:12],16)
def american():
    zipname=IN/'us.zip'
    if not zipname.exists():
        download('us.zip','https://codeload.github.com/mssn/iCellSpeed-Dataset/zip/843aecc72be0f7ca7746f183c42fceac85e371d2')
    with zipfile.ZipFile(zipname) as z:
        assert z.comment==b'843aecc72be0f7ca7746f183c42fceac85e371d2'
        for name in sorted(z.namelist()):
            if not name.endswith('.csv'):continue
            if '/D1_driving/' in name:src='Driving'
            elif '/D1_static/' in name and '/default/' in name:src='Static'
            else:continue
            sid=hashlib.sha256(name.split('/',1)[1].encode()).hexdigest()[:16]
            d=pd.read_csv(io.BytesIO(z.read(name)),usecols=['seconds_since_epoch','throughput'])
            ts=d.seconds_since_epoch.to_numpy()
            r=d.throughput.to_numpy(dtype='f8')*(1e6 if src=='Static' else 1.)
            assert np.isfinite(r).all() and np.all(r>=0) and np.allclose(r/8,np.rint(r/8),atol=1e-4,rtol=0)
            # Split at every gap, reversal or duplicate by excluding intervals that cross it.
            gap=np.r_[False,np.diff(ts)!=1] if len(ts) else np.empty(0,bool)
            yield src,sid,np.full(len(ts),1e9),np.rint(r/8)/1e9,gap
def training():
    for src,sid,dt,r in traces.sessions():
        yield src,sid,dt,r,np.zeros(len(r),bool)
def phases(src,name,dt,r,gap,ms):
    if len(dt)==0:return
    n=len(r)
    t=np.r_[0.,dt.cumsum()]
    rng=np.random.default_rng(seed('phase-355'+name))
    idx=np.arange(n)
    start=t[:-1]+dt*rng.random(n)
    end=np.searchsorted(t,start+ms*1e6,side='left')
    stop=end.clip(max=n)
    missing=np.r_[0,np.cumsum(~np.isfinite(r))]
    split=np.r_[0,gap.cumsum()]
    ok=(end<=n)&(missing[stop]==missing[idx])&(split[stop]==split[idx+1])
    # A gap immediately before a start bin is harmless.
    if not ok.any():return
    return t,np.r_[0.,(dt*np.nan_to_num(r)).cumsum()],start[ok]
def prepare(keys,unit):
    solver.out=OUT if keys==NEW else Path('../results')
    plans=solver.read('plans.csv')
    jobs=[];bs=[]
    for key in keys:
        stem=key+('_2097152' if keys==NEW else '_524288')
        fit,_,_,samples,ts=solver.load(stem)
        seq=next(row['plan'].split() for row in plans if row['stem']==stem and row['floor']=='10' and row['policy']=='Bytes')
        p=solver.point(fit,seq)[0];bs.append(p[-1])
        m=len(ts)//2
        s=np.cumsum(np.array([[samples[i,tag][j] for j in range(m,2*m)] for i,tag in enumerate(seq)])[::-1],axis=0)[::-1].T
        jobs.append((key,p,s+ts[m:,None]))
    solver.out=OUT
    return jobs,np.array(bs)
def calc(fname,start,t,cap,jobs,ms):
    offset=np.interp(start,t,cap)
    rr=[]
    for key,p,tail in jobs:
        rng=np.random.default_rng(seed('cpu-523'+key+fname))
        ids=rng.integers(0,len(tail),len(start))
        required=np.empty(len(start))
        for a in range(0,len(start),18000):
            sl=slice(a,a+18000)
            slack=ms*1e6-tail[ids[sl]]
            avail=np.interp(start[sl,None]+slack,t,cap)-offset[sl,None]
            req=np.maximum(0,np.ceil((p-avail).max(1)))
            req[slack[:,0]<0]=np.inf
            required[sl]=req
        rr.append(np.sort(required))
    return rr
def alloc(utility,bs,U,B):
    c=(bs+U-1)//U
    complete=optimize(utility,c,B,True)
    full=optimize(utility,c,B,False)
    tiny=np.zeros(len(c),int)
    for j in bs.argsort():tiny[j]=min(B-sum(tiny),c[j])
    single=set()
    for bits in itertools.product([0,1],repeat=len(c)):
        a=c*bits
        if a.sum()>B:continue
        for j in np.flatnonzero(a==0):
            b=a.copy();b[j]=min(c[j],B-sum(b))
            single.add(tuple(b))
    val=lambda a:sum(utility[j][n] for j,n in enumerate(a))
    one=max(sorted(single),key=val)
    assert val(full)>=max(map(val,[complete,tiny,one]))-1e-9
    return {policy:np.minimum(np.array(a)*U,bs) for policy,a in [
        ('Empty',np.zeros(len(c),int)),('Smallest',tiny),('Whole',complete),('One',one),('Multi',full)]}
def run():
    frozen=[];configs={};raw=[];inventory=[]
    for task,keys,ms,U in [('CIFAR',OLD,500,16384),('Large',NEW,5000,65536)]:
        jobs,bs=prepare(keys,U)
        scores={'BE':[],'IE':[]}
        for src,sid,dt,r,gap in training():
            win=phases(src,sid,dt,r,gap,ms)
            if win is None:continue
            t,c,x=win
            req=calc(sid,x,t,c,jobs,ms)
            scores[src].append([np.searchsorted(rr,np.minimum(b,np.arange((b+U-1)//U+1)*U),'right')/len(rr) for b,rr in zip(bs,req)])
        util=[np.mean([np.mean([z[j] for z in L],axis=0) for L in scores.values()],axis=0) for j in range(len(keys))]
        print(task,bs,[(k,len(v)) for k,v in scores.items()],flush=True)
        plans={}
        for pct in [5,10]:
            B=int(bs.sum()*pct//(100*U))
            plans[pct]=alloc(util,bs,U,B)
            for pol,a in plans[pct].items():
                assert sum(a)<=B*U
                for k,b,n in zip(keys,bs,a):
                    frozen.append(dict(task=task,ms=ms,pct=pct,policy=pol,key=k,file_bytes=b,cache_bytes=n,budget=B*U))
        configs[task]=(jobs,bs,ms,plans)
    solver.save('frozen.csv',frozen)
    print('frozen',hashlib.sha256((OUT/'frozen.csv').read_bytes()).hexdigest(),flush=True)
    for src,sid,dt,r,gap in american():
        for task,(jobs,bs,ms,plans) in configs.items():
            win=phases(src,sid,dt,r,gap,ms)
            inventory.append(dict(task=task,source=src,id=sid,bins=len(r),gaps=gap.sum(),n=len(win[2]) if win else 0,
                       mean_Mbps=r.mean()*8000 if len(r) else 0))
            if not win:continue
            t,c,x=win
            req=calc(sid,x,t,c,jobs,ms)
            for pct,group in plans.items():
                for pol,a in group.items():
                    hits=np.array([np.searchsorted(rr,k,'right') for rr,k in zip(req,a)])
                    raw.append(dict(task=task,source=src,id=sid,pct=pct,policy=pol,n=len(x)*len(req),
                                 success=hits.sum(),miss_pct=100*(1-hits.sum()/len(req)/len(x))))
    solver.save('external_sessions.csv',raw)
    solver.save('external_inventory.csv',inventory)
    summarize()
def summarize():
    out=[]
    df=pd.read_csv(OUT/'external_sessions.csv',dtype={'id':str})
    for (task,src,pct),g in df.groupby(['task','source','pct']):
        d=g.pivot(index='id',columns='policy',values='miss_pct')
        for k in d.columns:
            y=(d[k]-d.Multi).to_numpy()
            rng=np.random.default_rng(443)
            samples=np.concatenate([y[rng.integers(0,len(y),(200,len(y)))].mean(1) for _ in range(50)])
            lo,hi=np.percentile(samples,[2.5,97.5])
            out.append(dict(task=task,source=src,pct=pct,policy=k,files=len(d),cases=g[g.policy==k].n.sum(),miss=d[k].mean(),multi_gain=y.mean(),low=lo,high=hi))
    solver.save('external_summary.csv',out)
    print(pd.DataFrame(out).round(5).to_string(index=False),flush=True)
if __name__=='__main__':run()
