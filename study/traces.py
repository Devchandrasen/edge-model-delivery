"""Paired deadline replay. One random phase per eligible time bin. Times use ns."""
import zipfile,io,datetime,hashlib,collections
from solver import *
inp=Path('inputs')
def sessions():
    z=zipfile.ZipFile(inp/'ghent.zip')
    for n in sorted(z.namelist()):
        data=z.read(n)
        if not data:
            assert n=='report_foot_0008.log'
            data=(inp/'foot8.log').read_bytes()
        arr=np.loadtxt(io.BytesIO(data))
        dt=arr[:,-1]*1e6
        assert min(dt)>0 and min(arr[:,-2])>=0
        yield 'BE',n[:-4],dt,arr[:,-2]/dt
    z=zipfile.ZipFile(inp/'ireland.zip')
    a=zipfile.ZipFile(io.BytesIO(z.read(next(f for f in z.namelist() if f.endswith('production-dataset.zip')))))
    for n in sorted(a.namelist()):
        if not ('/Download/' in n and not n.startswith('__') and n.endswith('.csv')):continue
        rows=list(csv.DictReader(io.StringIO(a.read(n).decode('utf-8-sig'))))
        rates=collections.defaultdict(list)
        for r in rows:
            date=datetime.datetime.strptime(r['Timestamp'],'%Y.%m.%d_%H.%M.%S')
            key=(date-datetime.datetime(2019,1,1)).total_seconds()
            rates[int(key)].append(int(r['DL_bitrate'])/8e6)
        vals=np.array([np.mean(rates[j]) if j in rates else np.nan for j in range(min(rates),max(rates)+1)])
        yield 'IE',n.split('/')[-1][:-4],np.full(len(vals),1e9),vals

def generate():
    logs=[]; windows=[]
    for source,name,dt,rate in sessions():
        seed=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
        rng=np.random.default_rng(seed)
        # Each opportunity has a preceding observation and a complete one-second future.
        t=np.r_[0,dt.cumsum()]
        bins=np.arange(1,len(rate))
        start=t[bins]+dt[bins]*rng.random(len(bins))
        end=np.searchsorted(t,start+1e9,side='left')
        valid=np.isfinite(rate)
        gaps=np.r_[0,np.cumsum(~valid)]
        keep=(end<=len(rate))&(gaps[np.minimum(end,len(rate))]==gaps[bins-1])
        bins=bins[keep];start=start[keep]
        rate=np.nan_to_num(rate)
        cap=np.r_[0,(dt*rate).cumsum()]
        assert len(bins)>0
        logs.append(dict(source=source,session=name,bins=len(dt),missing=int(sum(~valid)),requests=len(bins),
            mean_Mbps=8e3*rate[bins].mean(),inside_share=np.mean((rate[bins]*8e3>=10)&(rate[bins]*8e3<=1000))))
        windows.append((source,name,t,cap,bins,start,rate[bins-1]*8e3,rng))
    assert len(logs)==61
    save('trace_inventory.csv',logs)
    return windows

def replay(stem,windows,plans):
    fit,test,post,samples,ts=load(stem)
    n=len(fit);m=len(ts)//2
    seqs={r['policy']:tuple(r['plan'].split()) for r in plans if r['stem']==stem and int(r['floor'])==10}
    assert 'Robust' in seqs
    # The causal reference chooses a whole-file codec among the available uniform encodings.
    names=list(seqs)
    hom=[names.index(tag) for tag in ('Raw','Packed','LZ4','Z1','Z9','Z19','Huff','ANS1','ANS2','ANS4') if tag in names]
    bp=[];sd=[];hold=[]
    for seq in seqs.values():
        x,y=point(fit,seq)
        bp.append(x);sd.append(y)
        hold.append(np.cumsum(np.array([[samples[i,tag][j] for j in range(m,2*m)] for i,tag in enumerate(seq)])[::-1],axis=0)[::-1].T)
    bp=np.array(bp);sd=np.array(sd);hold=np.array(hold)
    saved=[]; ceilings=[]
    for source,name,t,cap,bins,start,prev,rng in windows:
        # Playback on the common service from offset start. Duplicate-capacity boundaries
        # use earliest completion. Completion beyond the observation horizon is censored.
        num=len(start)
        draws=rng.integers(0,m,num)
        past=8000/np.maximum(prev,.00001)
        guess=np.max(bp[hom,None,:]*past[None,:,None]+sd[hom,None,:],axis=2)
        causal=np.asarray(hom)[np.argmin(guess,axis=0)]
        cap0=np.interp(start,t,cap)
        times=[]
        def arrival(p):
            sort=cap0[:,None]+p[None,:]
            ix=np.searchsorted(cap,sort,side='left')
            ix=np.clip(ix,1,len(cap)-1)
            prevcap=cap[ix-1]
            dif=cap[ix]-prevcap
            elapsed=t[ix-1]+(sort-prevcap)*(t[ix]-t[ix-1])/np.maximum(1e-12,dif)-start[:,None]
            elapsed[sort>cap[-1]]=np.inf
            assert not np.any(elapsed<-.1)
            return elapsed
        for j,p in enumerate(bp):
            elapsed=arrival(p)
            total=np.max(elapsed+hold[j,draws,:],axis=1)+ts[m+draws]
            if names[j]=='Robust':
                serial=elapsed[:,-1]+hold[j,draws,0]+ts[m+draws]
            times.append(total)
        a=np.array(times)
        extra={'PastUniform':a[causal,np.arange(num)],'SerialRobust':serial,'OracleUniform':a[hom].min(axis=0),'OracleList':a.min(axis=0)}
        # Exact feasibility oracle. Independent component minima give optimistic times.
        # Solve the Pareto recurrence only when the lower and upper tests disagree.
        lower_bytes=bp[names.index('Bytes')]
        mins=np.array([[min(samples[i,q][j] for q in opts) for i,opts in enumerate(fit)] for j in range(m,2*m)])
        optimistic=np.max(arrival(lower_bytes)+np.cumsum(mins[draws,::-1],axis=1)[:,::-1],axis=1)+ts[m+draws]
        upper=a.min(axis=0)
        assert all(optimistic<=upper+.01)
        need=np.zeros(num,bool)
        for ms in (100,250,500,1000):
            need|=(optimistic<=ms*1e6)&(upper>ms*1e6)
        answered=upper.copy()
        for j in np.flatnonzero(need):
            def actual(x):
                goal=cap0[j]+x
                idx=bisect.bisect_left(cap,goal)
                if idx>=len(cap):return math.inf
                return t[idx-1]+(goal-cap[idx-1])*(t[idx]-t[idx-1])/(cap[idx]-cap[idx-1])-start[j]
            instance=[{q:(b,samples[i,q][draws[j]+m]) for q,(b,d) in opts.items()} for i,opts in enumerate(fit)]
            answered[j]=solve(instance,actual)[1]+ts[m+draws[j]]
            assert optimistic[j]-.01<=answered[j]<=upper[j]+.01
        for ms in (100,250,500,1000):
            limit=ms*1e6
            ceilings.append(dict(stem=stem,source=source,session=name,n=num,ms=ms,ambiguous=int(sum((optimistic<=limit)&(upper>limit))),
               bound_miss=int(sum(optimistic>limit)),oracle_miss=int(sum(answered>limit)),listed_miss=int(sum(upper>limit)),
               byte_miss=int(sum(a[names.index('Bytes')]>limit)),robust_miss=int(sum(a[names.index('Robust')]>limit)),
               grid_miss=int(sum(a[names.index('Grid41')]>limit)),huff_miss=int(sum(a[names.index('Huff')]>limit))))
        # Assign phases and holdout rounds identically for every method within each request.
        for label,v in {**dict(zip(names,times)),**extra}.items():
            saved.append(dict(stem=stem,source=source,session=name,policy=label,n=num,
                    **{'miss'+str(ms):int(sum(v>ms*1e6)) for ms in [100,250,500,1000]},
                    capped_ms=float(np.minimum(v,1e9).mean()/1e6)))
    return saved,ceilings
def bootstrap(rows):
    import pandas as pd
    df=pd.DataFrame(rows)
    df['family']=df.stem.str[0]
    measures=['miss100','miss250','miss500','miss1000']
    for f in measures:df[f]=100*df[f]/df.n
    measures+=['capped_ms']
    df['task']=df.stem.str.split('_').str[0]
    df=df.groupby(['source','task','session','policy'],as_index=False)[measures].mean()
    outrows=[]
    for source in ['BE','IE']:
        sub=df[df.source==source]
        for grp,gr in [('All',sub),('ResNet',sub[sub.task.str.startswith('C')]),('Other',sub[~sub.task.str.startswith('C')])]:
            for f in measures:
                m=gr.pivot_table(index='session',columns='policy',values=f,aggfunc='mean')
                ix=np.random.default_rng(367).integers(0,len(m),(10000,len(m)))
                for k in m.columns:
                    if k in ['ANS2','ANS4'] and grp=='All':continue
                    delta=(m[k]-m['Robust']).to_numpy()
                    low,high=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
                    outrows.append(dict(source=source,group=grp,measure=f,policy=k,sessions=len(m),value=m[k].mean(),advantage=delta.mean(),low=low,high=high))
    save('paired.csv',outrows)

if __name__=='__main__':
    plans=read('plans.csv')
    wins=generate()
    rows=[];ceilings=[]
    for stem in sorted(set(r['stem'] for r in plans if r['stem'].endswith('_524288'))):
        records,extra=replay(stem,wins,plans)
        rows.extend(records);ceilings.extend(extra)
        print(stem,len(rows),flush=True)
    assert len(set(r['stem'] for r in rows))==9
    save('replay_sessions.csv',rows)
    save('all_mix_oracle.csv',ceilings)
    bootstrap(rows)
