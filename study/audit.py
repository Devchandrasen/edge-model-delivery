"""Offline consistency checks and paired summaries from frozen results. No downloads."""
import pandas as pd, numpy as np, hashlib
from solver import load,point,value,robust,out,save
def frame(n):return pd.read_csv(out/(n+'.csv'),keep_default_na=False)
def ci(y):
    y=np.asarray(y)
    a=np.random.default_rng(367).integers(0,len(y),(10000,len(y)))
    return np.percentile(y[a].mean(1),[2.5,97.5])
def check():
    a=frame('all_mix_oracle')
    a['task']=a.stem.str.split('_').str[0]
    assert (a.bound_miss<=a.oracle_miss).all() and (a.oracle_miss<=a.listed_miss).all()
    for x in ['byte','grid','robust','huff']:assert (a.listed_miss<=a[x+'_miss']).all()
    inv=frame('trace_inventory')
    assert inv.requests.sum()==44429 and len(inv)==61
    assert len(a)==61*9*4 and a.n.sum()==399861*4 and not a.duplicated(['stem','source','session','ms']).any()
    r=frame('replay_sessions')
    for key,policy in [('byte','Bytes'),('robust','Robust'),('grid','Grid41'),('huff','Huff'),('listed','OracleList')]:
        u=a.pivot(index=['session','stem'],columns='ms',values=key+'_miss')
        v=r[r.policy==policy].set_index(['session','stem']).sort_index()
        assert np.array_equal(u.to_numpy(),v[['miss100','miss250','miss500','miss1000']].to_numpy())
    totals=[]
    for suite,df in [('all',a),('passing',a[~a.stem.str.startswith('C100_192_148')])]:
        for (src,ms),g in df.groupby(['source','ms']):
            w=g.filter(regex='_miss$').div(g.n,axis=0).mul(100)
            s=w.groupby([g.session,g.task]).mean().groupby(level=0).mean()
            diff=s.byte_miss-s.oracle_miss
            lo,hi=ci(diff)
            totals.append(dict(suite=suite,source=src,ms=ms,n=g.n.sum(),ambiguous=g.ambiguous.sum(),saved=int((g.byte_miss-g.oracle_miss).sum()),
                               **s.mean().to_dict(),room_pp=diff.mean(),low=lo,high=hi))
    save('ceiling_summary.csv',totals)
    print(pd.DataFrame(totals).query('ms==500').round(6).to_string(index=False))
    b=frame('exhaustive')
    assert len(b)==1000 and b.max_error.max()<1e-7 and b.overrun.max()<1e-7
    print('Enumerated',b.plans.sum(),(b.plans*b.breaks).sum(),'separations',sum(frame('separation').gap>0))
    seqs=frame('plans')
    assert len(seqs)==452 and not seqs.duplicated(['stem','floor','policy']).any()
    assert np.allclose(seqs.fit_regret_ms,seqs.witness_ms,rtol=0,atol=1e-6)
    for stem,g in seqs.groupby('stem'):
        fit,test,post,samp,ts=load(stem)
        for row in g.itertuples():
            plan=row.plan.split()
            p,s=point(fit,plan)
            assert p[-1]==row.bytes and np.isclose(s[0]/1e6,row.decode_ms)
    acc=[]
    for f in sorted(out.glob('predictions*.npz')):
        with np.load(f) as v:
            assert len(v['label'])==10000
            base=(v['original']==v['label']).astype(int)
            for k in v.files:
                if k in ['label','original']:continue
                q=(v[k]==v['label']).astype(int)
                d=base-q
                count=np.bincount(d+1,minlength=3)
                samp=np.random.default_rng(235).multinomial(10000,count/10000,10000)
                lo,hi=np.percentile((samp[:,2]-samp[:,0])/100,[2.5,97.5])
                acc.append(dict(key=k,baseline=base.sum()/100,compressed=q.sum()/100,drop=d.sum()/100,low=lo,high=hi))
    assert len(acc)==9
    save('accuracy.csv',acc)
    print(pd.DataFrame(acc).to_string(index=False))
    r=frame('loopback');assert len(r)==240
    pred=[]
    for (key,path,policy),g in r.groupby(['key','path','policy']):
        assert len(g)==10
        h=g.iloc[0]
        stem=key+'_524288'
        fit,test,post,*_=load(stem)
        q=seqs.query('stem==@stem and floor==10 and policy==@policy').iloc[0]
        tm=(value(test,q.plan.split(),lambda x:8000*(min(x,h.pivot)/h.slow+max(0,x-h.pivot)/h.fast))+post)/1e6
        pred.append(dict(key=key,path=path,policy=policy,expected=tm,median=g.total_ms.median(),
           lower=g.total_ms.quantile(.25),upper=g.total_ms.quantile(.75),residual=g.total_ms.median()-tm))
    save('socket_summary.csv',pred)
    print('Median absolute condition error',np.median(np.abs(pd.DataFrame(pred).residual)))
    z=frame('cache_sessions')
    lines=[]
    for (src,pct),g in z.groupby(['test','pct']):
        d=g.pivot(index='session',columns='policy',values='miss')
        for col in d.columns:
            gap=d[col]-d.Local
            lo,hi=ci(gap)
            lines.append(dict(source=src,pct=pct,policy=col,miss=d[col].mean(),local_gain=gap.mean(),low=lo,high=hi))
    save('local_gains.csv',lines)
    print(pd.DataFrame(lines).query('pct==5 and policy in ("None","Smallest","Proportional")').round(4))
    q=frame('cache_loopback')
    assert len(q)==282 and (q.groupby(['session','key']).size()==2).all()
    assert (q.sent<=q.capacity).all()
    print(q.groupby(['source',q.cache>0]).hit.agg(['size','sum']),'agreement',sum(q.hit==q.predicted_hit))
    print('All artifact checks passed')
if __name__=='__main__':check()

