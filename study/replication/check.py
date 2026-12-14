"""Recalculate validation summaries without internet, torch, or a GPU. Run from replication/."""
from pathlib import Path
import pandas as pd,numpy as np,json
R=Path('results')
def read(n):return pd.read_csv(R/(n+'.csv'),keep_default_na=False)
def save(d,n):pd.DataFrame(d).to_csv(R/(n+'.csv'),index=False)
def boot(y,stat=np.mean):
    z=np.asarray(y)
    ix=np.random.default_rng(443).integers(0,len(y),(10000,len(y)))
    return np.percentile(stat(z[ix],axis=1),[2.5,97.5])
def run():
    cases=read('external_sessions')
    original=read('external_summary')
    ceiling=read('driving_ceiling')
    frozen=read('frozen')
    assert not cases.duplicated(['task','source','pct','id','policy']).any()
    assert (cases.success<=cases.n).all() and np.allclose(100-100*cases.success/cases.n,cases.miss_pct)
    for (catalog,pct,method),df in frozen.groupby(['task','pct','policy']):
        assert df.cache_bytes.sum()<=df.budget.iloc[0]
        assert (df.cache_bytes<=df.file_bytes).all()
        if method in ('One','Whole'):
            assert ((df.cache_bytes>0)&(df.cache_bytes<df.file_bytes)).sum()<=int(method=='One')
    for (_,_,_),df in cases.groupby(['task','source','pct']):
        p=df.pivot(index='id',columns='policy',values='miss_pct')
        assert (p.Multi<=p.Empty+1e-7).all()
    for key,g in cases.groupby(['task','source','pct','policy']):
        task,src,bud,pol=key
        v=original.query("task==@task and source==@src and pct==@bud and policy==@pol").iloc[0]
        assert np.isclose(g.miss_pct.mean(),v.miss) and len(g)==v.files and g.n.sum()==v.cases
    assert (ceiling.Oracle<=ceiling.Limit).all()
    for name in ('Bytes','Robust','Mid','Ends','Slow'):assert (ceiling[name]<=ceiling.Oracle).all()
    heads=[]
    for task,g in ceiling.groupby('task'):
        r=cases.query("task==@task and source=='Driving' and policy=='Empty' and pct==10").set_index('id')
        assert (g.groupby('id').Bytes.sum()==r.success.sort_index()).all()
        assert (g.groupby('id').n.sum()==r.n.sort_index()).all()
        y=(100*(g.Oracle-g.Bytes)/g.n).groupby(g.id).mean()
        lo,hi=boot(y)
        heads.append(dict(task=task,cases=g.n.sum(),recovered=(g.Oracle-g.Bytes).sum(),ambiguous=g.ambiguous.sum(),mean_pp=y.mean(),low=lo,high=hi))
    save(heads,'driving_summary')
    print(pd.DataFrame(heads).round(6))
    d=read('large_accuracy')
    assert len(d)==3 and (d.n==3925).all()
    for r in d.itertuples():
        v=np.load(R/('class_'+r.key+'.npz'))
        diff=(v['baseline']==v['label']).astype(int)-(v['quant']==v['label']).astype(int)
        assert np.isclose(diff.mean()*100,r.loss)
        assert (v['baseline']==v['label']).sum()==r.base_correct and (v['quant']==v['label']).sum()==r.quant_correct
        assert (v['baseline']!=v['quant']).sum()==r.changed
        pre=np.load(Path('preliminary')/('class_'+r.key+'.npz'))
        assert all(np.array_equal(pre[k],v[k]) for k in ['label','baseline','quant'])
    p=read('plans')
    assert not p.duplicated(['stem','floor','policy']).any()
    assert np.allclose(p.fit_regret_ms,p.witness_ms,atol=1e-6,rtol=0)
    a=read('lp_checks')
    assert a.programs.sum()==3584 and a.error.max()<1e-7
    h=read('hull_checks')
    assert len(h)==160 and (h.feasible<=h.opt+1e-9).all() and (h.bound+1e-9>=h.opt).all()
    sc=read('scale')
    assert (sc.upper>=sc.feasible-1e-9).all()
    assert len(sc)==24
    q=read('gpu_trials')
    assert len(q)==120 and (q.groupby(['key','round']).size()==4).all()
    assert np.allclose(q.J,(q.end_mj-q.start_mj)/1000/q.reps)
    assert np.allclose(q.ms,1000*q.seconds/q.reps)
    metrics=[]
    for (key,m),g in q.groupby(['key','mode']):
        j=g.sort_values('round').J.to_numpy()
        cpu=q[(q.key==key)&(q['mode']=='ByteCPU')].sort_values('round').J.to_numpy()
        lo,hi=boot(cpu-j,np.median)
        metrics.append(dict(key=key,mode=m,n=len(g),executions=g.reps.sum(),J=np.median(j),q25=np.quantile(j,.25),q75=np.quantile(j,.75),ms=g.ms.median(),peak_MiB=g.peak_bytes.max()/2**20,
                    cpu_minus_mode_J=np.median(cpu-j),low=lo,high=hi,wins=int(sum(cpu>j))))
    save(metrics,'gpu_summary')
    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    native=read('native_x64')
    assert len(native)==60 and (native.indices==25502912).all()
    print('Portable x64 check',native.groupby('format').ms.median().to_dict())
    amort=[]
    for (k,pct),g in frozen[frozen.policy=='Multi'].groupby(['task','pct']):
        c=g.cache_bytes.sum();n=len(g)
        for requests in (1,n,10,100):
            amort.append(dict(task=k,pct=pct,count=requests,models=n,prefill=c,expected_saved_per_request=c/n-c/requests))
    save(amort,'prefill')
    print('Validation checks passed')
if __name__=='__main__':run()

