"""Offline assertions against the reported experiment. No installed accelerator runtime needed."""
from pathlib import Path
import pandas as pd,numpy as np,json
root=Path(__file__).resolve().parent
d=root/'records'
r=pd.read_csv(d/'physical.csv')
assert len(r)==180 and r.execution_device.eq('NPU.0').all() and r.max_logit_diff.eq(0).all()
assert r.groupby('rate').hit500.sum().to_dict()=={100:8,1000:46}
assert (r.compile_ms>r[['restored_ms','request_infer_ms','graph_ms']].max(axis=1)).all()
assert np.isclose(r.compile_ms.median(),516.93115)
z=pd.read_csv(d/'paired_intervals.csv')
assert np.allclose(z.query("stage=='restored_ms' and rate==1000 and policy=='Robust'").median_ms,[6.4691,3.8102])
x=z.query("stage=='total_ms' and policy=='Robust'")
assert len(x)==4 and (x.low<0).all() and (x.high>0).all()
t=pd.read_csv(d/'cuda_repeat.csv')
assert (t.same_as_archived==10000).all() and t.npu_disagreements.sum()==13
o=pd.read_csv(d/'disagreements.csv')
assert len(o)==13 and o.npu.eq(o.npu_second).all() and o.pytorch_cpu.eq(o.openvino_cpu).all()
assert (o.pytorch_cpu==o.archived).sum()==9 and o.torch_margin.max()<.013
for n,key,correct in [(10,'C10_192_133',9447),(100,'C100_448_203',7549)]:
    p=np.load(d/f'test_{n}.npz')
    g=np.load(root.parent/'results'/f'predictions{n}.npz')
    assert np.array_equal(p['ref'],g[key]) and np.array_equal(p['label'],g['label'])
    assert (p['pred']==p['label']).sum()==correct
    sel=o[o.key==key]
    assert np.array_equal(np.flatnonzero(p['pred']!=p['ref']),sel.image_index)
    assert np.array_equal(p['pred'][sel.image_index],sel.npu)
    plan=pd.read_csv(root.parent/'results'/'plans.csv')
    plan=plan[(plan.stem==key+'_524288')&(plan.floor==10)].set_index('policy')
    hashes=pd.read_csv(root.parent/'results'/f'chosen{n}.csv').set_index('key')
    for v in r[r.key==key].itertuples():
        pol='Bytes' if v.policy=='Prefix1MiB' else v.policy
        assert v.network_bytes+v.cached_bytes==plan.at[pol,'bytes']
        assert v.sha256==hashes.at[key,'sha256']
u=pd.read_csv(d/'source_utilities.csv',float_precision='round_trip')
f=pd.read_csv(root.parent/'replication'/'results'/'frozen.csv')
for task in ['CIFAR','Large']:
    a=u[u.task==task]
    unit=int(a.unit.iloc[0])
    for pct in [5,10]:
        fr=f[(f.task==task)&(f.pct==pct)&(f.policy=='Multi')].set_index('key')
        n=int(fr.budget.iloc[0]//unit)
        z=np.zeros(n+1);actual=0
        for k,g in a.groupby('key',sort=False):
            s=g.utility.to_numpy();next_score=np.full_like(z,-1.)
            actual+=s[(int(fr.at[k,'cache_bytes'])+unit-1)//unit]
            for j,v in enumerate(s[:n+1]):
                next_score[j:]=np.maximum(next_score[j:],z[:n+1-j]+v)
            z=next_score
        assert abs(z[n]-actual)<1e-12
print('Passed. All 180 transfers, 20,000 predictions, discordances, paired contrasts and four training optima checked.')
