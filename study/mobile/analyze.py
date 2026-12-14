"""Offline checks of the Android observations. Raw trial CSVs are never overwritten."""
from pathlib import Path
import numpy as np,pandas as pd,json
D=Path(__file__).resolve().parent
out=D/'summary';out.mkdir(exist_ok=True)
def read(key):
    a=pd.read_csv(D/'raw'/(key+'.csv'))
    info=json.loads((D/'raw'/(key+'.json')).read_text())
    assert info['hardware']['ro.product.model']=='SM-S928B'
    assert info['hardware']['ro.product.cpu.abi']=='arm64-v8a'
    assert info['removed'] and info['rows']==len(a)
    return a
rows=[]
for k in ['R50','CN','ViT']:
    d=read(k)
    assert len(d)==60 and (d.ms>0).all() and d.trial.nunique()==30
    table=d.pivot(index='trial',columns='format',values='ms')
    assert table.notna().all().all()
    sz=d.groupby('format').bytes.first()
    rows.append(dict(model=k,count=30,raw_bytes=sz.Raw,ans_bytes=sz.ANS1,saved_pct=100*(1-sz.ANS1/sz.Raw),
                  raw_ms=table.Raw.median(),ans_ms=table.ANS1.median(),paired_delta_ms=(table.ANS1-table.Raw).median()))
pd.DataFrame(rows).to_csv(out/'decode.csv',index=False,float_format='%.6f')
rows=[]; acc=[]
rng=np.random.default_rng(80437)
for d,tag in [('10','R10/133'),('100','R100/203')]:
    key='mobile'+d
    a=read(key)
    expected={'Bytes','Robust','Prefix1MiB','Z19'} | ({'Grid41'} if d=='10' else set())
    assert set(a.policy)==expected and len(a)==len(expected)*20
    assert (a.prediction==a.reference).all() and a.max_abs_diff.max()<.001
    assert np.allclose(a.total_ms,a.restored_ms+a.infer_ms,atol=2e-6,rtol=0)
    assert (a.hit500==(a.total_ms<=500)).all() and (a.wire_bytes+a.cached_bytes==a.file_bytes).all()
    assert (a.restored_ms>=a.received_ms).all() and (a.infer_ms>0).all()
    for rate in [100,1000]:
        t=a[a.rate==rate]
        b=t[t.policy=='Bytes'].sort_values('round')
        for pol in ['Bytes','Grid41','Robust','Z19','Prefix1MiB']:
            if pol not in expected:continue
            w=t[t.policy==pol].sort_values('round')
            assert w['round'].tolist()==list(range(10)) and w.wire_bytes.nunique()==1
            row=dict(model=tag,rate=rate,policy=pol,bytes=w.wire_bytes.iloc[0],hits=w.hit500.sum(),n=len(w),infer=w.infer_ms.median())
            for field in ['restored','total']:
                col=field+'_ms'
                v=(b[col].to_numpy()-w[col].to_numpy())
                lo,hi=np.quantile(np.median(rng.choice(v,(10000,10)),axis=1),[.025,.975])
                row.update({field:w[col].median(),field+'_save':np.median(v),field+'_lo':lo,field+'_hi':hi,field+'_wins':sum(v>0)})
            rows.append(row)
    p=pd.read_csv(D/'raw'/(key+'_panel.csv'))
    assert len(p)==p.image_index.nunique()==500 and p.target.value_counts().eq(500//int(d)).all()
    acc.append(dict(model=tag,images=len(p),n_classes=int(d),phone_correct=(p.predicted==p.target).sum(),reference_correct=(p.archived==p.target).sum(),changed=(p.predicted!=p.archived).sum(),timed_max_error=a.max_abs_diff.max()))
s=pd.DataFrame(rows)
s.to_csv(out/'end_to_end.csv',index=False,float_format='%.7f')
pd.DataFrame(acc).to_csv(out/'agreement.csv',index=False)
print(s[['model','rate','policy','hits','restored','total','total_save','total_lo','total_hi','total_wins']].round(3).to_string(index=False))
print(pd.DataFrame(acc).to_string(index=False))
print('Measured CPU trials',s.n.sum(),'hits',s.hits.sum())
