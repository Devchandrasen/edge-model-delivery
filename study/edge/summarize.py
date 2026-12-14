"""Offline checks, descriptive paired intervals and distribution plot, for the physical device run."""
from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'records'
d=pd.read_csv(D/'physical.csv')
assert len(d)==180 and (d.execution_device=='NPU.0').all()
assert (d.prediction==d.npu_reference).all() and d.groupby('key').sha256.nunique().max()==1
assert (d.hit500==(d.total_ms<=500)).all()
assert np.allclose(d.total_ms,d.restored_ms+d.graph_ms+d.compile_ms+d.request_infer_ms,rtol=0,atol=.00001)
keys=['C10_192_133','C100_448_203']
metrics=['restored_ms','graph_ms','compile_ms','request_infer_ms','total_ms']
rng=np.random.default_rng(12496)
rows=[];groups=[]
for k in keys:
    for r in [100,1000]:
        q=d[(d.key==k)&(d.rate==r)]
        assert q.groupby('round').pair.nunique().max()==1
        for p,part in q.groupby('policy'):
            a=part.sort_values('round')
            b=q[q.policy=='Bytes'].sort_values('round')
            assert len(a)==10 and a['round'].nunique()==10 and np.array_equal(a.pair,b.pair)
            groups.append(dict(key=k,rate=r,policy=p,n=len(a),hits=int(a.hit500.sum()),**{m:a[m].median() for m in metrics},
                               q1=a.total_ms.quantile(.25),q3=a.total_ms.quantile(.75)))
            for m in ['restored_ms','total_ms']:
                v=(b[m].to_numpy()-a[m].to_numpy())
                lo,hi=np.quantile(np.median(rng.choice(v,(10000,10)),axis=1),[.025,.975])
                rows.append(dict(key=k,rate=r,policy=p,contrast='Bytes-minus-policy',stage=m,median_ms=np.median(v),low=lo,high=hi,positive=int((v>0).sum())))
s=pd.DataFrame(groups);z=pd.DataFrame(rows)
s.to_csv(D/'device_summary.csv',index=False,float_format='%.6f')
z.to_csv(D/'paired_intervals.csv',index=False,float_format='%.6f')
print(s.round(2).to_string(index=False))
print(z[z.policy.isin(['Robust','Prefix1MiB'])].round(3).to_string(index=False))
print('All-trial medians',d[metrics].median().to_dict(),'hits',d.hit500.sum(),'max NPU deviation',d.max_logit_diff.max())
print('Compile largest component',int((d.compile_ms>d[['restored_ms','graph_ms','request_infer_ms']].max(axis=1)).sum()))
print('By rate',d.groupby('rate').hit500.agg(['sum','count']))
for e in json.loads((D/'test_summary.json').read_text()):
    a=np.load(D/('test_'+str(e['key'] if 'key' in e else e['model']).split('_')[0][1:]+'.npz'))
    y=a['pred']; lab=a['label'];ref=a['ref']
    assert len(y)==10000 and e['execution_device']=='NPU.0' and all(v>0 for v in a['ns'])
    assert [(y==lab).sum(),(ref==lab).sum(),(y!=ref).sum()]==[e['npu_correct'],e['ref_correct'],e['changed']]
    assert e['npu_correct']-e['ref_correct']==e['gained']-e['lost']
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.edgecolor':'#678297','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
f,axs=plt.subplots(2,2,figsize=(7.05,3.72),sharex=True)
for i,k in enumerate(keys):
    for j,r in enumerate([100,1000]):
        a=axs[i,j]; names=['Bytes','Robust','Grid41','Z19','Prefix1MiB']
        if i:names.remove('Grid41')
        mid='#155971';alt='#ba5329'
        a.axvline(500,color='#6e7980',ls='--',lw=.9)
        for t,p in enumerate(names):
            v=d[(d.key==k)&(d.rate==r)&(d.policy==p)].sort_values('round')
            for field,c,m,offset in [('restored_ms',mid,'o',-.15),('total_ms',alt,'D',.15)]:
                w=v[field].to_numpy()
                a.scatter(w,t+offset+np.linspace(-.075,.075,len(v)),s=9,color=c,alpha=.55,marker=m,linewidths=0)
                a.plot([np.median(w)]*2,[t+offset-.13,t+offset+.13],color='#101925',lw=1.5)
        a.set(yticks=range(len(names)),yticklabels=['1 MiB prefix' if p=='Prefix1MiB' else p for p in names],ylim=(len(names)-.52,-.56),xlim=(-10,max(1100,d.total_ms.max()+30)))
        a.set_title(('R10/133' if i==0 else 'R100/203')+'   /   '+f'{r:,} Mbit/s',loc='left',fontweight='bold',fontsize=8.7)
        a.tick_params(axis='y',length=0,labelsize=7.6)
        a.set_axisbelow(True);a.grid(axis='y',color='#dbe3e8',lw=.6)
        a.set_xticks(np.arange(0,d.total_ms.max()+26,250))
from matplotlib.lines import Line2D
f.legend(handles=[Line2D([],[],ls='',marker='o',color=mid,label='Through restoration',ms=5),Line2D([],[],ls='',marker='D',color=alt,label='Through NPU prediction',ms=4),Line2D([],[],ls='',marker='|',color='black',mew=1.4,label='Median'),Line2D([],[],color='#6e7980',ls='--',label='500 ms target')],loc='upper center',frameon=False,ncol=4,columnspacing=1.5)
f.subplots_adjust(left=.117,right=.984,top=.825,bottom=.152,wspace=.38,hspace=.34)
f.text(.54,.022,'Elapsed time from first send (ms)',ha='center',size=8.4)
f.savefig(D/'activation.pdf')
