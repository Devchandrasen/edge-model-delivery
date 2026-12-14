"""Post hoc cache sensitivity. Allow byte prefixes. Optimise only on the other corpus."""
import pandas as pd
from traces import generate,read,load,point,save
import numpy as np
U=16384
keys=['C10_192_133','C100_448_203','M10_int8','M100_int8','V10_int8','V100_int8']
def thresholds_by_model():
    wins=generate()
    plans=read('plans.csv')
    count=pd.read_csv('results/all_mix_oracle.csv').query("ms==500").set_index(['stem','session'])
    lengths=[];thresholds={}
    for stem in sorted(set(r['stem'] for r in plans if r['stem'].endswith('_524288'))):
        fit,_,_,samples,ts=load(stem)
        m=len(ts)//2
        seq=next(r['plan'].split() for r in plans if r['stem']==stem and int(r['floor'])==10 and r['policy']=='Bytes')
        bp=point(fit,seq)[0]
        key=stem.rsplit('_',1)[0]
        if key in keys:lengths.append((keys.index(key),bp[-1]))
        s=np.cumsum(np.array([[samples[i,tag][j] for j in range(m,2*m)] for i,tag in enumerate(seq)])[::-1],axis=0)[::-1].T
        for source,name,t,cap,bins,start,prev,rng in wins:
            draw=rng.integers(0,m,len(start))
            slack=500000000-ts[m+draw,None]-s[draw]
            available=np.interp(start[:,None]+slack,t,cap)-np.interp(start,t,cap)[:,None]
            q=np.maximum(0,np.ceil((bp-available).max(1)))
            q[slack[:,0]<0]=np.inf
            assert (q>0).sum()==count.loc[(stem,name),'byte_miss']
            if key in keys:thresholds[source,name,key]=np.sort(q)
    return np.array([i for j,i in sorted(lengths)]),thresholds
def optimize(scores,costs,budget,whole):
    # Exact multiple-choice knapsack for the candidate levels. Unused capacity is allowed.
    v=np.zeros(budget+1);stage=[]
    for s,c in zip(scores,costs):
        z=np.full(budget+1,-np.inf)
        choice=np.zeros(budget+1,dtype=int)
        for j in ([0,int(c)] if whole else range(min(int(c),budget)+1)):
            if j>budget:continue
            q=v[:budget+1-j]+s[j]
            better=q>z[j:]+1e-12
            z[j:][better]=q[better]
            choice[j:][better]=j
        v=z;stage.append(choice)
    r=int(v.argmax());opt=v[r];a=[]
    for x in reversed(stage):
        a.append(x[r]);r-=x[r]
    a=np.array(a[::-1])
    assert sum(a)<=budget and abs(sum(s[j] for s,j in zip(scores,a))-opt)<1e-8
    return a
def run():
    size,data=thresholds_by_model()
    costs=(size+U-1)//U
    print(size,size.sum(),costs)
    scores={};ids={}
    for src in ['BE','IE']:
        ids[src]=sorted({name for s,name,k in data if s==src})
        scores[src]=[]
        for k,c,b in zip(keys,costs,size):
            per=[]
            for name in ids[src]:
                qs=data[src,name,k]
                per.append(np.searchsorted(qs,np.minimum(np.arange(c+1)*U,b),'right')/len(qs))
            scores[src].append(np.array(per))
    rows=[];raw=[];folds=[]
    for src,train in [('BE','IE'),('IE','BE')]:
        test=scores[src]
        for pct in [1,2,5,10,20,30,50]:
            budget=int(pct*size.sum()//(100*U))
            small=np.zeros(6,int);left=budget
            for j in size.argsort():
                small[j]=min(costs[j],left);left-=small[j]
            quotas=budget*size/size.sum()
            prop=quotas.astype(int)
            prop[np.argsort(prop-quotas)[:budget-sum(prop)]]+=1
            plans={'None':np.zeros(6,int),'Proportional':prop,'Smallest':small}
            for name,zone,whole in [('Whole',train,True),('Transfer',train,False),('Hindsight',src,False)]:
                plans[name]=optimize([s.mean(0) for s in scores[zone]],costs,budget,whole)
            def miss(a):return 100*(1-np.mean([s[:,v] for s,v in zip(test,a)],axis=0))
            mm={k:miss(a) for k,a in plans.items()}
            for label,whole in [('Local',False),('WholeLocal',True)]:
                held=[]
                for j,sid in enumerate(ids[src]):
                    split=[np.delete(s,j,axis=0).mean(0) for s in test]
                    fold=optimize(split,costs,budget,whole)
                    held.append(miss(fold)[j])
                    folds.append(dict(test=src,session=sid,pct=pct,policy=label,miss=held[-1],
                         **{k:int(z) for k,z in zip(keys,np.minimum(size,fold*U))}))
                plans[label]=np.zeros(6,int)
                mm[label]=np.array(held)
            idx=np.random.default_rng(367).integers(0,len(ids[src]),(10000,len(ids[src])))
            for name,a in plans.items():
                assert sum(a)<=budget and mm[name].mean()>=mm['Hindsight'].mean()-1e-8
                eff=mm[name]-mm['Transfer']
                lo,hi=np.percentile(eff[idx].mean(1),[2.5,97.5])
                rows.append(dict(test=src,pct=pct,budget_bytes=budget*U,policy=name,miss=mm[name].mean(),
                        gain_over_none=(mm['None']-mm[name]).mean(),transfer_adv=eff.mean(),low=lo,high=hi,
                        **{k:('' if name in ('Local','WholeLocal') else int(z)) for k,z in zip(keys,np.minimum(size,a*U))}))
                for sid,missrate in zip(ids[src],mm[name]):
                    raw.append(dict(test=src,pct=pct,policy=name,session=sid,miss=missrate))
    save('cache.csv',rows);save('cache_sessions.csv',raw);save('cache_folds.csv',folds)
    print(pd.DataFrame(rows).pivot(index=['test','pct'],columns='policy',values='miss').round(3))
if __name__=='__main__':run()

