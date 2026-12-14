"""Exploratory controls at 5 and 10 percent. Hold out one session at a time."""
from cache import thresholds_by_model,U,keys,save,optimize
import numpy as np,itertools,pandas as pd
def run():
    size,obs=thresholds_by_model()
    cost=(size+U-1)//U
    ranks=np.array(list(itertools.permutations(1/np.arange(1,7,dtype=float))))
    ranks/=ranks.sum(1,keepdims=True)
    allrows=[];sensitivity=[]
    for src in ['BE','IE']:
        ids=sorted({name for s,name,k in obs if s==src})
        gains=[]
        for key,n,b in zip(keys,cost,size):
            q=[obs[src,s,key] for s in ids]
            gains.append(np.array([np.searchsorted(v,np.minimum(np.arange(n+1)*U,b),'right')/len(v) for v in q]))
        for pct in [5,10]:
            B=int(pct*size.sum()//(100*U))
            # All allocations with any number of complete files and at most one partial.
            choices=set()
            for bits in itertools.product([0,1],repeat=6):
                a=cost*bits
                if a.sum()>B:continue
                for i in np.flatnonzero(a==0):
                    b=a.copy();b[i]=min(B-a.sum(),cost[i])
                    choices.add(tuple(b))
            options=np.array(sorted(choices))
            small=np.zeros(6,int)
            for i in size.argsort():small[i]=min(cost[i],B-small.sum())
            deltas=[]
            for j,sid in enumerate(ids):
                train=[np.delete(x,j,axis=0).mean(0) for x in gains]
                f=optimize(train,cost,B,False)
                values=np.sum([train[i][options[:,i]] for i in range(6)],axis=0)
                single=options[np.argmax(values)]
                assert sum(g[k] for g,k in zip(train,f))>=max(values)-1e-8
                def score(a):return np.array([g[j,k] for g,k in zip(gains,a)])
                x=score(f)
                gains_one=100*(x-score(single))
                diff=100*(x-score(small))
                deltas.append(diff)
                allrows.append(dict(source=src,pct=pct,session=sid,local=100*(1-x.mean()),one_partial=100*(1-score(single).mean()),
                    gain_vs_one=gains_one.mean(),gain_vs_small=diff.mean(),one_plan=' '.join(map(str,single))))
            gap=ranks@np.mean(deltas,axis=0)
            sensitivity.append(dict(source=src,pct=pct,low=min(gap),median=np.median(gap),high=max(gap),
                losses=sum(gap< -1e-9),ties=sum(abs(gap)<1e-9),wins=sum(gap>1e-9)))
    save('one_partial.csv',allrows);save('skew.csv',sensitivity)
    print(pd.DataFrame(allrows).groupby(['source','pct']).mean(numeric_only=True))
    print(pd.DataFrame(sensitivity))
if __name__=='__main__':run()
