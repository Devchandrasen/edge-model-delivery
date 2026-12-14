"""Exhaustive all-constant vs variable-service optimization for small synthetic tables."""
import numpy as np, itertools, json
from solver import point,hull,support,solve,save
rng=np.random.default_rng(7213)
res=[]
for t in range(1000):
    n=3
    menu=[]
    for block in range(n):
        b1,b2=sorted(map(int,rng.choice(np.arange(1,21),2,replace=False)))
        d1,d2=sorted(map(int,rng.choice(np.arange(1,101),2,replace=False)))
        menu.append({'0':(b1,d2),'1':(b2,d1)})
    plans=list(itertools.product(*menu))
    p,s=map(np.array,zip(*(point(menu,q) for q in plans)))
    i,j=np.triu_indices(n,1)
    r=np.unique(np.clip((s[:,i]-s[:,j])/(p[:,j]-p[:,i]),1.,10.))
    r=np.unique(np.r_[1.,10.,r])
    times=np.max(p[:,:,None]*r+s[:,:,None],axis=1)
    rc=(times-times.min(0)).max(1)
    x=np.unique(p)
    times=np.max(p[:,:,None]+9*np.minimum(p[:,:,None],x)+s[:,:,None],axis=1)
    rv=(times-times.min(0)).max(1)
    idx=np.where(rc<rc.min()+1e-8)[0]
    pick=idx[np.argmin(rv[idx])]
    k=np.argmin(rv)
    h=support(hull(menu,1,10)[0],1,10)
    assert abs(solve(menu,h)[1]-rv[k])<1e-6 and np.all(rc<=rv+1e-8)
    res.append(dict(instance=t,menu=json.dumps(menu),const_plan=''.join(plans[pick]),var_plan=''.join(plans[k]),
      const_opt=rc[pick],constant_on_variable=rv[pick],var_opt=rv[k],gap=rv[pick]-rv[k],
      pivot=x[np.argmax(times[pick]-times.min(0))],const_optima=len(idx)))
save('separation.csv',res)
print(sum(r['gap']>0 for r in res),max(res,key=lambda r:r['gap']))
