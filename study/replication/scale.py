"""Catalog optimization stress test. Templates come only from BE and IE, never the target cohort."""
from external_replay import *
import time
def hull(y):
    pts=[]
    # Least concave majorant on integer slot indices.
    for j,v in enumerate(y):
        while len(pts)>1:
            a,b=pts[-2:]
            if (y[b]-y[a])*(j-b)>(v-y[b])*(b-a):break
            pts.pop()
        pts.append(j)
    return pts
def allocate(curves,w,budget):
    pieces=[]
    for j,y in enumerate(curves):
        pts=hull(y)
        for a,b in zip(pts,pts[1:]):
            slope=(y[b]-y[a])*w[j]/(b-a)
            if slope>0:pieces.append((-slope,j,a,b))
    pieces.sort()
    x=np.zeros(len(w),dtype=int);left=budget
    ub=sum(v*g[0] for v,g in zip(w,curves))
    for neg,j,a,b in pieces:
        if left<=0:break
        assert x[j]==a
        extra=min(b-a,left)
        ub-=neg*extra
        x[j]+=extra;left-=extra
    actual=sum(w[i]*y[k] for i,(y,k) in enumerate(zip(curves,x)))
    assert sum(x)<=budget and -1e-9<=ub-actual<=max(w)+1e-9
    return x,actual,ub,len(pieces)
def templates():
    res={}
    for keys,ms in [(OLD,500),(NEW,5000)]:
        jobs,bs=prepare(keys,65536)
        srcs={'BE':[],'IE':[]}
        for src,sid,dt,r,gap in training():
            t,c,start=phases(src,sid,dt,r,gap,ms)
            req=calc(sid,start,t,c,jobs,ms)
            srcs[src].append([np.searchsorted(rr,np.minimum(b,np.arange((b+65535)//65536+1)*65536),'right')/len(rr) for rr,b in zip(req,bs)])
        for j,k in enumerate(keys):
            res[k]=np.mean([np.mean([z[j] for z in L],axis=0) for L in srcs.values()],axis=0)
    np.savez(OUT/'source_utility.npz',**res)
    return res
def measure(lib):
    rng=np.random.default_rng(3387)
    checks=[]
    for i in range(160):
        m=rng.integers(3,11)
        curves=[np.r_[0.,np.sort(rng.random(rng.integers(2,32)))] for j in range(m)]
        w=rng.dirichlet(np.ones(m));sizes=np.array([len(y)-1 for y in curves]);cap=int(rng.uniform(.01,.96)*sum(sizes))
        ans,actual,ub,_=allocate(curves,w,cap)
        exact=optimize([y*v for y,v in zip(curves,w)],sizes,cap,False)
        opt=sum(y[k]*v for y,k,v in zip(curves,exact,w))
        assert actual<=opt+1e-9 and opt<=ub+1e-9
        checks.append(dict(trial=i,models=m,capacity=cap,feasible=actual,opt=opt,bound=ub))
    solver.save('hull_checks.csv',checks)
    gen=np.random.default_rng(973)
    rows=[]
    for m in [10,100,1000,10000]:
        curves=[list(lib.values())[j] for j in gen.integers(0,len(lib),m)]
        cost=np.array([len(g)-1 for g in curves])
        budget=int(cost.sum()//10)
        for kind in ['Uniform','Zipf']:
            w=np.ones(m) if kind=='Uniform' else 1/gen.permutation(np.arange(1,m+1))
            w/=w.sum()
            for r in range(3):
                t=time.perf_counter()
                ans,actual,ub,segments=allocate(curves,w,budget)
                sec=time.perf_counter()-t
                rows.append(dict(n=m,request=kind,rep=r,slots=budget,points=sum(cost)+m,segments=segments,seconds=sec,
                               feasible=actual,upper=ub,gap_pp=max(0,ub-actual)*100))
            print(rows[-1],flush=True)
            solver.save('scale.csv',rows)
if __name__=='__main__':
    measure(templates() if '--stored' not in sys.argv else dict(np.load(OUT/'source_utility.npz')))
