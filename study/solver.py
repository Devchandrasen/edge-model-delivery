"""Ordered lossless block delivery. All durations in ns, sizes in bytes."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import itertools, csv, math, time, bisect
out=Path('results')
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

def load(stem):
    rows=read('profile_'+stem+'.csv')
    samples=defaultdict(dict); sizes={}
    for r in rows:
        x=(int(r['block']),r['tag'])
        samples[x][int(r['trial'])]=int(r['decode_ns'])
        sizes[x]=int(r['bytes'])
    n=1+max(i for i,_ in samples)
    m=len(next(iter(samples.values())))//2
    assert all(sorted(x)==list(range(m*2)) for x in samples.values())
    def make(a,b):
        return [{t:(sizes[i,t],float(np.median([s[j] for j in range(a,b)]))) for (i,t),s in samples.items() if i==k} for k in range(n)]
    ps=read('post_'+stem+'.csv')
    post=np.array([int(r['restore_ns'])+int(r['infer_ns']) for r in ps])
    return make(0,m),make(m,2*m),np.median(post[m:]),samples,post

def frontier(xs):
    # Coordinate-wise minimization. The first two entries are the objectives.
    best=math.inf; kept=[]
    for x in sorted(xs):
        if x[1]<best:
            best=x[1];kept.append(x)
    return kept

def prefixes(menu,T):
    # Pareto pairs of total bytes and completion time, with a witness.
    labels=[[(0,-math.inf,())]]
    for opts in menu:
        labels.append(frontier((p+b,max(f,T(p+b))+d,plan+(t,)) for p,f,plan in labels[-1] for t,(b,d) in opts.items()))
    return labels
def solve(menu,T):
    return min(prefixes(menu,T)[-1],key=lambda z:(z[1],z[0]))

def hull(menu,lo,hi):
    # lo, hi denote FAST and SLOW time per byte, respectively.
    assert 0<=lo<=hi
    pre=prefixes(menu,lambda x:hi*x)
    suff=[[(0,-math.inf)]]
    for opts in reversed(menu):
        suff.append(frontier((s+d,lo*b+max(s+d,g)) for s,g in suff[-1] for b,d in opts.values()))
    pairs=[]
    work=0
    for prefix,suffix in zip(pre,reversed(suff)):
        # A = prefix finish plus all tail decodes, B = fast tail finish with prefix bytes
        work+=len(prefix)*len(suffix)
        for p,f,_ in prefix:
            pairs=frontier(pairs+[(f+s,lo*p+g) for s,g in suffix])
    return pairs,work,max(map(len,pre)),max(map(len,suff))

def support(pairs,lo,hi):
    # A increases, B decreases. Only the two neighboring cuts can maximize the minimum.
    offsets=[a-b for a,b in pairs]
    def H(p):
        y=(hi-lo)*p
        j=bisect.bisect_left(offsets,y)
        return max(lo*p-pairs[j-1][1] if j else -math.inf,hi*p-pairs[j][0] if j<len(pairs) else -math.inf)
    return H

def point(menu,plan):
    b,d=zip(*(opts[t] for opts,t in zip(menu,plan,strict=True)))
    return np.cumsum(b),np.cumsum(d[::-1])[::-1]
def value(menu,plan,T):
    p,s=point(menu,plan)
    return max(T(int(x))+y for x,y in zip(p,s))
def basic(menu):
    smallest=tuple(min(o,key=o.get) for o in menu)
    fastest=tuple(min(o,key=lambda t:o[t][::-1]) for o in menu)
    homogeneous={t:tuple(t if t in o else 'Raw' for o in menu) for t in sorted(set().union(*menu))}
    return {'Bytes':smallest,'Decode':fastest,**homogeneous}
def opt_rate(menu,rate):
    return solve(menu,lambda x:8000*x/rate)[2]
def constant_cost(menu,beta):
    # Value only. Batch labels with identical duration and discard dominated histories.
    x=np.array([0.]);f=np.array([-np.inf])
    for o in menu:
        b,d=np.array(frontier(o.values())).T
        p=x[:,None]+b
        t=(np.maximum(f[:,None],p*beta)+d).ravel()
        p=p.ravel()
        rank=np.lexsort((t,p))
        times=t[rank]
        keep=rank[np.r_[True,np.minimum.accumulate(times)[:-1]>times[1:]]]
        x=p[keep];f=t[keep]
    return f[-1]
def robust(menu,left,right):
    lo,hi=8000/right,8000/left
    pairs,work,w1,w2=hull(menu,lo,hi)
    H=support(pairs,lo,hi)
    labels=prefixes(menu,H)
    size,bound,plan=min(labels[-1],key=lambda e:(e[1],e[0]))
    return plan,H,dict(bound_ms=bound/1e6,bytes=size,hull=len(pairs),pairs=work,prefix=w1,suffix=w2,robust_width=max(map(len,labels)))
def tiny_check():
    rng=np.random.default_rng(635178)
    rows=[]
    for i in range(1000):
        n=2+i%4
        modes=2+(i%3==1)
        menu=[{str(t):(int(rng.integers(1,31)),int(rng.integers(1,80))) for t in range(modes)} for _ in range(n)]
        lo=[0,.25,1,2,3][i%5]
        hi=[3,4,5,7][i%4]
        pairs,*_=hull(menu,lo,hi)
        H=support(pairs,lo,hi)
        solution=solve(menu,H)
        plans=list(itertools.product(*menu))
        p,s=map(np.array,zip(*(point(menu,q) for q in plans)))
        breaks=np.unique(p)
        def exhaustive(xx):
            finish=np.max(s[:,:,None]+lo*p[:,:,None]+(hi-lo)*np.minimum(p[:,:,None],xx),axis=1)
            return np.max(finish-np.min(finish,axis=0),axis=1)
        regret=exhaustive(breaks)
        via=np.max(np.array([[H(int(t)) for t in r] for r in p])+s,axis=1)
        err=max(float(np.max(np.abs(regret-via))),abs(min(regret)-solution[1]),abs(regret[plans.index(solution[2])]-solution[1]))
        # Additional non-extreme inverse service functions.
        paths=np.r_[np.zeros((1,7)),rng.uniform(lo,hi,(int(np.max(p)),7))].cumsum(axis=0)
        costs=np.max(paths[p]+s[:,:,None],axis=1)
        over=float(np.max(costs-np.min(costs,axis=0)-via[:,None]))
        assert err<1e-7 and over<1e-7
        rows.append(dict(instance=i,blocks=n,options=modes,plans=len(plans),breaks=len(breaks),max_error=err,overrun=max(0,over)))
    save('exhaustive.csv',rows)
    print('exhaustive',sum(r['plans'] for r in rows),'plans',sum(r['breaks']*r['plans'] for r in rows),'plan-path checks')

def main():
    tiny_check()
    rows=[];metrics=[]
    import sys
    if '--resume' in sys.argv:
        rows=read('plans.csv');metrics=read('solver_stats.csv')
    for path in sorted(out.glob('profile_*.csv'),key=lambda p:(not p.stem.endswith('_524288'),p.name)):
        stem=path.stem[8:]
        if any(m['stem']==stem for m in metrics):continue
        fit,test,post,_,_=load(stem)
        for l,r in [(10,1000),(100,10000)]:
            start=time.perf_counter_ns()
            plan,H,log=robust(fit,l,r)
            solve_ms=(time.perf_counter_ns()-start)/1e6
            plan2,H2,_=robust(test,l,r)
            B=basic(fit)
            B.update(Mid=opt_rate(fit,(l*r)**.5),Slow=opt_rate(fit,l),Fast=opt_rate(fit,r),Robust=plan)
            # 41-point constant-rate adversary, including the two endpoints.
            grid=[]
            for rate in np.geomspace(l,r,41):
                beta=8000/float(rate)
                grid.append((beta,constant_cost(fit,beta)))
            for label,subset in [('Ends',grid[::40]),('Grid41',grid)]:
                B[label]=solve(fit,lambda x:max(beta*x-f for beta,f in subset))[2]
            for name,seq in B.items():
                X,Y=point(fit,seq)
                cut=int(X[np.argmax([H(int(x))+y for x,y in zip(X,Y)])])
                T=lambda z:(8000/r)*z+(8000/l-8000/r)*min(cut,z)
                witness=(value(fit,seq,T)-solve(fit,T)[1])/1e6
                cert=value(fit,seq,H)/1e6
                assert abs(witness-cert)<1e-6 and cert+1e-6>=log['bound_ms']
                rows.append(dict(stem=stem,floor=l,policy=name,bytes=int(X[-1]),decode_ms=Y[0]/1e6,fit_regret_ms=cert,
                                 check_regret_ms=value(test,seq,H2)/1e6,check_optimum_ms=value(test,plan2,H2)/1e6,cut_byte=cut,witness_ms=witness,plan=' '.join(seq)))
            metrics.append(dict(stem=stem,floor=l,n=len(fit),log10_plans=sum(math.log10(len(o)) for o in fit),solve_ms=solve_ms,**log))
            print(stem,l,round(log['bound_ms'],4),round(solve_ms,2),log['hull'],log['robust_width'],flush=True)
        save('plans.csv',rows);save('solver_stats.csv',metrics)
if __name__=='__main__':main()
