"""Alternative numerical audit. No assumed shape for the adverse path."""
import sys,itertools,numpy as np
from pathlib import Path
from scipy.optimize import linprog
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import solver as s
def test():
    rng=np.random.default_rng(826020)
    out=[]
    for j in range(32):
        n=2+j%2
        low=float(rng.uniform(.1,2));high=low+float(rng.uniform(0,9))
        menu=[{str(k):(int(rng.integers(1,40)),float(rng.uniform(.5,60))) for k in range(2)} for _ in range(n)]
        plans=list(itertools.product(*menu))
        pp=[];ss=[]
        for plan in plans:
            pairs=[opts[k] for opts,k in zip(menu,plan)]
            pp.append([sum(x[0] for x in pairs[:i+1]) for i in range(n)])
            ss.append([sum(x[1] for x in pairs[i:]) for i in range(n)])
        P=np.array(pp);S=np.array(ss)
        xs=np.unique(P)
        # Every admissible completion difference depends only on these arrival times.
        # Free interval durations have independent box constraints. LP variable z
        # is constrained by every suffix term of a single comparator.
        gaps=np.diff(np.r_[0,xs])
        A=(P[:,:,None]>=xs[None,None,:]).astype(float)
        limits=[(low*x,high*x) for x in gaps]+[(None,None)]
        scores=[];nsolve=0
        for a in range(len(P)):
            best=-np.inf
            for i in range(n):
                for b in range(len(P)):
                    h=np.c_[A[b]-A[a,i],np.ones(n)]
                    ans=linprog(np.r_[np.zeros(len(xs)),-1.],A_ub=h,b_ub=S[a,i]-S[b],bounds=limits,method='highs')
                    assert ans.success
                    best=max(best,-ans.fun);nsolve+=1
            scores.append(best)
        fun=s.support(s.hull(menu,low,high)[0],low,high)
        test=np.array([s.value(menu,p,fun) for p in plans])
        ans=s.solve(menu,fun)
        error=max(np.max(abs(test-scores)),abs(ans[1]-min(scores)),abs(ans[1]-scores[plans.index(ans[2])]))
        assert error<1e-7
        out.append(dict(instance=j,blocks=n,plans=len(plans),programs=nsolve,error=error))
    s.save('lp_checks.csv',out)
    print(sum(r['plans'] for r in out),sum(r['programs'] for r in out),max(r['error'] for r in out))
if __name__=='__main__':test()
