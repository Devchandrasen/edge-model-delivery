"""Post hoc all-mix feasibility check on 11 driving files. No prepositioning."""
from external_replay import *
import bisect,collections
def methods(keys):
    solver.out=OUT if keys==NEW else Path('../results')
    ps=solver.read('plans.csv')
    detail=[]
    for k in keys:
        stem=k+('_2097152' if keys==NEW else '_524288')
        fit,_,_,samples,ts=solver.load(stem)
        m=len(ts)//2
        menus=[[{tag:(b,samples[i,tag][r]) for tag,(b,d) in o.items()} for i,o in enumerate(fit)] for r in range(m,2*m)]
        plans={r['policy']:r['plan'].split() for r in ps if r['stem']==stem and r['floor']=='10'}
        options={}
        for name in ['Bytes','Robust','Mid','Slow','Ends']:
            bp=solver.point(fit,plans[name])[0]
            cost=np.array([solver.point(opt,plans[name])[1] for opt in menus])+ts[m:,None]
            options[name]=(bp,cost)
        optim=np.array([[min(d for b,d in o.values()) for o in opt] for opt in menus])
        options['Limit']=(options['Bytes'][0],optim[:,::-1].cumsum(1)[:,::-1]+ts[m:,None])
        detail.append((k,menus,ts[m:],options))
    solver.out=OUT
    return detail
def run():
    states={task:methods(keys) for task,keys in [('Large',NEW),('CIFAR',OLD)]}
    rows=[]
    for src,sid,dt,r,gap in american():
        if src!='Driving':continue
        for task,ms in [('Large',5000),('CIFAR',500)]:
            t,c,x=phases(src,sid,dt,r,gap,ms)
            offset=np.interp(x,t,c)
            for key,menus,tails,opt in states[task]:
                rng=np.random.default_rng(seed('cpu-523'+key+sid))
                inds=rng.integers(0,len(tails),len(x))
                D=ms*1e6
                values={}
                for pol,(p,st) in opt.items():
                    ok=np.empty(len(x),bool)
                    for a in range(0,len(x),10000):
                        sl=slice(a,a+10000)
                        # The last (minimum byte) boundary often decides impossibility.
                        slack=D-st[inds[sl]]
                        cap=np.interp(x[sl,None]+slack,t,c)-offset[sl,None]
                        ok[sl]=(slack[:,0]>=0)&(p<=cap).all(axis=1)
                    values[pol]=ok
                valid=np.logical_or.reduce([v for k,v in values.items() if k!='Limit'])
                assert not (valid & ~values['Limit']).any()
                need=np.flatnonzero(values['Limit']&~valid)
                solved=valid.copy()
                for j in need:
                    start=x[j];ii=inds[j]
                    def actual(y):
                        goal=offset[j]+y
                        idx=bisect.bisect_left(c,goal)
                        if idx==len(c) or t[idx-1]>start+D:return math.inf
                        return t[idx-1]+(goal-c[idx-1])*(t[idx]-t[idx-1])/(c[idx]-c[idx-1])-start
                    solved[j]=(solver.solve(menus[ii],actual)[1]+tails[ii]<=D)
                rows.append(dict(task=task,id=sid,key=key,n=len(x),ambiguous=len(need),Oracle=solved.sum(),
                         **{k:int(v.sum()) for k,v in values.items()}))
            print(sid,task,len(x),sum(d['ambiguous'] for d in rows),flush=True)
        solver.save('driving_ceiling.csv',rows)
    d=pd.DataFrame(rows)
    g=pd.read_csv(OUT/'external_sessions.csv')
    for k,z in d.groupby('task'):
        zero=g.query("task==@k and source=='Driving' and policy=='Empty' and pct==10").set_index('id').success
        assert (z.groupby('id').Bytes.sum()==zero.reindex(z.groupby('id').Bytes.sum().index)).all()
        print(k,(z.Oracle-z.Bytes).sum(),z.ambiguous.sum(),(100*z[['Bytes','Robust','Mid','Ends','Oracle']].div(z.n,axis=0)).mean())
if __name__=='__main__':run()
