"""Secondary analyses of frozen profiles. Run from the extracted archive root."""
from pathlib import Path
import sys,math,csv,time
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
S=R
sys.path.insert(0,str(S))
import solver as op
A=R/'analysis'
A.mkdir(exist_ok=True)
NAMES={'C10_160_118':'R10/118','C10_192_133':'R10/133','C100_192_148':'R100/148','C100_448_203':'R100/203','C100_384_238':'R100/238',
       'M10_int8':'M10','M100_int8':'M100','V10_int8':'V10','V100_int8':'V100','R50':'R50','CN':'ConvNeXt-T','ViT':'ViT-B/16'}
def certify(menu,low,high,sequence,H,reference):
    # The maximum over the two endpoints is a computable lower bound.
    lo,hi=8000/high,8000/low
    t0=time.perf_counter_ns()
    left,right=op.constant_cost(menu,lo),op.constant_cost(menu,hi)
    h0=lambda p:max(lo*p-left,hi*p-right)
    _,lb,q=op.solve(menu,h0)
    assert abs(op.value(menu,sequence,h0)-lb)<1e-3
    fore=(time.perf_counter_ns()-t0)/1e6
    p,s=op.point(menu,sequence)
    ub=op.value(menu,sequence,H)
    # A candidate can be certified independently by a known-path calculation at each of its own prefixes.
    start=time.perf_counter_ns()
    proof=-math.inf; count=0
    for x,y in zip(p,s):
        def path(z):return lo*z+(hi-lo)*min(z,x)
        proof=max(proof,hi*x+y-op.solve(menu,path)[1]);count+=1
    assert abs(proof-ub)<1e-3
    assert lb-1e-3<=reference<=ub+1e-3
    return dict(endpoint_ms=fore,certificate_ms=(time.perf_counter_ns()-start)/1e6,lower=lb/1e6,upper=ub/1e6,
                exact=reference/1e6,residual=max(0.,ub-lb)/1e6,excess=max(0.,ub-reference)/1e6,tests=count)
def process():
    rows=[];curves=[];bounds=[]
    for db in (S,S/'replication'):
        op.out=db/'results'
        plans=pd.read_csv(op.out/'plans.csv')
        for stem,grp in plans.groupby('stem'):
            key,n=stem.rsplit('_',1)
            fit,test,tail,samples,ts=op.load(stem)
            primary=int(n)==(524288 if db==S else 2097152)
            for floor,d in grp.groupby('floor'):
                ref=d.set_index('policy');seq=tuple(ref.loc['Ends','plan'].split())
                lo=8000/(floor*100);hi=8000/floor
                H=op.support(op.hull(fit,lo,hi)[0],lo,hi)
                z=certify(fit,floor,floor*100,seq,H,ref.loc['Robust','fit_regret_ms']*1e6)
                bounds.append(dict(key=key,model=NAMES[key],indices=int(n),blocks=len(fit),primary=primary,floor=floor,**z))
            if not primary:continue
            ref=grp[grp.floor==10].set_index('policy')
            seqs={k:r.plan.split() for k,r in ref.iterrows()}
            ptable={k:op.point(test,seq) for k,seq in seqs.items()}
            # Every operand within a row uses the same second-half median CPU costs.
            for k,(p,s) in ptable.items():
                row=dict(key=key,model=NAMES[key],policy=k,bytes=int(p[-1]),decode=s[0]/1e6,postlude=tail/1e6)
                for rate in (10,100,250,500,1000):
                    row['ms'+str(rate)]=(np.max(p*(8000/rate)+s)+tail)/1e6
                row.update(fit=ref.loc[k,'fit_regret_ms'],regret=ref.loc[k,'check_regret_ms'])
                rows.append(row)
            for rate in np.geomspace(10,1000,81):
                beta=8000/rate
                opt=op.constant_cost(test,beta)
                for k,(p,s) in ptable.items():
                    v=(np.max(p*beta+s)-opt)/1e6
                    assert -1e-6<=v<=ref.loc[k,'check_regret_ms']+1e-6
                    curves.append(dict(key=key,model=NAMES[key],policy=k,rate=rate,regret=max(v,0),oracle_ms=(opt+tail)/1e6))
            print(key,len(fit),'profiles',flush=True)
            for ns,vals in [('constant_sweep',curves),('performance',rows),('endpoint_certificate',bounds)]:
                pd.DataFrame(vals).to_csv(A/(ns+'.csv'),index=False)
    pd.DataFrame(bounds).to_csv(A/'endpoint_certificate.csv',index=False)
    print(pd.DataFrame(bounds)[['key','indices','floor','lower','upper','exact','residual','excess']].round(6).to_string(index=False))
if __name__=='__main__':process()
