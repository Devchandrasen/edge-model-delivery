"""Full CIFAR test sets, batch one, original order. No timing overlap with transfer trials."""
from npu_base import *
import json
core=setup()
rng=np.random.default_rng(41572)
summary=[]
with torch.inference_mode():
    for d,key in [(100,'C100_448_203'),(10,'C10_192_133')]:
        prepare.inp=S/'inputs'
        if not os.getenv('C10_ROOT'):os.environ['C10_ROOT']=str(S/'inputs')
        # Reproduce the original CIFAR normalization exactly, including float rounding.
        # CUDA is used only for preprocessing outside all inference measurements.
        x,labels=prepare.images(d,False,'cuda')
        x=x.cpu()
        ids,head,sample,net,dst,extra,gold,sha=fixture(key)
        assert torch.equal(x[0:1],sample)
        with np.load(S/'results'/('predictions'+str(d)+'.npz')) as z:
            ref=z[key]
            assert np.array_equal(labels,z['label'])
        _,g,cm,task,_,dev=execute(core,net,sample.numpy(),True)
        # Verify static graph conversion against PyTorch on 32 fixed examples before NPU scoring.
        host=core.compile_model(g,'CPU',{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':1})
        err=[];cpu_agree=[]
        for i in np.linspace(0,len(x)-1,32).astype(int):
            p=net(x[i:i+1]).numpy()
            logits=host([x[i:i+1].numpy()])[0]
            err.append(float(abs(logits-p).max()))
            cpu_agree.append(p.argmax()==logits.argmax())
        assert max(err)<.001 and all(cpu_agree)
        times=[];pred=[]
        for i in range(len(labels)):
            batch=x[i:i+1].numpy()
            t=time.perf_counter_ns()
            out=task.infer([batch])[0]
            times.append(time.perf_counter_ns()-t)
            assert np.isfinite(out).all()
            pred.append(out.argmax())
            if (i+1)%2000==0: print(key,i+1,flush=True)
        y=np.asarray(pred)
        np.savez_compressed(D/('test_'+str(d)+'.npz'),pred=y,label=labels,ref=ref,ns=times)
        a=y==labels;b=ref==labels;n=len(y)
        outcomes=np.array([(a&~b).sum(),(b&~a).sum(),(a==b).sum()])
        z=rng.multinomial(n,outcomes/n,10000)
        lo,hi=np.quantile((z[:,0]-z[:,1])*100/n,[.025,.975])
        row=dict(model=key,execution_device=dev[0],n=n,ref_correct=int(b.sum()),npu_correct=int(a.sum()),changed=int((y!=ref).sum()),gained=int(outcomes[0]),lost=int(outcomes[1]),delta_pp=round(100*(a.mean()-b.mean()),6),low_pp=float(lo),high_pp=float(hi),median_ms=float(np.median(times)/1e6),p95_ms=float(np.quantile(times,.95)/1e6),cpu_check_max_error=max(err),sha256=sha)
        summary.append(row)
        print(row,flush=True)
        (D/'test_summary.json').write_text(json.dumps(summary,indent=2))
        del host,cm,g,task,x
