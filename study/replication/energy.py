"""Direct NVIDIA device energy per reload and inference. No network or idle correction."""
from large import *
import random,pynvml as nv,copy,platform
def mj(h):return nv.nvmlDeviceGetTotalEnergyConsumption(h)
@torch.inference_mode()
def experiment(key,h,w,stream):
    stem=key+'_'+str(BLOCK)
    ref_cpu=load_net(key)
    quant_cpu=copy.deepcopy(ref_cpu)
    ids,head=quantize(quant_cpu)
    assert digest(quant_cpu)==next(r['hash'] for r in read('large_accuracy.csv') if r['key']==key)
    x=sample(key).cuda()
    gpu=copy.deepcopy(ref_cpu).to('cuda').eval()
    target=list(gpu.state_dict().values())
    a=list(ref_cpu.state_dict().values())
    b=list(quant_cpu.state_dict().values())
    dst,extras=groups(quant_cpu)
    book,sc,side=splithead(head)
    data=np.empty(len(ids),'f')
    plan=next(r for r in read('plans.csv') if r['stem']==stem and r['floor']=='10' and r['policy']=='Bytes')
    frames=[make_frame(ids[i*BLOCK:(i+1)*BLOCK],len(book),tag) for i,tag in enumerate(plan['plan'].split())]
    assert len(head)+sum(map(len,frames))==int(plan['bytes'])
    raw=[make_frame(ids[i:i+BLOCK],len(book),'Raw') for i in range(0,len(ids),BLOCK)]
    gpu_ids=torch.empty(len(ids),device='cuda',dtype=torch.uint8)
    cpu_ids=np.empty_like(ids);cpu_ids_t=torch.from_numpy(cpu_ids)
    scales_cpu=torch.from_numpy(sc.copy())
    scales_gpu=torch.empty_like(scales_cpu,device='cuda')
    matrix_names={name+'.weight' for name,m in gpu.named_modules() if isinstance(m,(nn.Linear,nn.Conv2d))}
    matrix_names.update({name+'.in_proj_weight' for name,m in gpu.named_modules() if isinstance(m,nn.MultiheadAttention)})
    gpumat=[];other=[]
    for j,(name,v) in enumerate(gpu.state_dict().items()):
        if name in matrix_names:gpumat.append(v.view(v.shape[0],-1))
        else:other.append((v,b[j]))
    def transfer(values):
        for v,s in zip(target,values):v.copy_(s,non_blocking=True)
    def once(mode):
        if mode=='FP32':
            transfer(a)
        elif mode in ('ByteCPU','RawCPU'):
            for i,pkt in enumerate(frames if mode=='ByteCPU' else raw):apply(pkt,book,data[i*BLOCK:(i+1)*BLOCK])
            restore(data,head,dst,extras)
            transfer(b)
        elif mode=='ByteGPU':
            for i,pkt in enumerate(frames):
                tag,n,buf=unframe(pkt)
                cpu_ids[i*BLOCK:i*BLOCK+n]=decode(buf,n,len(book),tag)
            gpu_ids.copy_(cpu_ids_t,non_blocking=True)
            scales_gpu.copy_(scales_cpu,non_blocking=True)
            for v,s in other:v.copy_(s,non_blocking=True)
            p=k=0
            for u in gpumat:
                u.copy_(gpu_ids[p:p+u.numel()].view(u.shape))
                u.sub_(127.).mul_(scales_gpu[k:k+len(u),None])
                p+=u.numel();k+=len(u)
            assert p==len(ids) and k==len(sc)
        else:raise KeyError(mode)
        y=gpu(x)
        torch.cuda.synchronize()
        return y
    modes=['FP32','RawCPU','ByteCPU','ByteGPU']
    times={}
    yref=once('ByteCPU')
    for mode in modes:
        y=once(mode)
        if mode!='FP32':
            assert torch.equal(yref,y)
            for v,s in zip(target,b):assert torch.equal(v.cpu(),s)
        else:
            for v,s in zip(target,a):assert torch.equal(v.cpu(),s)
        ts=[]
        for _ in range(3):
            t=clock();once(mode);ts.append((clock()-t)*1e-9)
        times[mode]=max(3,int(np.ceil(.70/np.median(ts))))
    rng=random.Random(93487)
    for r in range(10):
        rng.shuffle(modes)
        for position,mode in enumerate(modes):
            reps=times[mode]
            once(mode)
            torch.cuda.reset_peak_memory_stats()
            b0=mj(h);t0=clock()
            for i in range(reps):y=once(mode)
            elapsed=(clock()-t0)*1e-9;b1=mj(h)
            assert b1>b0
            if mode!='FP32':assert torch.equal(yref,y)
            w.writerow([key,r,position,mode,reps,elapsed,b0,b1,(b1-b0)/1000/reps,elapsed*1000/reps,torch.cuda.max_memory_allocated()])
            stream.flush()
        print(key,r,flush=True)
def main():
    import csv,json
    deterministic()
    nv.nvmlInit()
    assert torch.cuda.device_count()==1
    h=nv.nvmlDeviceGetHandleByIndex(0)
    def idle():
        t=clock();a=mj(h);time.sleep(3)
        return (mj(h)-a)/1000/((clock()-t)*1e-9)
    meta=dict(gpu=nv.nvmlDeviceGetName(h),driver=nv.nvmlSystemGetDriverVersion(),torch=torch.__version__,power_start_w=idle())
    with open(OUT/'gpu_trials.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['key','round','position','mode','reps','seconds','start_mj','end_mj','J','ms','peak_bytes'])
        for k in SPECS:
            experiment(k,h,w,f)
            gc.collect();torch.cuda.empty_cache()
    meta['power_end_w']=idle()
    (OUT/'gpu.json').write_text(json.dumps(meta,indent=2))
    nv.nvmlShutdown()
if __name__=='__main__':main()
