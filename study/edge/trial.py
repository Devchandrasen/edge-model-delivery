"""Paired local transfer and activation on physical NPU, one compiled model per request."""
import multiprocessing as mp, time, csv, json, socket, random, struct, platform
from pathlib import Path
def sender(pipe,sock):
    from physical import server
    server(pipe,sock)
def experiment(core,key,rng,w,f):
    from npu_base import fixture,execute,pb,S,torch,np,hashlib
    from physical import fill,server
    ids,head,sample,net,dst,extra,gold,sha=fixture(key)
    code,sc,side=pb.splithead(head)
    with (S/'results'/'plans.csv').open() as inp:
        plans={q['policy']:q for q in csv.DictReader(inp) if q['stem']==key+'_'+str(pb.BLOCK) and int(q['floor'])==10}
    policies=['Bytes','Robust','Z19']
    if plans['Grid41']['plan']!=plans['Robust']['plan']:policies.append('Grid41')
    packets={};frames={};storage={}
    a=np.empty_like(gold)
    for tag in policies:
        items=[head]
        for j,m in enumerate(plans[tag]['plan'].split()):
            sl=slice(j*pb.BLOCK,(j+1)*pb.BLOCK)
            if (j,m) not in frames:frames[j,m]=pb.make_frame(ids[sl],len(code),m)
            frame=frames[j,m];pb.apply(frame,code,a[sl])
            items.append(frame)
        packets[tag]=b''.join(items)
        assert a.tobytes()==gold.tobytes() and len(packets[tag])==int(plans[tag]['bytes'])
        storage[tag]=b''
    label='Prefix1MiB'
    packets[label]=packets['Bytes'][1048576:]
    storage[label]=packets['Bytes'][:1048576]
    policies.append(label)
    x=sample.numpy()
    ref,g,compiled,req,_,dev=execute(core,net,x,True)
    cpu=core.compile_model(g,'CPU',{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':1})
    cpu_diff=float(abs(cpu([x])[0]-net(sample).numpy()).max())
    assert cpu_diff<.001
    del g,compiled,req,cpu
    print('ready',key,policies,dev,'cpu_err',cpu_diff,flush=True)
    tx,rx=socket.socketpair()
    rx.settimeout(30)
    parent,child=mp.Pipe()
    worker=mp.Process(target=server,args=(child,tx))
    worker.start();tx.close();child.close()
    parent.send(packets);assert parent.recv()
    rounds=[(r,rate) for r in range(10) for rate in (100,1000)]
    rng.shuffle(rounds)
    now=time.perf_counter_ns
    try:
        for pair,(r,rate) in enumerate(rounds):
            rng.shuffle(policies)
            for order,tag in enumerate(policies):
                prefix=memoryview(storage[tag])
                pos=0
                def get(n):
                    nonlocal pos
                    b=bytearray(n);v=memoryview(b)
                    k=min(n,len(prefix)-pos)
                    if k:v[:k]=prefix[pos:pos+k];pos+=k
                    if k<n:fill(rx,v[k:])
                    return b
                a.fill(np.nan)
                parent.send((tag,0,rate,rate))
                rawhead=get(len(head))
                cc,scale,aux=pb.splithead(rawhead)
                paid=0
                for j in range(0,len(ids),pb.BLOCK):
                    header=get(9)
                    _,n,k=struct.unpack('<BII',header)
                    block=get(k);endrx=now()
                    pb.apply(bytes(header+block),cc,a[j:j+n])
                    paid+=9+k
                decode=now()
                pb.restore(a,scale,aux,dst,extra)
                restored=now()
                y,g,model,task,times,dev=execute(core,net,x,True,restored)
                # Stop at the synchronous result, excluding all subsequent device and hash checks.
                done=restored+round(sum(times)*1e6)
                start,sent=parent.recv()
                assert len(rawhead)+paid==len(packets[tag])+len(prefix)
                assert rawhead==head and a.tobytes()==gold.tobytes()
                assert hashlib.sha256(np.concatenate(dst).tobytes()).hexdigest()==sha
                assert np.concatenate(extra).tobytes()==side.tobytes()
                assert np.isfinite(y).all() and y.argmax()==ref.argmax()
                w.writerow([key,pair,r,rate,order,tag,len(packets[tag]),len(prefix),dev[0],(sent-start)/1e6,
                    (endrx-start)/1e6,(decode-start)/1e6,(restored-start)/1e6,*times,(done-start)/1e6,int(done-start<=500e6),
                    int(y.argmax()),int(ref.argmax()),float(abs(y-ref).max()),cpu_diff,sha])
                f.flush()
                del model,g,task,y
            print(key,pair+1,'/20',rate,'Mbit/s',flush=True)
    finally:
        parent.send(None);parent.close();rx.close();worker.join(10)
if __name__=='__main__':
    from npu_base import D,setup,ov,torch,np
    core=setup()
    rng=random.Random(65409)
    sysinfo={k:str(core.get_property('NPU',k)) for k in ['FULL_DEVICE_NAME','NPU_DRIVER_VERSION','NPU_COMPILER_VERSION','NPU_COMPILER_TYPE','DEVICE_ARCHITECTURE']}
    sysinfo.update(os=platform.platform(),torch=torch.__version__,openvino=ov.__version__,numpy=np.__version__,bypass_umd_caching_requested=True,seed=65409)
    (D/'environment.json').write_text(json.dumps(sysinfo,indent=2))
    with torch.inference_mode(),(D/'physical.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('key,pair,round,rate,order,policy,network_bytes,cached_bytes,execution_device,sent_ms,received_ms,decoded_ms,restored_ms,graph_ms,compile_ms,request_infer_ms,total_ms,hit500,prediction,npu_reference,max_logit_diff,cpu_graph_error,sha256'.split(','))
        for key in ['C10_192_133','C100_448_203']:
            experiment(core,key,rng,w,f)
