"""Paced loopback check for the 5 percent local-fold allocations.
One phase per session and each model whose prefix is nonzero. Paired binary outcomes.
Transmit complete available bytes through the last complete frame. Count truncation as a miss.
"""
import multiprocessing as mp,socket,time,csv,hashlib,struct,random,bisect
from physical import fill
def server(conn,sock):
    import numpy as np
    packet=conn.recv()
    conn.send(True)
    while True:
        msg=conn.recv()
        if msg is None:break
        cache,limit,ends,deadlines=msg
        data=memoryview(packet)
        start=time.perf_counter_ns()
        conn.send(start)
        prev=cache
        for end,ns in zip(ends,deadlines):
            gap=start+ns-time.perf_counter_ns()
            if gap>0:time.sleep(gap/1e9)
            sock.sendall(data[prev:end])
            prev=end
        assert prev==limit
        conn.send(True)
    sock.close()
def run(key,df,wins,stream,writer):
    import profile_blocks as pb
    from solver import load,read,point
    import torch,numpy as np
    stem=key+'_524288'
    fit,test,post,samples,ts=load(stem)
    seq=next(r['plan'].split() for r in read('plans.csv') if r['stem']==stem and int(r['floor'])==10 and r['policy']=='Bytes')
    bp,sd=point(test,seq)
    ids,head,sample=pb.getweights(pb.inp/(key+'.npz'))
    model,dst,extra=pb.receiver(key)
    chunk=pb.BLOCK
    packet=head+b''.join(pb.make_frame(ids[i*chunk:(i+1)*chunk],len(pb.splithead(head)[0]),mode) for i,mode in enumerate(seq))
    assert len(packet)==bp[-1]
    data=np.empty(len(ids),'f')
    def decode(i,z,book):pb.apply(z,book,data[i*chunk:(i+1)*chunk])
    def restore():
        pb.restore(data,sc,aux,dst,extra)
        return model(sample)
    book,sc,aux=pb.splithead(head)
    prev=len(head)
    for i,end in enumerate(bp):
        decode(i,packet[prev:end],book);prev=end
    ref=restore()
    for _ in range(3):restore()
    tx,rx=socket.socketpair();rx.settimeout(10)
    parent,child=mp.Pipe()
    worker=mp.Process(target=server,args=(child,tx));worker.start()
    tx.close();child.close()
    parent.send(packet);assert parent.recv()
    try:
        for source,name,t,cap,bins,start,_,_ in wins:
            amount=int(df.loc[name,key])
            if not amount:continue
            rng=random.Random(int(hashlib.sha256(('trial872'+name).encode()).hexdigest(),16))
            j=rng.randrange(len(start));t0=start[j];offset=np.interp(t0,t,cap)
            capacity=int(np.floor(np.interp(t0+5e8,t,cap)-offset))
            order=[0,amount];rng.shuffle(order)
            for cache in order:
                prefix=packet[:cache]
                num=int(np.searchsorted(bp,cache+capacity,side='right'))
                limit=max(int(bp[num-1]) if num else 0,cache)
                ends=list(range(cache+16384,limit,16384))+([limit] if limit>cache else [])
                def at(x):
                    if x<=cache:return 0
                    goal=offset+x-cache
                    ix=bisect.bisect_left(cap,goal)
                    return (t[ix-1]-t0)+(goal-cap[ix-1])*(t[ix]-t[ix-1])/(cap[ix]-cap[ix-1])
                deadlines=[int(at(z)) for z in ends]
                assert not deadlines or deadlines[-1]<=500000001
                predicted=num==len(bp) and max(at(x)+d for x,d in zip(bp,sd))+post<=500000000
                def get(left,right):
                    out=bytearray(right-left)
                    if left<cache:
                        out[:min(right,cache)-left]=prefix[left:right]
                    if right>cache:fill(rx,memoryview(out)[max(0,cache-left):])
                    return bytes(out)
                parent.send((cache,limit,ends,deadlines))
                start_ns=parent.recv()
                if num:
                    book,sc,aux=pb.splithead(get(0,len(head)))
                    a=len(head)
                    for i,end in enumerate(bp[:num]):
                        decode(i,get(a,end),book)
                        a=end
                ms=None;hit=False
                if num==len(bp):
                    pred=restore()
                    ms=(time.perf_counter_ns()-start_ns)/1e6
                    hit=ms<=500
                    assert torch.equal(ref,pred) and np.array_equal(data,book[ids])
                assert parent.recv()
                writer.writerow([source,name,j,key,cache,capacity,limit-cache,num,len(bp),int(predicted),int(hit),ms])
                stream.flush()
        print(key,flush=True)
    finally:
        parent.send(None);parent.close();rx.close();worker.join(10)
if __name__=='__main__':
    import torch,pandas as pd
    from traces import generate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    df=pd.read_csv('results/cache_folds.csv').query("pct==5 and policy=='Local'").set_index('session')
    wins=generate()
    with torch.inference_mode(),open('results/cache_loopback.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['source','session','phase_index','key','cache','capacity','sent','decoded','blocks','predicted_hit','hit','ms'])
        for key in df.columns[4:]:
            if df[key].max()>0:run(key,df,wins,f,w)
