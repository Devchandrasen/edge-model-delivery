"""Local paced transmission, separate sender process and persistent receiver."""
import multiprocessing as mp, socket, time, struct, csv, random
def server(conn,sock):
    clock=time.perf_counter_ns
    try:
        packets=conn.recv()
        conn.send(True)
        while True:
            msg=conn.recv()
            if msg is None:break
            tag,pivot,slow,fast=msg
            data=memoryview(packets[tag])
            start=clock()
            for i in range(0,len(data),16384):
                end=min(len(data),i+16384)
                target=start+8000*min(end,pivot)/slow+8000*max(end-pivot,0)/fast
                wait=target-clock()
                if wait>0:time.sleep(wait/1e9)
                sock.sendall(data[i:end])
            conn.send((start,clock()))
    finally:
        conn.close();sock.close()
def fill(sock,buf):
    s=memoryview(buf)
    while len(s):
        count=sock.recv_into(s)
        if count<=0:raise EOFError()
        s=s[count:]
def run(key,writer,output):
    import profile_blocks as pb
    from solver import read
    import torch,numpy as np
    ids,head,sample=pb.getweights(pb.inp/(key+'.npz'))
    book,scales,side=pb.splithead(head)
    model,dst,extra=pb.receiver(key)
    data=np.empty(len(ids),'f')
    chunk=pb.BLOCK
    selected={r['policy']:r for r in read('plans.csv') if r['stem']==key+'_'+str(chunk) and int(r['floor'])==10}
    names=['Bytes','Z19','Grid41','Robust']
    packets={};frames={}
    for tag in names:
        modes=selected[tag]['plan'].split()
        chunks=[]
        for i,mode in enumerate(modes):
            if (i,mode) not in frames:frames[i,mode]=pb.make_frame(ids[i*chunk:(i+1)*chunk],len(book),mode)
            b=frames[i,mode];chunks.append(b)
            pb.apply(b,book,data[i*chunk:(i+1)*chunk])
        packets[tag]=head+b''.join(chunks)
        assert len(packets[tag])==int(selected[tag]['bytes'])
        assert np.array_equal(data,book[ids])
    pb.restore(data,scales,side,dst,extra)
    ref=model(sample)
    for _ in range(5):model(sample)
    tx,rx=socket.socketpair()
    rx.settimeout(20)
    parent,child=mp.Pipe()
    worker=mp.Process(target=server,args=(child,tx))
    worker.start();tx.close();child.close()
    parent.send(packets);assert parent.recv()
    # All formats see the same byte-domain kink for the Bytes worst-case curve.
    conditions={'100':(0,100,100),'1000':(0,1000,1000),'switch':(int(selected['Bytes']['cut_byte']),10,1000)}
    order=[(r,c) for r in range(10) for c in conditions]
    rng=random.Random(921);rng.shuffle(order)
    try:
        for r,c in order:
            rng.shuffle(names)
            for tag in names:
                pivot,slow,fast=conditions[c]
                parent.send((tag,pivot,slow,fast))
                h=bytearray(len(head));fill(rx,h)
                code,sc,aux=pb.splithead(bytes(h))
                payload=0
                for a in range(0,len(ids),chunk):
                    prefix=bytearray(9);fill(rx,prefix)
                    _,n,nb=struct.unpack('<BII',prefix)
                    frame=bytearray(nb);fill(rx,frame)
                    received=time.perf_counter_ns()
                    pb.apply(bytes(prefix+frame),code,data[a:a+n])
                    payload+=9+nb
                loaded=time.perf_counter_ns()
                pb.restore(data,sc,aux,dst,extra)
                y=model(sample)
                done=time.perf_counter_ns()
                start,sent=parent.recv()
                assert torch.equal(y,ref) and np.array_equal(data,book[ids]) and payload+len(h)==len(packets[tag])
                writer.writerow([key,r,c,tag,pivot,slow,fast,len(packets[tag]),(sent-start)/1e6,(received-start)/1e6,(loaded-start)/1e6,(done-start)/1e6])
                output.flush()
            print(key,r,c,flush=True)
    finally:
        parent.send(None);parent.close();rx.close();worker.join(10)
if __name__=='__main__':
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),open('results/loopback.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['key','pair','path','policy','pivot','slow','fast','bytes','sent_ms','received_ms','loaded_ms','total_ms'])
        for key in ('C10_192_133','C100_448_203'):run(key,w,f)
