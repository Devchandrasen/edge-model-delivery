from external import *
from menu import *
from measure import expand
import time,gc
clock=time.perf_counter_ns
BLOCK=524288

def files():
    return sorted(inp.glob('[CMV][1]*_*.npz'))
def receiver(key):
    model=build(key)
    layers=params(model,key)
    dst=[p.detach().numpy().ravel() for _,p in layers]
    extra=[v.numpy().reshape(-1).view('u1') for k,v in model.state_dict().items() if k not in dict(layers)]
    return model,dst,extra
def header(book,scales,side):
    return struct.pack('<III',len(book),len(scales),len(side))+book.tobytes()+scales.tobytes()+side.tobytes()
def splithead(buf):
    k,s,b=struct.unpack_from('<III',buf)
    return np.frombuffer(buf,'<f4',k,12),np.frombuffer(buf,'<f4',s,12+4*k),np.frombuffer(buf,'u1',b,12+4*(k+s))
def restore(data,scales,side,dst,extra):
    p=0
    for j,v in enumerate(dst):
        if len(scales):np.multiply(data[p:p+len(v)],scales[j],out=v)
        else:v[:]=data[p:p+len(v)]
        p+=len(v)
    assert p==len(data)
    p=0
    for v in extra:
        v[:]=side[p:p+len(v)]
        p+=len(v)
    assert p==len(side)
def apply(frame,book,dst):
    tag,n,dat=unframe(frame)
    ids=decode(dat,n,len(book),tag)
    expand(ids,book,dst)
def getweights(path):
    with np.load(path) as z:
        ids=z['ids']
        sample=torch.from_numpy(z['sample'])
        head=header(z['book'],z['scales'] if 'scales' in z else np.empty(0,'f'),z['side'])
    return ids,head,sample
@torch.inference_mode()
def profile_one(path,block,reps):
    key=path.stem
    rng=np.random.default_rng(120013+sum(map(ord,key))+block)
    ids,head,sample=getweights(path)
    book,scales,side=splithead(head)
    model,dst,extra=receiver(key)
    data=np.empty(len(ids),dtype='f')
    todo=[]
    for a in range(0,len(ids),block):
        chunk=ids[a:a+block]
        for tag in MODES:
            t=clock()
            frame=make_frame(chunk,len(book),tag)
            cost=clock()-t
            if frame is None:continue
            dest=data[a:a+len(chunk)]
            q,n,buf=unframe(frame)
            assert q==tag and n==len(chunk)
            assert np.array_equal(decode(buf,n,len(book),tag),chunk)
            apply(frame,book,dest)
            assert np.array_equal(dest,book[chunk])
            todo.append((a//block,tag,len(frame)+(len(head) if not a else 0),cost,frame,dest))
    restore(data,scales,side,dst,extra)
    actual=hashlib.sha256(np.concatenate(dst).tobytes()).hexdigest()
    rows=[]
    for f in [*out.glob('chosen*.csv'),out/'external.csv']:
        with open(f) as z: rows.extend(csv.DictReader(z))
    assert actual==next(r['sha256'] for r in rows if r['key']==key)
    assert np.concatenate(extra).tobytes()==side.tobytes()
    ref=model(sample)
    rows=[];post=[]
    gc.collect()
    for trial in range(-3,reps):
        order=rng.permutation(len(todo))
        for j in order:
            i,tag,size,cost,frame,dest=todo[j]
            t=clock()
            apply(frame,book,dest)
            duration=clock()-t
            if trial>=0:rows.append(dict(block=i,tag=tag,bytes=size,trial=trial,decode_ns=duration,build_ns=cost))
        t=clock()
        decoded,scales,side=splithead(head)
        restore(data,scales,side,dst,extra)
        mid=clock()
        logits=model(sample)
        end=clock()
        assert torch.equal(ref,logits)
        if trial>=0:post.append(dict(trial=trial,restore_ns=mid-t,infer_ns=end-mid))
    stem=key+'_'+str(block)
    savecsv(out/('profile_'+stem+'.csv'),rows)
    savecsv(out/('post_'+stem+'.csv'),post)
    print(key,block,len(todo),len(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for p in files():
        profile_one(p,BLOCK,30)
    for p in files():
        if p.stem in ('C10_192_133','C100_448_203'):
            for size in [131072,2097152]:
                profile_one(p,size,24)
