from large import *
@torch.inference_mode()
def profile(key):
    net=load_net(key)
    ids,head=quantize(net)
    target=digest(net)
    dst,extra=groups(net)
    book,sc,side=splithead(head)
    x=sample(key)
    ref=net(x)
    data=np.empty(len(ids),dtype='f')
    todo=[]
    for a in range(0,len(ids),BLOCK):
        v=ids[a:a+BLOCK]
        for tag in MODES:
            start=clock()
            pkt=make_frame(v,len(book),tag)
            build=clock()-start
            if pkt is None:continue
            mode,n,z=unframe(pkt)
            assert tag==mode and n==len(v)
            assert np.array_equal(decode(z,n,len(book),tag),v)
            buf=data[a:a+n]
            apply(pkt,book,buf)
            assert np.array_equal(buf,book[v])
            todo.append((a//BLOCK,tag,pkt,buf,len(pkt)+(len(head) if not a else 0),build))
    for t in net.state_dict().values():t.zero_()
    restore(data,head,dst,extra)
    assert digest(net)==target and torch.equal(net(x),ref)
    rows=[];post=[]
    rng=np.random.default_rng(12274+len(ids))
    gc.collect()
    for r in range(-3,30):
        for j in rng.permutation(len(todo)):
            i,tag,pkt,buf,b,build=todo[j]
            t=clock();apply(pkt,book,buf);ns=clock()-t
            if r>=0:rows.append(dict(block=i,tag=tag,bytes=b,trial=r,decode_ns=ns,build_ns=build))
        t=clock();restore(data,head,dst,extra);a=clock()
        v=net(x);b=clock()
        assert torch.equal(v,ref)
        if r>=0:post.append(dict(trial=r,restore_ns=a-t,infer_ns=b-a))
    assert digest(net)==target
    print(key,len(ids),len(todo),len(rows),target,flush=True)
    save(f'profile_{key}_{BLOCK}.csv',rows)
    save(f'post_{key}_{BLOCK}.csv',post)
if __name__=='__main__':
    deterministic()
    for key in SPECS:
        print('profiling',key,flush=True)
        profile(key)
        gc.collect()
