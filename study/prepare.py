from pathlib import Path
import csv,sys,hashlib,os,json
import numpy as np,torch,torchvision
from torch import nn
from select_model import checked_module,layout,huff_size
out=Path("results")
inp=Path("inputs")
def net(d):
    model=torchvision.models.resnet18(weights=None,num_classes=d)
    model.conv1=nn.Conv2d(3,64,3,padding=1,bias=False)
    model.maxpool=nn.Identity()
    return model.eval()
def images(d,training,device):
    path=inp if d==100 else Path(os.getenv("C10_ROOT","inputs"))
    ds=(torchvision.datasets.CIFAR100 if d==100 else torchvision.datasets.CIFAR10)(path,train=training,download=False)
    y=np.asarray(ds.targets)
    r=np.random.RandomState(2)
    use=np.concatenate([r.permutation(np.flatnonzero(y==j))[:5000//d] for j in range(d)]) if training else np.arange(len(y))
    mean,std=([.5071,.4867,.4408],[.2675,.2565,.2761]) if d==100 else ([.4914,.4822,.4465],[.2023,.1994,.2010])
    x=torch.from_numpy(ds.data[use]).permute(0,3,1,2).contiguous().to(device).float()/255
    return (x-x.new_tensor(mean)[None,:,None,None])/x.new_tensor(std)[None,:,None,None],y[use]
def savecsv(f,records):
    with open(f,'w',newline='') as w:
        z=csv.DictWriter(w,fieldnames=list(records[0]));z.writeheader();z.writerows(records)
@torch.inference_mode()
def run(d):
    torch.set_num_threads(3)
    folder=Path('upstream/utils/compression')
    ub=checked_module(folder/'quantization.py','55de56e9db9420822fedf60b5b9fe235ee25bef2eab3a23ea133cf6a93e0e6e9')
    dp=checked_module(folder/'ecsq.py','fd1e93bc838c33bb48b9bb4ab23421f657af50a23f94761f9deabcba0687a704')
    cp=inp/f'c{d}.pt'
    assert hashlib.sha256(cp.read_bytes()).hexdigest()=={100:'34c79159aae087324466b33579ac346caf8a40050340288f3718d24318392d0f',10:'8179f65241ac8c783431c9021b8d17b0661e08725dd02eb807097ea415c40ac2'}[d]
    model=net(d)
    model.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu')['state_dict'])
    base_w=ub.get_model_params(model)
    other=b''.join(v.numpy().tobytes() for k,v in model.state_dict().items() if k not in dict(layout(model)))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    pars=[p for _,p in layout(model)]
    bounds=np.cumsum([0]+[p.numel() for p in pars])
    def evaluate(batch,weights):
        x,y=batch
        w=torch.from_numpy(weights).to(dev)
        for p,a,b in zip(pars,bounds,bounds[1:]):p.copy_(w[a:b].view_as(p))
        return torch.cat([model(v).argmax(1) for v in x.split(256)]).cpu().numpy()
    cal=images(d,True,dev)
    base=int(sum(evaluate(cal,base_w)==cal[1]))
    print(d,base,flush=True)
    rows=[]
    for k0 in ([128,160,192,224,256,288,320,384,448,512,640] if d==100 else [160,192]):
        c,idx=ub.uniform_binning(base_w,k0)
        ladder=dp.build_merge_ladder(np.bincount(idx),c)
        tried=set()
        for rho in ([.6,.75,.85,.9,.95,1.] if d==100 else ([1.] if k0==160 else [.95])):
            k,(group,centers)=dp.nearest_rung(ladder,round(len(c)*rho))
            if k in tried or k>256:continue
            tried.add(k)
            ids=group[idx].astype(np.uint8)
            book=centers.astype(np.float32)
            bits=sum(huff_size(np.bincount(ids[a:b]))+32*k for a,b in zip(bounds,bounds[1:]))
            correct=int(np.sum(evaluate(cal,book[ids])==cal[1]))
            row=dict(key=f'C{d}_{k0}_{k}',d=d,k0=k0,rho=rho,occupied=len(c),k=k,bits=bits,base=base,correct=correct,drop=(base-correct)/50)
            rows.append(row)
            print(row,flush=True)
        savecsv(out/f'grid{d}.csv',rows)
    feasible=sorted([r for r in rows if r['drop']<=1],key=lambda r:(r['bits'],-r['correct'],r['k0']))
    assert feasible
    selected=[feasible[0]]
    for pool in [[r for r in feasible if r['k']<r['occupied']],[r for r in feasible if r['drop']<=.5],sorted(feasible,key=lambda r:-r['correct'])]:
        if pool and pool[0] not in selected and len(selected)<3:selected.append(pool[0])
    print('frozen',selected,flush=True)
    del cal
    test=images(d,False,dev)
    orig=evaluate(test,base_w)
    preds={'label':test[1],'original':orig}
    for r in selected:
        c,idx=ub.uniform_binning(base_w,r['k0'])
        group,centers=dp.build_merge_ladder(np.bincount(idx),c)[r['k']]
        ids=group[idx].astype(np.uint8)
        book=centers.astype(np.float32)
        pred=evaluate(test,book[ids])
        preds[r['key']]=pred
        r.update(test_orig=int(sum(orig==test[1])),test=int(sum(pred==test[1])),sha256=hashlib.sha256(book[ids].tobytes()).hexdigest())
        np.savez(inp/(r['key']+'.npz'),ids=ids,book=book,bounds=bounds,side=np.frombuffer(other,np.uint8),sample=test[0][:1].cpu().numpy())
    savecsv(out/f'chosen{d}.csv',selected)
    np.savez_compressed(out/f'predictions{d}.npz',**preds)
    print('test',selected)
if __name__=='__main__':
    for d in (100,10):run(d)
