"""Small grid using two public UB-ECSQ modules. Test labels are used after selection only."""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, heapq, json
import numpy as np
import torch, torchvision
from torch import nn

def checked_module(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check the upstream commit for {path.name}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def resnet():
    m = torchvision.models.resnet18(weights=None, num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m.eval()

def layout(m):
    return [(name, p) for name,p in m.named_parameters() if not name.endswith('bias')]

def huff_size(counts):
    heap = list(map(int,counts[counts>0]))
    heapq.heapify(heap)
    total=0
    while len(heap)>1:
        v=heapq.heappop(heap)+heapq.heappop(heap)
        total+=v
        heapq.heappush(heap,v)
    return total

def split_images(data, training, dev):
    ds = torchvision.datasets.CIFAR10(data, train=training, download=False)
    y = np.asarray(ds.targets)
    rng = np.random.RandomState(2)
    use = np.concatenate([rng.permutation(np.flatnonzero(y==c))[:500] for c in range(10)]) if training else np.arange(len(y))
    x = torch.from_numpy(ds.data[use]).permute(0,3,1,2).contiguous().to(dev).float()/255
    x = (x-x.new_tensor([.4914,.4822,.4465])[None,:,None,None])/x.new_tensor([.2023,.1994,.2010])[None,:,None,None]
    return x, y[use]

def score(m,batch):
    x,y = batch
    pred = torch.cat([m(b).argmax(1) for b in x.split(256)]).cpu().numpy()
    return int((pred==y).sum())

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('cifar_root',type=Path)
    p.add_argument('--merged-from-grid',type=Path,help='Rebuild the smallest eligible point with at least one merge from a prior grid CSV')
    args=p.parse_args()
    folder=args.source/'utils'/'compression'
    ub=checked_module(folder/'quantization.py','55de56e9db9420822fedf60b5b9fe235ee25bef2eab3a23ea133cf6a93e0e6e9')
    dp=checked_module(folder/'ecsq.py','fd1e93bc838c33bb48b9bb4ab23421f657af50a23f94761f9deabcba0687a704')
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()=='8179f65241ac8c783431c9021b8d17b0661e08725dd02eb807097ea415c40ac2'
    torch.set_num_threads(4)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = resnet()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['state_dict'])
    weights = ub.get_model_params(model)
    side = b''.join(v.numpy().tobytes() for k,v in model.state_dict().items() if k not in dict(layout(model)))
    model.to(dev)
    cal = split_images(args.cifar_root,True,dev)
    base = score(model,cal)
    print('Calibration correct out of 5000',base,'Model weights',len(weights),'Other bytes',len(side),flush=True)
    pars=[t for _,t in layout(model)]
    bounds = np.cumsum([0]+[t.numel() for t in pars])
    def install(w):
        for par,a,b in zip(pars,bounds,bounds[1:]):
            par.copy_(w[a:b].view_as(par))
    candidates=[]
    best=None
    ks=[64,96,112,128,136,144,152,160,192,224,256]
    ratios=[.125,.25,.5,.75,.85,.9,.95,1.]
    if args.merged_from_grid:
        with args.merged_from_grid.open(newline='') as f:
            feasible=[r for r in csv.DictReader(f) if int(r['K'])<int(r['occupied']) and int(r['cal_correct'])>=base-50]
        chosen=min(feasible,key=lambda r:(int(r['estimated_bits']),-int(r['cal_correct']),int(r['K0']),float(r['rho'])))
        ks=[int(chosen['K0'])]
        ratios=[float(chosen['rho'])]
    for k0 in ks:
        c,idx=ub.uniform_binning(weights,k0)
        ladder=dp.build_merge_ladder(np.bincount(idx),c)
        tried=set()
        for rho in ratios:
            k,(assign,code)=dp.nearest_rung(ladder,max(1,round(len(c)*rho)))
            if k in tried: continue
            tried.add(k)
            assert k<=256
            ids=assign[idx].astype(np.uint8)
            book=code.astype(np.float32)
            bits=sum(huff_size(np.bincount(ids[a:b]))+32*k for a,b in zip(bounds,bounds[1:]))
            install(torch.from_numpy(book[ids]).to(dev))
            correct=score(model,cal)
            row=dict(K0=k0,rho=rho,occupied=len(c),K=k,cal_correct=correct,cal_n=5000,cal_drop_pp=(base-correct)/50,
                     estimated_bits=bits,estimated_CR=round(len(weights)*32/bits,5))
            candidates.append(row)
            print(row,flush=True)
            rank=(bits,-correct,k0,rho)
            if correct>=base-50 and (best is None or rank<best[0]):
                best=(rank,ids,book,row)
    with open('grid.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=candidates[0]);w.writeheader();w.writerows(candidates)
    assert best is not None
    _,ids,book,row=best
    test=split_images(args.cifar_root,False,dev)
    install(torch.from_numpy(weights).to(dev))
    ref=score(model,test)
    install(torch.from_numpy(book[ids]).to(dev))
    target=score(model,test)
    np.savez('selected.npz',ids=ids,book=book,bounds=bounds,side=np.frombuffer(side,dtype=np.uint8),
             sample=test[0][0:1].cpu().numpy())
    details=dict(base_cal_correct=base,base_test_correct=ref,selected=row,test_correct=target,test_n=10000,
                 grid_size=len(candidates),parameters=len(ids),side_bytes=len(side),tensors=len(pars),
                 test_drop_pp=(ref-target)/100,torch=torch.__version__,torchvision=torchvision.__version__,
                 device=torch.cuda.get_device_name() if dev=='cuda' else dev,numpy=np.__version__)
    print(details,flush=True)
    Path('accuracy.json').write_text(json.dumps(details,indent=2))

if __name__=='__main__':
    main()
