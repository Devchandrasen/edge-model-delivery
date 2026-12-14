"""Evaluate fixed, per-output-channel quantizers on the complete Imagenette-320 validation directory."""
from datasets import IN,OUT,checksum
import os,sys,time,hashlib,gc
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import torch,torchvision as tv,numpy as np
from solver import save, read
from menu import MODES,make_frame,unframe,decode
from profile_blocks import header,splithead,apply
from torch import nn
from collections import OrderedDict
clock=time.perf_counter_ns
BLOCK=2097152
SPECS={'R50':(tv.models.resnet50,tv.models.ResNet50_Weights.IMAGENET1K_V2),
       'CN':(tv.models.convnext_tiny,tv.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
       'ViT':(tv.models.vit_b_16,tv.models.ViT_B_16_Weights.IMAGENET1K_V1)}
CLASS=np.array([0,217,482,491,497,566,569,571,574,701])
def load_net(key):
    fn,w=SPECS[key]
    p=IN/w.url.split('/')[-1]
    hashes={l.split()[1]:l.split()[0] for l in Path('model_inputs.sha256').read_text().splitlines()}
    assert checksum(p)==hashes[p.name]
    m=fn(weights=None)
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return m.eval()
def groups(m):
    names=set()
    for name,v in m.named_modules():
        if isinstance(v,(nn.Conv2d,nn.Linear)): names.add(name+'.weight')
        if isinstance(v,nn.MultiheadAttention): names.add(name+'.in_proj_weight')
    matrices=[];other=[]
    for name,v in m.state_dict().items():
        assert v.is_contiguous()
        if name in names:matrices.append(v.numpy().reshape(v.shape[0],-1))
        else:other.append(v.numpy().reshape(-1).view('u1'))
    assert len(matrices)==len(names)
    return matrices,other
def digest(net):
    h=hashlib.sha256()
    for v in net.state_dict().values():h.update(v.numpy().tobytes())
    return h.hexdigest()
def quantize(net):
    dst,extra=groups(net)
    scale=[];idx=[]
    for a in dst:
        s=np.abs(a).max(axis=1)/np.float32(127.)
        s[s==0]=1
        q=np.clip(np.rint(a/s[:,None]),-127,127)
        # A single zero code reconstructs +0.0. Canonicalize before scoring.
        q[q==0]=0.
        idx.append((q+127).astype('u1').ravel());scale.append(s)
        np.multiply(q,s[:,None],out=a)
    book=np.arange(-127,128,dtype='f')
    head=header(book,np.concatenate(scale),np.concatenate(extra))
    return np.concatenate(idx),head
def restore(data,head,dst,extra):
    book,sc,side=splithead(head)
    p=k=0
    for v in dst:
        np.multiply(data[p:p+v.size].reshape(v.shape),sc[k:k+len(v),None],out=v)
        p+=v.size;k+=len(v)
    assert p==data.size and k==sc.size
    p=0
    for v in extra:
        v[:]=side[p:p+v.size];p+=v.size
    assert p==len(side)
def deterministic():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(4627)
@torch.inference_mode()
def accuracy(key):
    import copy
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=load_net(key)
    orig=copy.deepcopy(net).to(device)
    fp=sum(v.numel()*v.element_size() for v in net.state_dict().values())
    ids,head=quantize(net)
    sha=digest(net)
    net.to(device)
    weights=SPECS[key][1]
    ds=tv.datasets.ImageFolder(IN/'imagenette2-320/val',transform=weights.transforms())
    assert len(ds)==3925 and ds.classes==['n01440764','n02102040','n02979186','n03000684','n03028079','n03394916','n03417042','n03425413','n03445777','n03888257']
    assert [weights.meta['categories'][i] for i in CLASS]==['tench','English springer','cassette player','chain saw','church','French horn','garbage truck','gas pump','golf ball','parachute']
    labels=[];a=[];b=[]
    for x,y in torch.utils.data.DataLoader(ds,batch_size=40,shuffle=False,num_workers=0):
        x=x.to(device)
        for m,ans in [(orig,a),(net,b)]:ans.extend(m(x).argmax(1).cpu().tolist())
        labels.extend(CLASS[y.numpy()])
    a,b,y=map(np.array,(a,b,labels))
    np.savez_compressed(OUT/('class_'+key+'.npz'),baseline=a,quant=b,label=y)
    diff=(a==y).astype(int)-(b==y).astype(int)
    z=np.random.default_rng(2301).multinomial(len(y),np.bincount(diff+1,minlength=3)/len(y),10000)
    lo,hi=np.percentile(100*(z[:,2]-z[:,0])/len(y),[2.5,97.5])
    return dict(key=key,n=len(y),fp_bytes=fp,n_indices=len(ids),head=len(head),hash=sha,
          base_correct=int(sum(a==y)),quant_correct=int(sum(b==y)),changed=int(sum(a!=b)),loss=100*diff.mean(),low=lo,high=hi)
def sample(key):
    return tv.datasets.ImageFolder(IN/'imagenette2-320/val',transform=SPECS[key][1].transforms())[0][0].unsqueeze(0)
def run_acc():
    rows=[]
    for key in SPECS:
        print('Accuracy',key,flush=True)
        rows.append(accuracy(key))
        print(rows[-1],flush=True);save('large_accuracy.csv',rows)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    deterministic();run_acc()
