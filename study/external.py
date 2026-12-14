from prepare import *

def build(key):
    d=int(key[1:].split('_')[0])
    if key[0]=='C':return net(d)
    if key[0]=='V':
        from torchvision.models.vgg import make_layers,cfgs
        m=nn.Module()
        class Classify(nn.Module):
            def forward(self,x):
                return self.classifier(self.features(x).flatten(1))
        m=Classify()
        m.features=make_layers(cfgs['D'],batch_norm=True)
        m.classifier=nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(),nn.Linear(512,512),nn.ReLU(),nn.Dropout(),nn.Linear(512,d))
    else:
        settings=[[1,16,1,1],[6,24,2,1],[6,32,3,2],[6,64,4,2],[6,96,3,1],[6,160,3,2],[6,320,1,1]]
        m=torchvision.models.mobilenet_v2(num_classes=d,inverted_residual_setting=settings)
        m.features[0][0].stride=(1,1)
    return m.eval()

def params(m,key):
    return layout(m) if key[0]=='C' else [(k,p) for k,p in m.named_parameters() if p.ndim>=2]

@torch.inference_mode()
def run_external():
    torch.set_num_threads(3)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    rows=[]
    for d in [10,100]:
        x,y=images(d,False,dev)
        for family,name in [('M','mobilenetv2'),('V','vgg16')]:
            key=family+str(d)+'_int8'
            cp=next(inp.glob('cifar'+str(d)+'_'+name+'*.pt'))
            sha=hashlib.sha256(cp.read_bytes()).hexdigest()
            assert sha.startswith(cp.stem.split('-')[-1])
            m=build(key)
            m.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
            layers=params(m,key)
            side=b''.join(v.numpy().tobytes() for k,v in m.state_dict().items() if k not in dict(layers))
            bounds=np.cumsum([0]+[t.numel() for _,t in layers])
            scales=np.array([p.abs().max().item()/127 for _,p in layers],dtype=np.float32)
            ids=np.concatenate([(np.rint(p.numpy().flatten()/s).clip(-127,127)+127).astype('u1') for (_,p),s in zip(layers,scales)])
            book=np.arange(-127,128,dtype='f')
            w=np.concatenate([book[ids[a:b]]*s for a,b,s in zip(bounds,bounds[1:],scales)])
            m.to(dev)
            def predict():return torch.cat([m(t).argmax(1) for t in x.split(256)]).cpu().numpy()
            orig=predict()
            for (_,p),a,b in zip(params(m,key),bounds,bounds[1:]):
                p.copy_(torch.from_numpy(w[a:b]).view_as(p))
            pred=predict()
            np.savez_compressed(out/f'predictions{key}.npz',label=y,original=orig,**{key:pred})
            np.savez(inp/(key+'.npz'),ids=ids,book=book,bounds=bounds,side=np.frombuffer(side,np.uint8),sample=x[:1].cpu().numpy(),scales=scales)
            row=dict(key=key,test_orig=int(sum(orig==y)),test=int(sum(pred==y)),sha256=hashlib.sha256(w.tobytes()).hexdigest(),source=cp.name,source_hash=sha)
            rows.append(row)
            print(row,flush=True)
            savecsv(out/'external.csv',rows)
            del m
if __name__=='__main__':run_external()
