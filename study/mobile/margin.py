"""Post hoc check of the single changed class on the archived mobile panel."""
from pathlib import Path
import sys,os,csv
import numpy as np, torch
D=Path(__file__).resolve().parent
S=Path(os.getenv('STUDY_ROOT',D.parent)).resolve()
sys.path.insert(0,str(S))
import profile_blocks as pb,prepare
prepare.inp=S/'inputs'
torch.set_num_threads(1)
with torch.inference_mode():
    key='C100_448_203'
    ids,head,sample=pb.getweights(S/'inputs'/(key+'.npz'))
    book,sc,side=pb.splithead(head)
    model,dst,extra=pb.receiver(key)
    pb.restore(book[ids],sc,side,dst,extra)
    assert not model.training
    x,y=prepare.images(100,False,'cuda')
    rows=[]
    def compare(v,engine):
        rank=v.topk(2)
        row=dict(image_index=i,target=int(y[i]),archived=r['archived'],phone=r['predicted'],engine=engine,
                 first=int(rank.indices[0]),second=int(rank.indices[1]),gap=float(rank.values[0]-rank.values[1]),
                 score33=float(v[33]),score96=float(v[96]))
        print(row,flush=True)
        rows.append(row)
    for r in csv.DictReader((D/'raw/mobile100_panel.csv').open()):
        if r['archived']==r['predicted']:continue
        i=int(r['image_index'])
        assert i==2478 and int(y[i])==int(r['target'])
        compare(model.cpu()(x[i:i+1].cpu())[0],'torch_cpu_1')
        compare(model.cuda()(x[i:i+1])[0],'torch_cuda_1')
        a=i//256*256
        compare(model(x[a:a+256])[i-a],'torch_cuda_256')
    with (D/'summary/margin.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
