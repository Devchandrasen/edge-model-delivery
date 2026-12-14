"""Post hoc repeat of the original 256-image CUDA scoring path on the exact delivered weights."""
from npu_base import *
with torch.inference_mode(), (D/'cuda_repeat.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['key','n','same_as_archived','npu_disagreements','reference_correct','device'])
    for num,key in [(10,'C10_192_133'),(100,'C100_448_203')]:
        prepare.inp=S/'inputs'
        if not os.getenv('C10_ROOT'):os.environ['C10_ROOT']=str(S/'inputs')
        x,y=prepare.images(num,False,'cuda')
        ids,head,sample,net,dst,extra,gold,sha=fixture(key)
        net=net.cuda().eval()
        z=np.load(D/('test_'+str(num)+'.npz'))
        pred=torch.cat([net(part).argmax(1) for part in x.split(256)]).cpu().numpy()
        w.writerow([key,len(y),int((pred==z['ref']).sum()),int((pred!=z['pred']).sum()),int((pred==y).sum()),torch.cuda.get_device_name(0)])
        del net,x
