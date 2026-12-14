"""Build a static OpenVINO ResNet-18 from the receiver's current PyTorch parameters."""
import os,sys,time,hashlib,csv
from pathlib import Path
R=Path(__file__).resolve().parent
D=R/'records'
D.mkdir(exist_ok=True)
S=Path(os.environ.get('STUDY_ROOT',R.parent)).resolve()
sys.path.insert(0,str(S))
import numpy as np
import torch, openvino as ov, openvino.opset13 as ops
import profile_blocks as pb
import prepare
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def setup():
    c=ov.Core()
    assert 'NPU' in c.available_devices, 'Intel NPU required. No fallback.'
    return c
def graph(net):
    # Reconstruct the actual architecture including residual branches.
    def constant(t):
        return ops.constant(np.ascontiguousarray(t.detach().numpy()))
    def conv(x,lay):
        assert lay.bias is None and lay.groups==1
        return ops.convolution(x,constant(lay.weight),list(lay.stride),list(lay.padding),list(lay.padding),list(lay.dilation))
    def norm(x,b):
        return ops.batch_norm_inference(x,constant(b.weight),constant(b.bias),constant(b.running_mean),constant(b.running_var),b.eps)
    p=ops.parameter([1,3,32,32],np.float32,name='input')
    y=ops.relu(norm(conv(p,net.conv1),net.bn1))
    for stage in [net.layer1,net.layer2,net.layer3,net.layer4]:
        for block in stage:
            res=y if block.downsample is None else norm(conv(y,block.downsample[0]),block.downsample[1])
            y=ops.relu(norm(conv(y,block.conv1),block.bn1))
            y=ops.relu(ops.add(norm(conv(y,block.conv2),block.bn2),res))
    y=ops.reduce_mean(y,np.array([2,3],np.int64),False)
    y=ops.add(ops.matmul(y,constant(net.fc.weight),False,True),constant(net.fc.bias))
    return ov.Model([y],[p],'ReceiverResNet18')
def fixture(key):
    ids,head,sample=pb.getweights(S/'inputs'/(key+'.npz'))
    book,sc,side=pb.splithead(head)
    model,dst,extra=pb.receiver(key)
    golden=book[ids]
    h=hashlib.sha256(golden.tobytes()).hexdigest()
    k=key.split('_')[0][1:]
    with (S/'results'/('chosen'+k+'.csv')).open() as f:
        assert h==next(q['sha256'] for q in csv.DictReader(f) if q['key']==key)
    pb.restore(golden,sc,side,dst,extra)
    assert np.array_equal(np.concatenate(dst),golden)
    return ids,head,sample,model,dst,extra,golden,h
def execute(core,net,sample,bypass=False,origin=None):
    now=time.perf_counter_ns
    t=now() if origin is None else origin
    g=graph(net)
    b=now()
    comp=core.compile_model(g,'NPU',{'NPU_BYPASS_UMD_CACHING':bypass})
    c=now()
    task=comp.create_infer_request()
    x=task.infer([sample])[0].copy()
    d=now()
    dev=list(comp.get_property('EXECUTION_DEVICES'))
    assert len(dev)==1 and dev[0].split('.')[0]=='NPU',dev
    return x,g,comp,task,[(b-t)/1e6,(c-b)/1e6,(d-c)/1e6],dev
if __name__=='__main__':
    c=setup()
    print(ov.__version__,c.available_devices,flush=True)
    for name in ['FULL_DEVICE_NAME','NPU_DRIVER_VERSION','NPU_COMPILER_VERSION','NPU_PLATFORM','NPU_COMPILER_TYPE','NPU_BYPASS_UMD_CACHING']:
        try:print(name,c.get_property('NPU',name),flush=True)
        except Exception as e:print(str(e)[:150])
    with torch.inference_mode():
        for key in ['C10_192_133','C100_448_203']:
            ids,h,s,m,d,e,g,sha=fixture(key)
            pred=m(s).numpy()
            for i in [True,False,False]:
                y,gr,cm,req,dt,dev=execute(c,m,s.numpy(),i)
                print(key,i,dev,dt,'NPU',y.argmax(),'Torch',pred.argmax(),'maxerr',abs(pred-y).max(),flush=True)
                if i:
                    cpu=c.compile_model(gr,"CPU",{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':1})
                    print('CPU maxdiff',abs(cpu([s.numpy()])[0]-pred).max(),flush=True)
