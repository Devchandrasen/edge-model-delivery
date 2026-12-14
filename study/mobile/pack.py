"""Create self-checking trials for exactly the two quantized delivery files in the paper."""
from pathlib import Path
import sys,os,csv,struct,hashlib,json
import onnx,onnxruntime as ort
import onnx.helper as oh
import numpy as np,torch
D=Path(__file__).resolve().parent
S=Path(os.getenv('STUDY_ROOT',D.parent)).resolve()
sys.path.insert(0,str(S))
import profile_blocks as pb
torch.set_num_threads(1)
def u(n):return struct.pack('<I',int(n))
def blob(x):return u(len(x))+x
def graph(model, sample):
    ns=[];inputs=[];fields={};feed={}
    offset=0;aux=0;layout=dict(pb.layout(model))
    for name,p in model.state_dict().items():
        target=name in layout
        off=offset if target else aux
        if target:offset+=p.numel()*4
        else:aux+=p.numpy().nbytes
        if name.endswith('num_batches_tracked'):continue
        fields[name]=(int(not target),off,p.numpy())
    fields['image']=(2,0,sample.numpy())
    desc=u(len(fields))
    for name,(typ,pos,v) in fields.items():
        assert v.dtype==np.float32
        inputs.append(oh.make_tensor_value_info(name,onnx.TensorProto.FLOAT,list(v.shape)))
        feed[name]=v
        desc+=blob(name.encode())+u(typ)+u(pos)+u(v.ndim)+b''.join(map(u,v.shape))
    def op(k,*args,**kw):
        name='t'+str(len(ns))
        ns.append(oh.make_node(k,list(args),[name],**kw))
        return name
    def conv(x,p,m):
        return op('Conv',x,p+'.weight',strides=list(m.stride),pads=list(m.padding)*2,kernel_shape=list(m.kernel_size))
    def bn(x,p):
        return op('BatchNormalization',x,*[p+'.'+v for v in ['weight','bias','running_mean','running_var']],epsilon=1e-5)
    x=op('Relu',bn(conv('image','conv1',model.conv1),'bn1'))
    for i in range(1,5):
        for j,block in enumerate(getattr(model,'layer'+str(i))):
            p=f'layer{i}.{j}.'
            res=x if block.downsample is None else bn(conv(x,p+'downsample.0',block.downsample[0]),p+'downsample.1')
            x=op('Relu',bn(conv(x,p+'conv1',block.conv1),p+'bn1'))
            x=op('Relu',op('Add',bn(conv(x,p+'conv2',block.conv2),p+'bn2'),res))
    x=op('Flatten',op('GlobalAveragePool',x),axis=1)
    ns.append(oh.make_node('Gemm',[x,'fc.weight','fc.bias'],['logits'],transB=1))
    graph=oh.make_graph(ns,'resnet18_receiver',inputs,[oh.make_tensor_value_info('logits',onnx.TensorProto.FLOAT,[1,model.fc.out_features])])
    m=oh.make_model(graph,opset_imports=[oh.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(m)
    opt=ort.SessionOptions();opt.intra_op_num_threads=1
    pred=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider']).run(None,feed)[0]
    ref=model(sample).detach().numpy()
    assert not m.graph.initializer and np.max(np.abs(pred-ref))<.001
    return blob(m.SerializeToString())+desc+blob(sample.numpy().tobytes())+blob(ref.tobytes())
def pack(key,num):
    ids,head,sample=pb.getweights(S/'inputs'/(key+'.npz'))
    book,sc,side=pb.splithead(head)
    assert len(sc)==0
    model,dst,extra=pb.receiver(key)
    golden=book[ids];pb.restore(golden,sc,side,dst,extra)
    with (S/'results'/f'chosen{num}.csv').open() as src:
        sha=next(s['sha256'] for s in csv.DictReader(src) if s['key']==key)
    assert hashlib.sha256(golden.tobytes()).hexdigest()==sha
    with (S/'results'/'plans.csv').open() as src:
        rows={r['policy']:r for r in csv.DictReader(src) if r['floor']=='10' and r['stem']==key+'_'+str(pb.BLOCK)}
    names=['Bytes','Robust','Z19']
    if rows['Grid41']['plan']!=rows['Robust']['plan']:names.append('Grid41')
    frames={}
    with (D/('test'+str(num)+'.dat')).open('wb') as w:
        w.write(b'OVR2'+graph(model,sample)+blob(ids.tobytes())+blob(head)+u(len(names)))
        for name in names:
            chunks=[head]
            for j,tag in enumerate(rows[name]['plan'].split()):
                if (j,tag) not in frames:
                    frames[j,tag]=pb.make_frame(ids[j*pb.BLOCK:(j+1)*pb.BLOCK],len(book),tag)
                chunks.append(frames[j,tag])
            packet=b''.join(chunks)
            assert len(packet)==int(rows[name]['bytes'])
            w.write(blob(name.encode())+blob(packet))
            print(key,name,len(packet),flush=True)
if __name__=='__main__':
    pack('C10_192_133',10)
    pack('C100_448_203',100)
