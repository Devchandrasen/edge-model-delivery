"""Secondary verification of predictions that differ between two inference backends."""
from npu_base import *
def margin(a):
    s=np.sort(a.reshape(-1));return float(s[-1]-s[-2])
core=setup()
with torch.inference_mode(),(D/'disagreements.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('key,image_index,true_class,archived,pytorch_cpu,openvino_cpu,npu,npu_second,torch_margin,npu_margin,torch_vs_cpu_maxerr,torch_vs_npu_maxerr'.split(','))
    for d,key in [(100,'C100_448_203'),(10,'C10_192_133')]:
        prepare.inp=S/'inputs'
        if not os.getenv('C10_ROOT'):os.environ['C10_ROOT']=str(S/'inputs')
        x,y=prepare.images(d,False,'cuda');x=x.cpu()
        old=np.load(D/('test_'+str(d)+'.npz'))
        ids,head,sample,net,dst,extra,gold,sha=fixture(key)
        _,g,cm,task,_,dev=execute(core,net,sample.numpy(),True)
        assert dev==['NPU.0'] or dev==['NPU']
        host=core.compile_model(g,'CPU',{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':1})
        for i in np.flatnonzero(old['pred']!=old['ref']):
            tensor=x[i:i+1]
            a=net(tensor).numpy()
            b=host([tensor.numpy()])[0].copy()
            c=task.infer([tensor.numpy()])[0].copy()
            w.writerow([key,int(i),int(y[i]),int(old['ref'][i]),a.argmax(),b.argmax(),int(old['pred'][i]),c.argmax(),
                      margin(a),margin(c),float(abs(a-b).max()),float(abs(a-c).max())])
        del host,cm,task,x
