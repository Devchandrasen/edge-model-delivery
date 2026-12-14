"""Make a small native benchmark payload from an existing quantized matrix stream. Never distributed."""
from large import *
import struct
def emit(k):
    m=load_net(k)
    idx,head=quantize(m)
    dst,_=groups(m);sc=splithead(head)[1]
    widths=np.concatenate([np.full(len(v),v.shape[1],'<u4') for v in dst])
    assert len(sc)==len(widths) and widths.sum()==len(idx)
    frames=[make_frame(idx[i:i+BLOCK],255,'ANS1') for i in range(0,len(idx),BLOCK)]
    # Deliberate reference: store raw IDs and compressed versions for equality tests.
    with open(IN/(k+'.bench'),'wb') as f:
        f.write(struct.pack('<4sIII',b'EDG1',len(idx),len(sc),len(frames)))
        f.write(widths.tobytes());f.write(sc.tobytes());f.write(idx.tobytes())
        for frame in frames:f.write(frame)
    print(k,len(idx),len(sc),len(frames),flush=True)
if __name__=='__main__':
    deterministic()
    for k in sys.argv[1:] or SPECS:emit(k)
