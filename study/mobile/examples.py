"""Stratified 500-image per model check. Use the archived CUDA-normalized input protocol."""
from pathlib import Path
import os,sys,struct
import numpy as np
D=Path(__file__).resolve().parent
S=Path(os.getenv('STUDY_ROOT',D.parent)).resolve()
sys.path.insert(0,str(S))
import prepare
prepare.inp=S/'inputs'
if not os.getenv('C10_ROOT'):os.environ['C10_ROOT']=str(prepare.inp)
for d,k in [(10,'C10_192_133'),(100,'C100_448_203')]:
    x,y=prepare.images(d,False,'cuda')
    rng=np.random.default_rng(91002+d)
    subset=np.concatenate([rng.choice(np.where(y==j)[0],size=500//d,replace=False) for j in range(d)])
    rng.shuffle(subset)
    a=np.load(S/'results'/f'predictions{d}.npz')
    assert np.array_equal(a['label'],y)
    with (D/f'examples{d}.bin').open('wb') as w:
        w.write(struct.pack('<I',len(subset)))
        for i in subset:
            w.write(struct.pack('<III',int(i),int(y[i]),int(a[k][i])))
            w.write(x[i].cpu().numpy().astype('<f4').tobytes())
    print(d,len(subset),int((y[subset]==a[k][subset]).sum()),flush=True)
