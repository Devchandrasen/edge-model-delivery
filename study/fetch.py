"""Fetch only public originals. Run from the artifact root. Requires Python 3.12+."""
import csv,sys,hashlib,shutil,tarfile,zipfile,requests
from pathlib import Path
root=Path('inputs')
root.mkdir(exist_ok=True)
def get(name,url,digest='',archive=False):
    dst=root/name
    temp=dst.with_suffix(dst.suffix+'.part')
    alg='md5' if len(digest)==32 else 'sha256'
    def valid(p):
        if not p.exists():return False
        with p.open('rb') as fh:
            if digest and hashlib.file_digest(fh,alg).hexdigest()!=digest.lower():
                return False
        if archive:
            with zipfile.ZipFile(p) as z:
                return z.comment==b'306d92eba81cb4f1195d8b8eba625666a02a10ec' and z.testzip() is None
        return bool(digest)
    if dst.exists() and not valid(dst):raise ValueError('Existing input does not match expected file: '+name)
    if not dst.exists():
        print('Fetching',name,flush=True)
        with requests.get(url,stream=True,timeout=(20,150)) as res:
            res.raise_for_status()
            with temp.open('wb') as f:shutil.copyfileobj(res.raw,f)
        if not valid(temp):raise ValueError('Integrity check failed for '+name)
        temp.replace(dst)
    print('Verified',name)
    return dst

get('ghent.zip','https://users.ugent.be/~jvdrhoof/dataset/logs/logs_all.zip','EA17072956EB4B4D5FADF88B053B6A272E8A7D2DEE99BA87A348AE474BE14465')
get('foot8.log','https://users.ugent.be/~jvdrhoof/dataset/logs/report_foot_0008.log','24A1B461317081885BCD67BD18F3FABABDB9D2F6C2AC6C4DD718E58D423CE82B')
# An archive named by commit and one named by branch have different ZIP headers.
get('ireland.zip','https://codeload.github.com/uccmisl/5Gdataset/zip/306d92eba81cb4f1195d8b8eba625666a02a10ec',archive=True)
if '--traces-only' in sys.argv:sys.exit(0)
for d,md5,sha in [(10,'c58f30108f718f92721af3b95e74349a','8179f65241ac8c783431c9021b8d17b0661e08725dd02eb807097ea415c40ac2'),
                  (100,'eb9058c3a382ffc7106e4002c42a8d85','34c79159aae087324466b33579ac346caf8a40050340288f3718d24318392d0f')]:
    file=get(f'cifar{d}.tar.gz',f'https://cave.cs.toronto.edu/kriz/cifar-{d}-python.tar.gz',md5)
    base='cifar-10-batches-py' if d==10 else 'cifar-100-python'
    if not (root/base).exists():
        with tarfile.open(file) as z:z.extractall(root,filter='data')
    get(f'c{d}.pt',f'https://huggingface.co/Raasa/moea-compression-checkpoints/resolve/0a97574ed3895b6fe32511cec75660ead15cc178/cifar{d}/resnet18/model_SA_best.pth.tar',sha)
for r in csv.DictReader(open('external_sources.csv')):
    name=r['source']
    folder='vgg' if 'vgg' in name else 'mobilenetv2'
    get(name,f'https://github.com/chenyaofo/pytorch-cifar-models/releases/download/{folder}/{name}',r['source_hash'])
