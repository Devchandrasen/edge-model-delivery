from pathlib import Path
import hashlib,requests,shutil,tarfile,csv,sys
IN=Path('inputs')
OUT=Path('results')
IN.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
assets={
    'resnet50-11ad3fa6.pth':'https://download.pytorch.org/models/resnet50-11ad3fa6.pth',
    'convnext_tiny-983f1562.pth':'https://download.pytorch.org/models/convnext_tiny-983f1562.pth',
    'vit_b_16-c867db91.pth':'https://download.pytorch.org/models/vit_b_16-c867db91.pth',
    'imagenette2-320.tgz':'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz'}
def checksum(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(name,url,expected=None):
    p=IN/name
    if not p.exists():
        tmp=IN/(name+'.part')
        cached=Path.home()/'.cache/torch/hub/checkpoints'/name
        if cached.exists():shutil.copyfile(cached,tmp)
        else:
            with requests.get(url,stream=True,timeout=(20,180)) as r:
                r.raise_for_status()
                with open(tmp,'wb') as f:
                    for chunk in r.iter_content(1<<20):f.write(chunk)
        if expected:assert checksum(tmp).startswith(expected)
        tmp.replace(p)
    h=checksum(p)
    if expected:assert h.startswith(expected)
    print(p,p.stat().st_size,h,flush=True)
    return h
def main():
    import concurrent.futures
    hashes=Path('model_inputs.sha256')
    ids={line.split()[1]:line.split()[0] for line in hashes.read_text().splitlines()} if hashes.exists() else {}
    def job(item):
        name,url=item
        h=download(name,url,ids.get(name,name.split('-')[-1][:8] if name.endswith('.pth') else None))
        return h+'  '+name
    with concurrent.futures.ThreadPoolExecutor(3) as pool:rows=list(pool.map(job,assets.items()))
    if not hashes.exists():hashes.write_text('\n'.join(rows)+'\n')
    with tarfile.open(IN/'imagenette2-320.tgz') as f:
        for t in f:
            if t.isfile() and t.name.startswith('imagenette2-320/val/') and t.name.endswith('.JPEG') and not Path(t.name).name.startswith('.'):
                f.extract(t,IN,filter='data')
    assert len(list(IN.glob('imagenette2-320/val/*/*.JPEG')))==3925
if __name__=='__main__':main()
