from pathlib import Path
import hashlib,zipfile,tarfile,requests,sys,shutil,io,concurrent.futures
root=Path('vendor')
root.mkdir(exist_ok=True)
def get(u,file):
    p=root/file
    if not p.exists():
        x=requests.get(u,timeout=(12,90)); x.raise_for_status()
        if p.suffix=='.aar':
            with zipfile.ZipFile(io.BytesIO(x.content)) as zz:
                assert zz.testzip() is None and 'jni/arm64-v8a/libonnxruntime.so' in zz.namelist()
        p.write_bytes(x.content)
    expected={'zstd.tar.gz':'37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3',
              'ort.aar':'04a4617a9c797cf49225595e45b5546081cb34c86ac817581141577d3b7dbfe2'}
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if digest!=expected[file]:raise RuntimeError('Unexpected SHA-256 for '+file)
    print(file,digest,flush=True)
    return p
def zstd():
    # The official 1.5.7 release archive on GitHub.
    f=get('https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.5.7','zstd.tar.gz')
    with tarfile.open(f) as t:
        t.extractall(root,filter='data')
def ort():
    f=get('https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar','ort.aar')
    with zipfile.ZipFile(f) as z:
        for x in z.namelist():
            if x.startswith('headers/') or x=='jni/arm64-v8a/libonnxruntime.so' or 'LICENSE' in x:
                z.extract(x,root)
        print([x for x in z.namelist() if 'onnxruntime_c_api.h' in x],flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as t:list(t.map(lambda f:f(),[ort,zstd]))
