"""Measure the benchmark on one already-authorized physical USB device. No installation."""
import os,sys,hashlib,pathlib,subprocess,secrets,re,time,csv,io,json,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parent
OUT=BASE/'raw';OUT.mkdir(exist_ok=True)
REPL=Path(os.environ.get("TBD_REPLICATION",BASE.parent/'replication')).resolve()
ADB=os.getenv("ADB") or shutil.which("adb") or str(Path(os.environ["LOCALAPPDATA"])/'Android/Sdk/platform-tools/adb.exe')
def adb(*args,timeout=170):
    p=subprocess.run([ADB,'-d']+list(map(str,args)),capture_output=True,text=True,timeout=timeout)
    if p.returncode:raise RuntimeError((p.stderr+p.stdout)[-360:])
    return p.stdout.strip()
def shell(*a):return adb('shell',*a)
def env():
    ret={s:shell("getprop",s) for s in ['ro.product.model','ro.soc.model','ro.product.cpu.abi','ro.build.version.release','ro.build.version.sdk']}
    assert ret['ro.product.model']==os.getenv('EXPECTED_MODEL','SM-S928B') and ret['ro.product.cpu.abi']=='arm64-v8a'
    return ret
def status():
    st=shell('dumpsys','battery')
    def val(f):
        m=re.search('^ +'+f+': ([^\\n]+)',st,flags=re.M)
        return m[1].strip() if m else None
    th=re.search(r'^Thermal Status:\s*(\d+)',shell('dumpsys','thermalservice'),re.M)
    return dict(usb=val('USB powered'),battery_pct=int(val('level')),battery_temp_C=int(val('temperature'))/10,thermal_status=int(th[1]) if th else None)
def run(key,app,files,args,expect):
    info=env();base='/data/local/tmp/modeltrial_'+secrets.token_hex(6)
    assert re.fullmatch('/data/local/tmp/modeltrial_[0-9a-f]{12}',base)
    created=[];hashes={}
    shell('mkdir',base)
    try:
        for name,p in [('bench',app),*files]:
            assert re.fullmatch(r'[A-Za-z0-9_.-]+',name) and not name.startswith('.')
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            dest=base+'/'+name
            created.append(dest)
            adb('push',p,dest)
            assert shell("sha256sum",dest).split()[0]==h
            hashes[name]=h
        shell("chmod","700",base+'/bench')
        before=status();print(key,'starting',before,flush=True)
        if (before['thermal_status'] or 0)>=3:raise RuntimeError("Cool device before measurement")
        cmd='cd '+base+' && LD_LIBRARY_PATH=. ./bench '+' '.join(args)
        text=shell(cmd)
        after=status()
        if key.startswith('mobile'):
            text,panel=text.split('BEGIN_PANEL\n')
            assert len(list(csv.DictReader(io.StringIO(panel))))==500
            (OUT/(key+'_panel.csv')).write_text(panel.strip()+'\n',encoding='utf8')
        records=list(csv.DictReader(io.StringIO(text)))
        assert len(records)==expect,(len(records),text[-420:])
        (OUT/(key+'.csv')).write_text(text+'\n',encoding='utf8')
        print(key,'passed',len(records),after,flush=True)
    finally:
        for dest in reversed(created):
            shell('rm','-f',dest)
        shell('rmdir',base)
        print(key,'temporary files removed',flush=True)
    (OUT/(key+'.json')).write_text(json.dumps(dict(hardware=info,start=before,end=after,sha256=hashes,rows=expect,removed=True),indent=2))
if __name__=='__main__':
    if sys.argv[1]=='decode':
        for k in (sys.argv[2:] or ['R50','CN','ViT']):
            assert k in ['R50','CN','ViT']
            run(k,REPL/'edgebench-arm64',[('weights.bench',REPL/'inputs'/(k+'.bench'))],['weights.bench'],60)
    elif sys.argv[1]=='infer':
        for k in (sys.argv[2:] or ['10','100']):
            assert k in ['10','100']
            run('mobile'+k,BASE/'phonebench',[('libonnxruntime.so',BASE/'vendor/jni/arm64-v8a/libonnxruntime.so'),('test.dat',BASE/('test'+k+'.dat')),('panel.bin',BASE/('examples'+k+'.bin'))],['test.dat','panel.bin'],100 if k=='10' else 80)
