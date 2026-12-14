"""Measure a fresh weight load into an existing CPU graph and one prediction.
Only use the internally generated, trusted arrays. This is not a general file reader.
"""
import csv, heapq, struct, time, json, platform
from pathlib import Path
import numpy as np
import numba
from numba import njit
import torch
import zstandard as zstd
from select_model import resnet,layout

def lengths(ids,k):
    freq=np.bincount(ids,minlength=k)
    lens=np.zeros(k,np.uint8)
    queue=[(int(v),i,[i]) for i,v in enumerate(freq) if v>0]
    heapq.heapify(queue)
    counter=k
    while len(queue)>1:
        x,_,a=heapq.heappop(queue)
        y,_,b=heapq.heappop(queue)
        lens[a+b]+=1
        heapq.heappush(queue,(x+y,counter,a+b))
        counter+=1
    if not lens.any(): lens[ids[0]]=1
    return lens

@njit
def canonical(lens):
    codes=np.zeros(len(lens),np.int64)
    code=0
    for n in range(1,int(lens.max())+1):
        code*=2
        for symbol in range(len(lens)):
            if lens[symbol]==n:
                codes[symbol]=code
                code+=1
    return codes

@njit
def pack(ids,lens,codes):
    output=np.zeros(4*len(ids)+6,np.uint8)
    buf,bits,j=0,0,0
    for s in ids:
        buf=(buf<<lens[s])|codes[s]
        bits+=int(lens[s])
        while bits>=8:
            bits-=8
            output[j]=(buf>>bits)&255
            j+=1
        buf=buf&((1<<bits)-1)
    if bits:
        output[j]=(buf<<(8-bits))&255
        j+=1
    return output[:j+5]

@njit
def huff_unpack(src,lens,out):
    # 10-bit prefix table decoding up to four symbols at a time.
    codes=canonical(lens)
    first=np.zeros(1024,np.int32)
    for s in range(len(lens)):
        n=int(lens[s])
        if n==0 or n>10: continue
        for z in range(codes[s]<<(10-n),(codes[s]+1)<<(10-n)):
            first[z]=(n<<8)|s
    table=np.zeros((1024,6),np.uint8)
    for z in range(1024):
        bits=0
        for j in range(4):
            item=first[(z<<bits)&1023]
            n=item>>8
            if n==0 or bits+n>10: break
            bits+=n
            table[z,j]=item&255
            table[z,4]=j+1
            table[z,5]=bits
    i=0
    bit=0
    while i<len(out):
        p=bit>>3
        key=((int(src[p])<<16)|(int(src[p+1])<<8)|int(src[p+2]))>>(14-(bit&7))&1023
        count=int(table[key,4])
        if count>0:
            for a in range(min(count,len(out)-i)):
                out[i+a]=table[key,a]
            i+=count
            bit+=int(table[key,5])
        else:
            word=(int(src[p])<<32)|(int(src[p+1])<<24)|(int(src[p+2])<<16)|(int(src[p+3])<<8)|int(src[p+4])
            found=False
            for s in range(len(lens)):
                n=int(lens[s])
                if n>10 and (word>>(40-(bit&7)-n))&((1<<n)-1)==codes[s]:
                    out[i]=s
                    bit+=n
                    i+=1
                    found=True
                    break
            if not found: raise ValueError("invalid code")

@njit
def fixed_unpack(src,n,out):
    for i in range(len(out)):
        bit=i*n
        p=bit>>3
        out[i]=((int(src[p])<<8)|int(src[p+1]))>>(16-(bit&7)-n)&((1<<n)-1)

@njit
def expand(ids,book,out):
    for i in range(len(ids)):
        out[i]=book[ids[i]]

def encode(ids,book,bounds,side):
    k=len(book)
    width=(k-1).bit_length()
    fixed=pack(ids,np.full(k,width,np.uint8),np.arange(k,dtype=np.int64)).tobytes()
    pieces=[]
    for a,b in zip(bounds,bounds[1:]):
        lens=lengths(ids[a:b],k)
        assert lens.max()<=32
        data=pack(ids[a:b],lens,canonical(lens)).tobytes()
        pieces.append(struct.pack('<I',len(data))+lens.tobytes()+data)
    payloads={'Huffman':b''.join(pieces),'Packed':fixed,'U8':ids.tobytes()}
    for level in [1,9]:
        payloads['Zstd'+str(level)]=zstd.ZstdCompressor(level=level).compress(ids)
    return {tag:struct.pack('<8sIII',tag.encode(),k,len(side),len(ids))+book.tobytes()+side.tobytes()+data
            for tag,data in payloads.items()}

def unpack(packet,bounds):
    tag,k,ns,count=struct.unpack_from('<8sIII',packet)
    tag=tag.rstrip(b'\0').decode()
    book=np.frombuffer(packet,dtype=np.float32,count=k,offset=20)
    pos=20+k*4
    side=memoryview(packet)[pos:pos+ns]
    pos+=ns
    data=memoryview(packet)[pos:]
    if tag=='Huffman':
        ids=np.empty(count,np.uint8)
        p=0
        for a,b in zip(bounds,bounds[1:]):
            length=struct.unpack_from('<I',data,p)[0]
            lens=np.frombuffer(data,np.uint8,k,p+4)
            p+=4+k
            huff_unpack(np.frombuffer(data,np.uint8,length,p),lens,ids[a:b])
            p+=length
        assert p==len(data)
    elif tag=='Packed':
        ids=np.empty(count,np.uint8)
        fixed_unpack(np.frombuffer(data,np.uint8),(k-1).bit_length(),ids)
    elif tag=='U8':
        ids=np.frombuffer(data,np.uint8)
    else:
        ids=np.frombuffer(zstd.ZstdDecompressor().decompress(data),np.uint8)
    return book,ids,side

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=resnet()
    with np.load('selected.npz') as d:
        ids,book,bounds,side,sample=[d[k] for k in ['ids','book','bounds','side','sample']]
    sample=torch.from_numpy(sample)
    params=[x.numpy().ravel() for _,x in layout(model)]
    extras=[v.numpy().reshape(-1).view(np.uint8) for k,v in model.state_dict().items() if k not in dict(layout(model))]
    all_packets=encode(ids,book,bounds,side)
    def load(packet):
        code,index,aux=unpack(packet,bounds)
        offset=0
        for dst in extras:
            dst[:]=np.frombuffer(aux,np.uint8,len(dst),offset)
            offset+=len(dst)
        assert offset==len(aux)
        for dst,a,b in zip(params,bounds,bounds[1:]):
            expand(index[a:b],code,dst)
    for name,packet in all_packets.items():
        c,i,s=unpack(packet,bounds)
        assert np.array_equal(ids,i) and c.tobytes()==book.tobytes() and bytes(s)==side.tobytes()
        load(packet)
        assert np.concatenate(params).tobytes()==book[ids].tobytes()
        assert np.concatenate(extras).tobytes()==side.tobytes()
        print(name,len(packet),'verified',flush=True)
    rng=np.random.default_rng(20261213)
    rows=[]
    reference=model(sample)
    clock=time.perf_counter_ns
    for trial in range(-5,50):
        for name in rng.permutation(list(all_packets)):
            packet=all_packets[name]
            start=clock()
            load(packet)
            mid=clock()
            logits=model(sample)
            stop=clock()
            assert torch.equal(logits,reference)
            if trial>=0:
                rows.append(dict(trial=trial,format=str(name),bytes=len(packet),load_ms=(mid-start)/1e6,
                                 forward_ms=(stop-mid)/1e6,local_ms=(stop-start)/1e6))
    with open('measurements.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary=[]
    for tag,pkt in all_packets.items():
        group=[r for r in rows if r['format']==tag]
        row=dict(format=tag,bytes=len(pkt))
        for field in ['load_ms','forward_ms','local_ms']:
            for pct in (50,95):
                row[field+'_p'+str(pct)]=round(float(np.percentile([r[field] for r in group],pct)),5)
        summary.append(row)
        print(row,flush=True)
    with open('summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    with open('link_scenarios.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['Mbps','format','transfer_ms','estimated_median_ms','estimated_p95_ms'])
        for mbps in [10,25,50,100,250,500,1000,2500,5000,10000]:
            for r in summary:
                t=8*r['bytes']/(1000*mbps)
                w.writerow([mbps,r['format'],t,t+r['local_ms_p50'],t+r['local_ms_p95']])
    Path('environment.json').write_text(json.dumps(dict(python=platform.python_version(),os=platform.system(),
        processor=platform.processor(),numba=numba.__version__,zstd=zstd.__version__,threads=1),indent=2))

if __name__=='__main__':
    main()
