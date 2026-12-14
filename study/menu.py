"""Lossless index packets. Decoder for internal verified experiment data only."""
import numpy as np,struct,zstandard as zstd,lz4.block as lz
from numba import njit
from measure import pack,huff_unpack,lengths,canonical,fixed_unpack
MODES=['Raw','Packed','LZ4','Z1','Z9','Z19','Huff','ANS1','ANS2','ANS4']
@njit
def emit(ix,f,base):
    x=1<<23
    buf=np.empty(len(ix)*3+16,np.uint8)
    j=len(buf)
    for i in range(len(ix)-1,-1,-1):
        s=ix[i]
        b=int(f[s])
        while x >= (1<<18)*b:
            j-=1
            buf[j]=x&255
            x>>=8
        x=((x//b)<<13)+(x%b)+int(base[s])
    return x,buf[j:]

@njit
def readans(x,f,values,data,n):
    lut=np.empty(8192,np.uint32)
    p=0
    for i in range(len(f)):
        for a in range(int(f[i])):
            lut[p]=(i<<13)+a
            p+=1
    assert p==8192
    arr=np.empty(n,values.dtype)
    pos=0
    for j in range(n):
        v=int(lut[x&8191])
        i=v>>13
        arr[j]=values[i]
        x=int(f[i])*(x>>13)+(v&8191)
        while x<8388608:
            x=(x<<8)+int(data[pos])
            pos+=1
    assert pos==len(data) and x==8388608
    return arr

def encode_ans(a,g):
    if len(a)%g:return None
    u,idx,cnt=np.unique(a.view('<u'+str(g)),return_inverse=True,return_counts=True)
    if len(u)>4096:return None
    ideal=cnt*(8192/len(idx))
    f=np.maximum(1,np.floor(ideal)).astype(np.int64)
    diff=int(8192-f.sum())
    if diff>0:f[np.argsort(f-ideal)[:diff]]+=1
    if diff<0:
        for j in np.argsort(-f):
            cut=min(-diff,int(f[j]-1))
            f[j]-=cut
            diff+=cut
            if diff==0:break
    assert min(f)>0 and sum(f)==8192
    x,data=emit(idx,f,np.cumsum(f)-f)
    return struct.pack('<HI',len(f),x)+u.tobytes()+f.astype('<u2').tobytes()+data.tobytes()

def encode(a,k,tag):
    if tag=='Raw':return a.tobytes()
    if tag=='Packed':
        return pack(a,np.full(k,(k-1).bit_length(),np.uint8),np.arange(k,dtype=np.int64)).tobytes()
    if tag=='LZ4':return lz.compress(a,store_size=False)
    if tag.startswith('Z'):return zstd.ZstdCompressor(level=int(tag[1:])).compress(a)
    if tag=='Huff':
        lens=lengths(a,k)
        assert lens.max()<=32
        return lens.tobytes()+pack(a,lens,canonical(lens)).tobytes()
    return encode_ans(a,int(tag[-1]))

def decode(data,size,k,tag):
    if tag=='Raw':return np.frombuffer(data,np.uint8)
    if tag=='Packed':
        v=np.empty(size,np.uint8)
        fixed_unpack(np.frombuffer(data,np.uint8),(k-1).bit_length(),v)
        return v
    if tag=='Huff':
        v=np.empty(size,np.uint8)
        huff_unpack(np.frombuffer(data,np.uint8,offset=k),np.frombuffer(data,np.uint8,k),v)
        return v
    if tag=='LZ4':return np.frombuffer(lz.decompress(data,uncompressed_size=size),np.uint8)
    if tag.startswith('Z'):return np.frombuffer(zstd.ZstdDecompressor().decompress(data),np.uint8)
    g=int(tag[-1])
    n,x=struct.unpack_from('<HI',data)
    u=np.frombuffer(data,'<u'+str(g),n,6)
    f=np.frombuffer(data,'<u2',n,6+g*n)
    v=np.frombuffer(data,np.uint8,offset=6+(g+2)*n)
    return readans(x,f,u,v,size//g).view(np.uint8)

def make_frame(ids,k,tag):
    data=encode(ids,k,tag)
    if data is None:return None
    return struct.pack('<BII',MODES.index(tag),len(ids),len(data))+data

def unframe(buf):
    mode,n,size=struct.unpack_from('<BII',buf)
    assert size+9==len(buf)
    return MODES[mode],n,memoryview(buf)[9:]
