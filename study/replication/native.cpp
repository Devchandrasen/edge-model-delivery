// Portable decoder timing for internally generated .bench inputs. No network or inference.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;
using Bytes=vector<uint8_t>;
void require(bool ok){if(!ok) throw runtime_error("Invalid data or decode mismatch");}
struct Cursor{
  const uint8_t *p,*end;
  const uint8_t *take(size_t n){require(n<=size_t(end-p));auto q=p;p+=n;return q;}
  uint32_t u(unsigned n){auto q=take(n);uint32_t x=0;for(unsigned i=0;i<n;++i)x|=uint32_t(q[i])<<(8*i);return x;}
  float f(){float x;memcpy(&x,take(4),4);return x;}
};
void expand_ans(Cursor c,uint8_t* out,uint32_t n){
  uint32_t k=c.u(2),x=c.u(4);require(k>=1 && k<=255);
  const auto symbols=c.take(k);
  array<uint16_t,256> f;
  array<uint32_t,8192> table;
  unsigned pos=0;
  for(unsigned j=0;j<k;j++){
    unsigned freq=c.u(2); require(freq>0 && pos+freq<=8192);f[j]=freq;
    for(unsigned i=0;i<freq;i++)table[pos++]=(j<<13)|i;
  }
  require(pos==8192);
  for(uint32_t t=0;t<n;t++){
    auto v=table[x&8191u],s=v>>13;
    out[t]=symbols[s];x=f[s]*(x>>13)+(v&8191u);
    while(x<(1u<<23))x=(x<<8)|c.u(1);
  }
  require(x==(1u<<23)&&c.p==c.end);
}
int main(int argc,char**argv){
  try{
    if(argc!=2){cerr<<"Usage: edgebench FILE.bench\n";return 2;}
    ifstream in(argv[1],ios::binary|ios::ate);require(in.good());
    size_t len=size_t(in.tellg());require(len<500000000 && len>=16);
    Bytes payload(len);in.seekg(0);in.read((char*)payload.data(),len);require(in.good());
    Cursor cur{payload.data(),payload.data()+len};
    require(cur.u(4)==0x31474445);
    auto n=cur.u(4), k=cur.u(4), m=cur.u(4);
    require(n<=100000000 && n>0 && k>0 && k<=1000000 && m>0 && m<=4096);
    vector<unsigned> widths(k);vector<float> scales(k);
    uint64_t count=0;
    for(auto& u:widths){u=cur.u(4);count+=u;}require(count==n);
    for(auto& s:scales){s=cur.f();require(isfinite(s) && s>0);}
    const auto raw=cur.take(n);
    vector<float> weights(n);
    Bytes ids(n);
    auto run=[&](bool compressed){
      Cursor c=cur;
      const uint8_t *q=raw;
      if(compressed){
        unsigned offset=0;
        for(unsigned i=0;i<m;i++){
          require(c.u(1)==7);
          auto size=c.u(4),bytes=c.u(4);require(size<=n-offset);
          const uint8_t *begin=c.take(bytes);
          expand_ans({begin,begin+bytes},ids.data()+offset,size);offset+=size;
        }
        require(c.p==c.end && offset==n);q=ids.data();
      }
      size_t pos=0;
      for(unsigned i=0;i<k;i++){
        const auto last=pos+widths[i];float s=scales[i];
        for(;pos<last;pos++)weights[pos]=float(int(q[pos])-127)*s;
      }
    };
    auto check=[&](bool compressed){
      if(compressed)require(!memcmp(ids.data(),raw,n));
      unsigned p=0;
      for(unsigned i=0;i<k;i++)for(unsigned j=0;j<widths[i];j++,p++)
        require(weights[p]==float(int(raw[p])-127)*scales[i]);
    };
    using Timer=chrono::steady_clock;
    cout<<"trial,position,format,indices,bytes,ms\n";mt19937 rng(1721);
    for(int r=-3;r<30;r++){
      bool first=rng()&1;
      for(int t=0;t<2;t++){
        bool compressed=first^(t!=0);
        auto st=Timer::now();run(compressed);auto end=Timer::now();
        check(compressed);
        if(r>=0)cout<<r<<","<<t<<","<<(compressed?"ANS1":"Raw")<<","<<n<<","
                    <<(compressed?size_t(cur.end-cur.p):size_t(n))<<","<<setprecision(10)
                    <<chrono::duration<double,milli>(end-st).count()<<"\n";
      }
    }
    return 0;
  }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
