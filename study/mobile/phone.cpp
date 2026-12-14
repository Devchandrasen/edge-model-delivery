// Internal test fixtures from pack.py only. CPU FP32 model with explicit weight inputs.
#include <onnxruntime_cxx_api.h>
#include <zstd.h>
#include <unistd.h>
#include <sys/socket.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
using namespace std;
using Bytes=vector<uint8_t>;
using Timer=chrono::steady_clock;
void check(bool ok){if(!ok){cerr<<"trial integrity failure\n";abort();}}
struct Reader{
    const uint8_t *p,*end;
    Reader(const uint8_t *a,size_t n):p(a),end(a+n){}
    Reader(const Bytes &a):Reader(a.data(),a.size()){}
    const uint8_t* take(size_t n){check(n<=size_t(end-p));auto q=p;p+=n;return q;}
    unsigned u(int n=4){const auto a=take(n);unsigned v=0;for(int i=0;i<n;i++)v|=unsigned(a[i])<<(8*i);return v;}
    Bytes blob(){auto n=u();auto q=take(n);return Bytes(q,q+n);}
    string str(){auto a=blob();return {a.begin(),a.end()};}
};
struct Field{string name;unsigned type,off;vector<int64_t> shape;};
template<int G> void ans(Reader c, uint8_t* dst,size_t n){
    unsigned k=c.u(2),x=c.u();
    check(k>0 && k<=4096 && n%G==0);
    auto symbols=c.take(k*G);
    array<uint16_t,4096> f;
    array<uint32_t,8192> lut;
    unsigned pos=0;
    for(unsigned j=0;j<k;j++){
        auto freq=c.u(2);check(freq>0&&pos+freq<=8192);f[j]=freq;
        for(unsigned i=0;i<freq;i++)lut[pos++]=(j<<13)|i;
    }
    check(pos==8192);
    for(size_t i=0;i<n;i+=G){
        auto v=lut[x&8191u],sym=v>>13;
        memcpy(dst+i,symbols+sym*G,G);
        x=f[sym]*(x>>13)+(v&8191u);
        while(x<(1u<<23)) x=(x<<8)|c.u(1);
    }
    check(c.p==c.end&&x==(1u<<23));
}
void huff(Reader c, uint8_t* dst,unsigned n,unsigned k){
    const auto l=c.take(k);
    uint64_t start[33]={},count[33]={};uint8_t sym[33][256];
    uint16_t shortcodes[1024]={};
    for(int m=1;m<=32;m++){
        start[m]=2*(start[m-1]+count[m-1]);
        for(unsigned j=0;j<k;j++)if(l[j]==m){
            auto cd=start[m]+count[m];
            sym[m][count[m]++]=j;
            check(cd<(1ull<<m));
            if(m<=10)for(unsigned v=cd<<(10-m);v<((cd+1)<<(10-m));++v)shortcodes[v]=(m<<8)|j;
        }
    }
    unsigned bit=0;
    for(unsigned j=0;j<n;j++){
        auto i=bit/8;check(i+5<=size_t(c.end-c.p));
        auto t=c.p+i;
        unsigned key=(((unsigned)t[0]<<16)|(t[1]<<8)|t[2])>>(14-(bit%8))&1023;
        if(auto z=shortcodes[key]){dst[j]=z&255;bit+=z>>8;continue;}
        uint64_t w=0;for(int a=0;a<5;a++)w=(w<<8)|t[a];
        bool found=false;
        for(int m=11;m<=32;m++){
            auto v=(w>>(40-bit%8-m))&((1ull<<m)-1);
            if(v>=start[m] && v-start[m]<count[m]){
                dst[j]=sym[m][v-start[m]];bit+=m;found=true;break;
            }
        }
        check(found);
    }
}
struct Plan{string tag;Bytes file;};
int main(int argc,char **argv){
    check(argc==3);
    ifstream in(argv[1],ios::binary|ios::ate);check(in.good());
    auto sz=in.tellg();check(sz>0&&sz<100000000);Bytes content(sz);in.seekg(0);in.read((char*)content.data(),sz);check(in.good());
    Reader r(content);check(memcmp(r.take(4),"OVR2",4)==0);Bytes g=r.blob();
    vector<Field> fields;
    for(auto j=r.u();j;j--){
        Field f;f.name=r.str();f.type=r.u();f.off=r.u();
        for(auto k=r.u();k;k--)f.shape.push_back(r.u());
        fields.push_back(f);
    }
    auto image=r.blob(),logits=r.blob(),gold=r.blob(),header=r.blob();
    vector<Plan> plans;
    for(auto j=r.u();j;j--)plans.push_back({r.str(),r.blob()});
    check(r.p==r.end && plans.at(0).tag=="Bytes");
    Reader hr(header);
    unsigned K=hr.u();check(K<=256 && hr.u()==0);unsigned sideN=hr.u();
    vector<float> book(K),w(gold.size()),target(gold.size()),expected(logits.size()/4);
    memcpy(book.data(),hr.take(K*4),K*4);memcpy(expected.data(),logits.data(),logits.size());
    for(size_t i=0;i<gold.size();++i)target[i]=book.at(gold[i]);
    Bytes side(sideN),seen(gold.size()),buf(2000000),head(header.size());
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"delivery");
    Ort::SessionOptions options;options.SetIntraOpNumThreads(1);options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    Ort::Session net(env,g.data(),g.size(),options);
    auto mi=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    vector<const char*> names; vector<Ort::Value> inp;
    for(auto &f:fields){
        auto n=accumulate(f.shape.begin(),f.shape.end(),size_t(1),multiplies<size_t>());
        auto p=f.type==0?(uint8_t*)w.data():(f.type==1?side.data():image.data());
        check(n*4+f.off<=(f.type==0?w.size()*4:(f.type==1?side.size():image.size())));
        inp.push_back(Ort::Value::CreateTensor<float>(mi,(float*)(p+f.off),n,f.shape.data(),f.shape.size()));
        names.push_back(f.name.c_str());
    }
    check(net.GetInputCount()==names.size());
    const char *outputs[]={"logits"};
    cout<<"round,rate,order,policy,file_bytes,cached_bytes,wire_bytes,received_ms,restored_ms,infer_ms,total_ms,hit500,prediction,reference,max_abs_diff\n";
    using ns=chrono::nanoseconds;
    auto delta=[](auto a,auto b){return chrono::duration<double,milli>(a-b).count();};
    auto run=[&](unsigned policy,int rep,int rate,int pos){
        bool cached=policy==plans.size();
        auto &p=plans.at(cached?0:policy);
        size_t cache=cached?1048576:0;
        fill(w.begin(),w.end(),NAN);
        fill(side.begin(),side.end(),0);
        fill(seen.begin(),seen.end(),255);
        int sock[2];check(socketpair(AF_UNIX,SOCK_STREAM,0,sock)==0);
        const auto start=Timer::now();
        thread sender([&]{
            for(size_t a=cache;a<p.file.size();a+=16384){
                size_t b=min(a+16384,p.file.size());
                this_thread::sleep_until(start+ns((b-cache)*8000/rate));
                for(size_t i=a;i<b;){auto v=send(sock[0],p.file.data()+i,b-i,MSG_NOSIGNAL);check(v>0);i+=v;}
            }
            close(sock[0]);
        });
        size_t offset=0;
        auto receive=[&](uint8_t* to,size_t n){
            if(offset<cache){auto j=min(n,cache-offset);memcpy(to,p.file.data()+offset,j);offset+=j;to+=j;n-=j;}
            while(n){auto j=recv(sock[1],to,n,0);check(j>0);offset+=j;to+=j;n-=j;}
        };
        receive(head.data(),head.size());
        memcpy(book.data(),head.data()+12,K*4);
        memcpy(side.data(),head.data()+12+K*4,sideN);
        Timer::time_point got;
        for(unsigned a=0;a<gold.size();){
            uint8_t frame[9];receive(frame,9);Reader f(frame,9);
            auto mode=f.u(1),n=f.u(),b=f.u();
            check(n>0 && n<=gold.size()-a && b<=buf.size());
            receive(buf.data(),b);got=Timer::now();
            auto dest=seen.data()+a;Reader z(buf.data(),b);
            switch(mode){
                case 3:case 4:case 5:check(ZSTD_decompress(dest,n,buf.data(),b)==n);break;
                case 6:huff(z,dest,n,K);break;
                case 7:ans<1>(z,dest,n);break;
                case 8:ans<2>(z,dest,n);break;
                case 9:ans<4>(z,dest,n);break;
                default:check(false);
            }
            for(unsigned j=0;j<n;j++){check(dest[j]<K);w[a+j]=book[dest[j]];}
            a+=n;
        }
        auto restored=Timer::now();
        auto out=net.Run(Ort::RunOptions{nullptr},names.data(),inp.data(),inp.size(),outputs,1);
        const float *y=out[0].GetTensorData<float>();
        auto end=Timer::now();
        close(sock[1]);sender.join();
        check(offset==p.file.size() && seen==gold && head==header && !memcmp(w.data(),target.data(),w.size()*4));
        check(!memcmp(side.data(),header.data()+12+K*4,sideN));
        check(out[0].GetTensorTypeAndShapeInfo().GetElementCount()==expected.size());
        float err=0;
        for(size_t j=0;j<expected.size();j++){check(isfinite(y[j]));err=max(err,abs(y[j]-expected[j]));}
        auto label=max_element(y,y+expected.size())-y;
        auto want=max_element(expected.begin(),expected.end())-expected.begin();
        check(label==want && err<.001);
        if(rep>=0)cout<<rep<<','<<rate<<','<<pos<<','<<(cached?"Prefix1MiB":p.tag)<<','<<p.file.size()<<','<<cache<<','<<offset-cache<<','
            <<fixed<<setprecision(6)<<delta(got,start)<<','<<delta(restored,start)<<','<<delta(end,restored)<<','<<delta(end,start)<<','<<(delta(end,start)<=500)<<','<<label<<','<<want<<','<<err<<endl;
    };
    mt19937 rng(713645);
    vector<unsigned> order(plans.size()+1);iota(order.begin(),order.end(),0u);
    for(unsigned i:order)run(i,-1,1000,0);
    vector<pair<int,int>> rounds;
    for(int j=0;j<10;j++)for(int rate:{100,1000})rounds.emplace_back(j,rate);
    shuffle(rounds.begin(),rounds.end(),rng);
    for(auto [j,rate]:rounds){
        shuffle(order.begin(),order.end(),rng);
        for(unsigned t=0;t<order.size();t++)run(order[t],j,rate,t);
    }
    // Test the last fully reconstructed state on an additional fixed image panel.
    ifstream chk(argv[2],ios::binary|ios::ate);
    check(chk.good() && size_t(chk.tellg())==4+500*(12+image.size()));
    Bytes examples(size_t(chk.tellg()));chk.seekg(0);chk.read((char*)examples.data(),examples.size());check(chk.good());
    Reader panel(examples);check(panel.u()==500);
    cout<<"BEGIN_PANEL\nimage_index,target,archived,predicted\n";
    for(int i=0;i<500;++i){
        auto id=panel.u(),truth=panel.u(),ref=panel.u();
        memcpy(image.data(),panel.take(image.size()),image.size());
        auto out=net.Run(Ort::RunOptions{nullptr},names.data(),inp.data(),inp.size(),outputs,1);
        const float* y=out[0].GetTensorData<float>();
        for(unsigned j=0;j<expected.size();++j)check(isfinite(y[j]));
        cout<<id<<','<<truth<<','<<ref<<','<<(max_element(y,y+expected.size())-y)<<'\n';
    }
    check(panel.p==panel.end);
    return 0;
}
