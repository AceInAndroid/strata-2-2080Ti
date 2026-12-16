"""MSVC microbenchmark of Qwen4 pass keys on synthetic layer descriptors."""
from pathlib import Path
import subprocess
import tempfile

src = Path(__file__).resolve().parents[1]/'engine/src/poly'
q = (src/'qwen4.cpp').read_text('utf8')
e = (src/'engine.cpp').read_text('utf8')
code = r"""
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
struct Engine {
    struct { int kv_resident=0; } opt_;
    int64_t pos_=0;
    int decode_bubble_v06_mask() const { return 31; }
    int room_key(int n) const;
    virtual int head_key(int,int) const=0;
    virtual void pass_head_keys(int*,int) const=0;
};
struct Qwen4:Engine {
    struct Block { bool gdn; char padding[511]; } blocks_[64]{};
    int lo_=0,hi_=40, gdn_pp_max_win_=8,gdn_active_bank_=0;
    bool gdn_pp_active_=true, windowed_=true;
    int q4_d4_v05_mask() const {return 1;}
    int* d_gdn_bank_=&gdn_active_bank_;
    struct Basin { int resident_tokens() const { return 32768; } } basin,*basinkv_=&basin;
    bool basinkv_on() const { return basinkv_!=nullptr; }
    int head_key(int,int) const override;
    void pass_head_keys(int*,int) const override;
};
"""
code += e[e.index('int Engine::room_key('):e.index('// Records what `work`')]
code += q[q.index('void Qwen4::pass_head_keys('):q.index('void Qwen4::on_keep_truncate(')]
code += r"""
__declspec(noinline) void fill(Engine& e, bool fast,int* k,int n) {
    if(fast) e.pass_head_keys(k,n);
    else for(int j=0;j<40;j++) k[j]=e.head_key(j,n);
}
int main(){
    Qwen4 q;
    int a[40],b[40];
    for(int i=0;i<40;i++) q.blocks_[i].gdn=i%4!=3;
    for(int flags=0;flags<32;flags++) {
        q.basinkv_=flags&1?&q.basin:nullptr;
        q.d_gdn_bank_=flags&2?&q.gdn_active_bank_:nullptr;
        q.gdn_pp_active_=flags&4; q.windowed_=flags&8; q.gdn_active_bank_=flags>>4;
        for(int n=1;n<=9;n++) for(int p=2048;p<=262144;p*=2) for(int d=-1;d<=1;d++) {
            q.pos_=p-n+d; fill(q,false,a,n); fill(q,true,b,n);
            if(memcmp(a,b,sizeof(a))) return 1;
        }
    }
    q.basinkv_=nullptr;
    double times[2][9];
    for(int r=0;r<9;r++) for(int j=0;j<2;j++) {
        int f=(r+j)%2;
        auto t=std::chrono::steady_clock::now();
        for(int i=0;i<200000;i++){q.pos_=i; fill(q,f,a,1+i%8);}
        times[f][r]=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count()/200000;
    }
    for(auto& v:times) {std::sort(v,v+9); printf("%.2f ns per pass\n",v[4]);}
}
"""
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp)/'keys.cpp').write_text(code,encoding='utf8')
    subprocess.run(['cl','/O2','/EHsc','/utf-8','keys.cpp'],cwd=tmp,check=True)
    subprocess.run([str(Path(tmp)/'keys.exe')],cwd=tmp,check=True)
