#include "kernel_operator.h"
using namespace AscendC;
// Split-half T/H/W 32/48/48 or 32 audio. All intermediates rounded as in npu_rotary_mul.
extern "C" __global__ __aicore__ void vidu_rotate(
 GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e, GM_ADDR f, GM_ADDR g,
 GM_ADDR target,GM_ADDR other, GM_ADDR phase, GM_ADDR offsets, GM_ADDR identity,
 uint32_t tokens,uint32_t mode) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 GlobalTensor<bfloat16_t> src,dst;
 GlobalTensor<float> ph,id;
 GlobalTensor<uint32_t> ix;
 ph.SetGlobalBuffer((__gm__ float*)phase);
 id.SetGlobalBuffer((__gm__ float*)identity);
 ix.SetGlobalBuffer((__gm__ uint32_t*)offsets);
 constexpr uint32_t W=4096;
 LocalTensor<bfloat16_t> in(TPosition::VECCALC,0,W*2),out(TPosition::VECCALC,16384,W*2);
 LocalTensor<float> vals(TPosition::VECCALC,32768,W),rot(TPosition::VECCALC,49152,W);
 LocalTensor<uint32_t> off(TPosition::VECCALC,65536,W);
 LocalTensor<float> scale(TPosition::VECCALC,81920,512),bias(TPosition::VECCALC,86016,128);
 bool pair=(mode&1), pack=(mode&2),seg=(mode&4),add=(mode&8);
 DataCopy(off,ix,W);
 if(add) DataCopy(bias,id,128);
 for(int j=0;j<2;j++) { SetFlag<HardEvent::V_MTE2>(j);SetFlag<HardEvent::MTE3_V>(j); }
 uint32_t pp=0;
 for(uint32_t job=GetBlockIdx();job<(pair?2:1)*tokens;job+=GetBlockNum()){
    uint32_t t=job%tokens;
    bool second=job>=tokens;
    GM_ADDR ptr=second?b:a;
    uint32_t row=t;
    if(seg) {
       uint32_t z=(t/512+2)/3;
       if(z)row-=(z*3-2)*512;
       switch(z){case 1:ptr=b;break;case 2:ptr=c;break;case 3:ptr=d;break;case 4:ptr=e;break;case 5:ptr=f;break;case 6:ptr=g;break;}
    }
    src.SetGlobalBuffer((__gm__ bfloat16_t*)ptr+row*W);
    uint32_t index=t;
    if(pack&&(!pair||second)){
       uint32_t r=t+(tokens==1536?9728:0);
       index=((r/1024)*8+((r/128)%4)*2+((r/8)%2))*128+(r/512%2)*64+((r/16)%8)*8+r%8;
    }
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)(second?other:target)+index*W);
    auto si=scale[pp*256];auto ip=in[pp*W];auto op=out[pp*W];
    WaitFlag<HardEvent::V_MTE2>(pp);
    DataCopy(ip,src,W);DataCopy(si,ph[t*256],256);
    SetFlag<HardEvent::MTE2_V>(pp);WaitFlag<HardEvent::MTE2_V>(pp);
    Cast(vals,ip,RoundMode::CAST_NONE,W);
    PipeBarrier<PIPE_V>();
    Gather(rot,vals,off,0u,W);
    PipeBarrier<PIPE_V>();
    for(int h=0;h<128;h+=64){
        Mul(vals[h],vals[h],si[h],64,32,{1,1,1,16,16,0});
        Mul(rot[h],rot[h],si[128+h],64,32,{1,1,1,16,16,0});
    }
    PipeBarrier<PIPE_V>();
    Add(vals,vals,rot,W);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(pp);
    Cast(op,vals,RoundMode::CAST_RINT,W);
    if(add) {
       PipeBarrier<PIPE_V>();
       Cast(vals,op,RoundMode::CAST_NONE,W);
       PipeBarrier<PIPE_V>();
       for(int h=0;h<128;h+=64)Add(vals[h],vals[h],bias[h],64,32,{1,1,1,16,16,0});
       PipeBarrier<PIPE_V>();
       Cast(op,vals,RoundMode::CAST_RINT,W);
    }
    SetFlag<HardEvent::V_MTE2>(pp);
    SetFlag<HardEvent::V_MTE3>(pp);WaitFlag<HardEvent::V_MTE3>(pp);
    DataCopy(dst,op,W);
    SetFlag<HardEvent::MTE3_V>(pp);
    pp^=1;
 }
 for(int j=0;j<2;j++) { WaitFlag<HardEvent::V_MTE2>(j);WaitFlag<HardEvent::MTE3_V>(j); }
}
