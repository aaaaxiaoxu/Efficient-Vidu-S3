#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void vidu_rank(GM_ADDR input,GM_ADDR output,GM_ADDR idx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 GlobalTensor<bfloat16_t> src;
 GlobalTensor<uint32_t> dst, ix;
 src.SetGlobalBuffer((__gm__ bfloat16_t*)input);
 dst.SetGlobalBuffer((__gm__ uint32_t*)output);
 ix.SetGlobalBuffer((__gm__ uint32_t*)idx);
 LocalTensor<bfloat16_t> x(TPosition::VECCALC,0,960);
 LocalTensor<float> val(TPosition::VECCALC,2048,128);
 LocalTensor<float> tmp(TPosition::VECCALC,4096,512);
 LocalTensor<float> out(TPosition::VECCALC,8192,512);
 LocalTensor<uint32_t> ids(TPosition::VECCALC,12288,128);
 LocalTensor<uint32_t> top(TPosition::VECCALC,16384,384);
 LocalTensor<float> keys(TPosition::VECCALC,20480,384);
 LocalTensor<float> pairs(TPosition::VECCALC,24576,768);
 LocalTensor<uint32_t> result(TPosition::VECCALC,28672,384);
 LocalTensor<float> bias(TPosition::VECCALC,32768,192);
 unsigned h=GetBlockIdx();
 DataCopy(x,src[h*960],960);
 DataCopy(ids,ix,128);
 Duplicate(val,-3.4e38f,128);
 Duplicate(bias,0.f,192);
 PipeBarrier<PIPE_V>();
 Duplicate(bias[16],-128.f,16,6,1,4);
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 uint64_t n=0;
 for(unsigned i=0;i<12;i++) {
   Cast(val,x[80*i],RoundMode::CAST_NONE,80);
   PipeBarrier<PIPE_V>();
   Sort<float,true>(out,val,ids,tmp,4);
   PipeBarrier<PIPE_V>();
   GatherMask(top[16*i],out.ReinterpretCast<uint32_t>(),uint8_t(2),true,32,{1,1,8,0},n);
   PipeBarrier<PIPE_V>();
 }
 Cast(keys,top.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,192);
 PipeBarrier<PIPE_V>();
 Sub(keys,bias,keys,192);
 PipeBarrier<PIPE_V>();
 Sort32(pairs,keys,top,6);
 PipeBarrier<PIPE_V>();
 GatherMask(result,pairs.ReinterpretCast<uint32_t>(),uint8_t(2),true,384,{1,1,8,0},n);
 SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 DataCopy(dst[h*192],result,192);
}
