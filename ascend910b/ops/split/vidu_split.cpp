#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void vidu_split(GM_ADDR input, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t tokens) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> src, a,b,c;
    src.SetGlobalBuffer((__gm__ uint16_t*)input);
    a.SetGlobalBuffer((__gm__ uint16_t*)q);
    b.SetGlobalBuffer((__gm__ uint16_t*)k);
    c.SetGlobalBuffer((__gm__ uint16_t*)v);
    constexpr uint32_t W=4096;
    LocalTensor<uint16_t> ub(TPosition::VECCALC,0,12*W);
    uint32_t pp=0;
    SetFlag<HardEvent::MTE3_MTE2>(0);SetFlag<HardEvent::MTE3_MTE2>(1);
    for(uint32_t j=GetBlockIdx();j<tokens/2;j+=GetBlockNum()) {
        auto x=ub[pp*6*W];
        WaitFlag<HardEvent::MTE3_MTE2>(pp);
        DataCopy(x,src[j*6*W],6*W);
        SetFlag<HardEvent::MTE2_MTE3>(pp);WaitFlag<HardEvent::MTE2_MTE3>(pp);
        DataCopyParams p(64,8,16,0);
        DataCopy(a[j*2*W],x,p);
        DataCopy(b[j*2*W],x[128],p);
        DataCopy(c[j*2*W],x[256],p);
        SetFlag<HardEvent::MTE3_MTE2>(pp);
        pp^=1;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);WaitFlag<HardEvent::MTE3_MTE2>(1);
}
