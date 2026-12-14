// Vidu 22-frame TND transport. Each 8-token run is 64 KiB.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void vidu_value(
    GM_ADDR hk, GM_ADDR v0, GM_ADDR v1, GM_ADDR v2, GM_ADDR v3, GM_ADDR v4, GM_ADDR v5, GM_ADDR v6, GM_ADDR ck, GM_ADDR cv, GM_ADDR ak, GM_ADDR av,
    GM_ADDR tk, GM_ADDR tv, GM_ADDR dk, GM_ADDR dv, uint32_t refresh) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> dst, src;
    LocalTensor<uint16_t> ub(TPosition::VECCALC, 0, 65536);
    constexpr uint32_t heads = 4096;
    const uint32_t per = refresh==2 ? 1216+19 : (refresh==1 ? 1408+19 : 192);
    uint32_t pp=0;
    SetFlag<HardEvent::MTE3_MTE2>(0); SetFlag<HardEvent::MTE3_MTE2>(1);
    for (uint32_t work=GetBlockIdx()+(refresh==2?1216:per); work<per*2; work+=GetBlockNum()) {
        const bool value=work>=per;
        const uint32_t raw=value?work-per:work;
        const uint32_t item=raw+(refresh==2 ? (raw>=1216?192:0) : (refresh==1?0:1216));
        uint32_t offset=0, target=0, rows=8;
        GM_ADDR from;
        if (item<1408) {
            const uint32_t t=item/64;
            const uint32_t r=(item/2)%32, w=item%2;
            target=(((t/2)*8+(r/8)*2+w)*16+(t%2)*8+r%8)*8;
            const bool history=t<19;
            offset=(history?item:item-1216)*8;
            from=history?hk:(value?cv:ck);
            if(history && value) {
                const uint32_t part=(t+2)/3;
                switch(part) {
                    case 0:from=v0;break; case 1:from=v1;break;
                    case 2:from=v2;break; case 3:from=v3;break;
                    case 4:from=v4;break; case 5:from=v5;break;
                    default:from=v6;
                }
                if(part) offset-=(part*3-2)*512;
            }
        } else if (item<1412) {
            offset=(item-1408)*8; target=11264+offset; rows=item==1411?1:8; from=value?av:ak;
        } else {
            offset=(item-1412)*8; target=11289+offset; rows=item==1426?5:8; from=value?tv:tk;
        }
        src.SetGlobalBuffer((__gm__ uint16_t*)from+offset*heads);
        dst.SetGlobalBuffer((__gm__ uint16_t*)(value?dv:dk)+target*heads);
        WaitFlag<HardEvent::MTE3_MTE2>(pp);
        DataCopy(ub[pp*32768],src,rows*heads);
        SetFlag<HardEvent::MTE2_MTE3>(pp);
        WaitFlag<HardEvent::MTE2_MTE3>(pp);
        DataCopy(dst,ub[pp*32768],rows*heads);
        SetFlag<HardEvent::MTE3_MTE2>(pp);
        pp^=1;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(1);
}
