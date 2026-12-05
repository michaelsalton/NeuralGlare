#pragma pack_matrix(column_major)
#ifdef SLANG_HLSL_ENABLE_NVAPI
#include "nvHLSLExtns.h"
#endif

#ifndef __DXC_VERSION_MAJOR
// warning X3557: loop doesn't seem to do anything, forcing loop to unroll
#pragma warning(disable : 3557)
#endif

RWStructuredBuffer<uint > _SplatCount : register(u2);

RWBuffer<uint > _SplatArgs : register(u4);

[numthreads(1, 1, 1)]
void SplatSetup(uint3 id_0 : SV_DispatchThreadID)
{
    int _S1 = ((_SplatCapacity));
    uint _S2 = min(_SplatCount[int(0)], uint(_S1));
    ((_SplatArgs))[(0U)] = (6U);
    ((_SplatArgs))[(1U)] = (_S2 * 7U);
    ((_SplatArgs))[(2U)] = (0U);
    ((_SplatArgs))[(3U)] = (0U);
    ((_SplatArgs))[(4U)] = ((_S2 * 14U + 63U) / 64U);
    ((_SplatArgs))[(5U)] = (1U);
    ((_SplatArgs))[(6U)] = (1U);
    return;
}

