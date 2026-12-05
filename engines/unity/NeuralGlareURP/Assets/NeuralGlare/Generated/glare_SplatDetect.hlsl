#pragma pack_matrix(column_major)
#ifdef SLANG_HLSL_ENABLE_NVAPI
#include "nvHLSLExtns.h"
#endif

#ifndef __DXC_VERSION_MAJOR
// warning X3557: loop doesn't seem to do anything, forcing loop to unroll
#pragma warning(disable : 3557)
#endif

RWTexture2D<float4 > _Target : register(u0);

Texture2D<float4 > _Source : register(t0);

RWStructuredBuffer<uint > _SplatCount : register(u2);

RWStructuredBuffer<float4 > _SplatSources : register(u3);

float3 TextureImage_load_0(Texture2D<float4 > this_tex_0, int2 texel_0)
{
    return this_tex_0.Load(int3(texel_0, int(0))).xyz;
}

float luminance_709_0(float3 c_0)
{
    return 0.2125999927520752f * c_0.x + 0.71520000696182251f * c_0.y + 0.07220000028610229f * c_0.z;
}

int2 TextureImage_size_0(Texture2D<float4 > this_tex_1)
{
    uint w_0;
    uint h_0;
    this_tex_1.GetDimensions(w_0, h_0);
    return int2(int(w_0), int(h_0));
}

float splat_weight_0(int2 texel_1, Texture2D<float4 > src_tex_0)
{
    float l_0 = luminance_709_0(TextureImage_load_0(src_tex_0, texel_1));
    if(l_0 <= 0.0f)
    {
        return 0.0f;
    }
    int2 _S1 = TextureImage_size_0(src_tex_0);
    int dy_0 = int(-1);
    float sum_0 = 0.0f;
    for(;;)
    {
        if(dy_0 <= int(1))
        {
        }
        else
        {
            break;
        }
        int dx_0 = int(-1);
        float sum_1 = sum_0;
        for(;;)
        {
            if(dx_0 <= int(1))
            {
            }
            else
            {
                break;
            }
            int2 q_0 = texel_1 + int2(dx_0, dy_0);
            bool _S2;
            if(all(q_0 >= int(0)))
            {
                _S2 = all(q_0 < _S1);
            }
            else
            {
                _S2 = false;
            }
            if(_S2)
            {
                sum_1 = sum_1 + luminance_709_0(TextureImage_load_0(src_tex_0, q_0));
            }
            dx_0 = dx_0 + int(1);
        }
        dy_0 = dy_0 + int(1);
        sum_0 = sum_1;
    }
    return smoothstep(8.0f, 10.0f, log2(l_0)) * smoothstep(0.25f, 0.5f, l_0 / sum_0);
}

int2 target_size_0()
{
    uint w_1;
    uint h_1;
    _Target.GetDimensions(w_1, h_1);
    return int2(int(w_1), int(h_1));
}

[numthreads(8, 8, 1)]
void SplatDetect(uint3 id_0 : SV_DispatchThreadID)
{
    int2 _S3 = int2(id_0.xy);
    if(any(_S3 >= (target_size_0())))
    {
        return;
    }
    float3 _S4 = TextureImage_load_0(_Source, _S3);
    float _S5 = splat_weight_0(_S3, _Source);
    float s_0;
    if(_S5 > 0.0f)
    {
        uint i_0;
        InterlockedAdd(_SplatCount[int(0)], 1U, i_0);
        int _S6 = ((_SplatCapacity));
        if(i_0 < uint(_S6))
        {
            uint _S7 = 2U * i_0;
            _SplatSources[_S7] = float4(float2(_S3), 0.0f, 0.0f);
            _SplatSources[_S7 + 1U] = float4(_S5 * _S4, 0.0f);
            s_0 = _S5;
        }
        else
        {
            s_0 = 0.0f;
        }
    }
    else
    {
        s_0 = _S5;
    }
    _Target[uint2(_S3)] = float4((1.0f - s_0) * _S4, 1.0f);
    return;
}

