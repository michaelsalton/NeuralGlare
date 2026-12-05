#pragma pack_matrix(column_major)
#ifdef SLANG_HLSL_ENABLE_NVAPI
#include "nvHLSLExtns.h"
#endif

#ifndef __DXC_VERSION_MAJOR
// warning X3557: loop doesn't seem to do anything, forcing loop to unroll
#pragma warning(disable : 3557)
#endif

StructuredBuffer<float4 > _SplatRays : register(t9);

StructuredBuffer<float > _GlareParams : register(t6);

float BufferParams_get_0(StructuredBuffer<float > this_buf_0, int index_0)
{
    return this_buf_0.Load(index_0);
}

void softmax_0(float  z_0[int(4)], out float  _S1[int(4)])
{
    float _S2 = max(max(max(z_0[int(0)], z_0[int(1)]), z_0[int(2)]), z_0[int(3)]);
    float  w_0[int(4)];
    float _S3 = exp(z_0[int(0)] - _S2);
    float _S4 = exp(z_0[int(1)] - _S2);
    float _S5 = exp(z_0[int(2)] - _S2);
    float _S6 = exp(z_0[int(3)] - _S2);
    float sum_0 = _S3 + _S4 + _S5 + _S6;
    w_0[int(0)] = _S3 / sum_0;
    w_0[int(1)] = _S4 / sum_0;
    w_0[int(2)] = _S5 / sum_0;
    w_0[int(3)] = _S6 / sum_0;
    _S1 = w_0;
    return;
}

float along_weight_int_0(StructuredBuffer<float > params_buf_0, int profile_0, int family_0, int d_0)
{
    bool _S7;
    if(d_0 < int(0))
    {
        _S7 = true;
    }
    else
    {
        _S7 = d_0 >= int(64);
    }
    if(_S7)
    {
        return 0.0f;
    }
    int _S8 = family_0 * int(3);
    int _S9 = profile_0 + _S8 * int(4);
    float  z_1[int(4)];
    z_1[int(0)] = BufferParams_get_0(params_buf_0, _S9);
    z_1[int(1)] = BufferParams_get_0(params_buf_0, _S9 + int(1));
    z_1[int(2)] = BufferParams_get_0(params_buf_0, _S9 + int(2));
    z_1[int(3)] = BufferParams_get_0(params_buf_0, _S9 + int(3));
    float  _S10[int(4)];
    softmax_0(z_1, _S10);
    int _S11 = (d_0 >> int(0)) & int(3);
    int _S12 = profile_0 + (_S8 + int(1)) * int(4);
    float  z_2[int(4)];
    z_2[int(0)] = BufferParams_get_0(params_buf_0, _S12);
    z_2[int(1)] = BufferParams_get_0(params_buf_0, _S12 + int(1));
    z_2[int(2)] = BufferParams_get_0(params_buf_0, _S12 + int(2));
    z_2[int(3)] = BufferParams_get_0(params_buf_0, _S12 + int(3));
    float  _S13[int(4)];
    softmax_0(z_2, _S13);
    float w_1 = _S10[_S11] * _S13[(d_0 >> int(2)) & int(3)];
    int _S14 = profile_0 + (_S8 + int(2)) * int(4);
    float  z_3[int(4)];
    z_3[int(0)] = BufferParams_get_0(params_buf_0, _S14);
    z_3[int(1)] = BufferParams_get_0(params_buf_0, _S14 + int(1));
    z_3[int(2)] = BufferParams_get_0(params_buf_0, _S14 + int(2));
    z_3[int(3)] = BufferParams_get_0(params_buf_0, _S14 + int(3));
    float  _S15[int(4)];
    softmax_0(z_3, _S15);
    return w_1 * _S15[(d_0 >> int(4)) & int(3)];
}

static const float2  RAY_DIRS_0[int(14)] = { float2(1.0f, 0.0f), float2(0.90096884965896606f, 0.43388372659683228f), float2(0.62348979711532593f, 0.78183150291442871f), float2(0.22252093255519867f, 0.97492790222167969f), float2(-0.22252093255519867f, 0.97492790222167969f), float2(-0.62348979711532593f, 0.78183150291442871f), float2(-0.90096884965896606f, 0.43388372659683228f), float2(-1.0f, 0.0f), float2(-0.90096884965896606f, -0.43388372659683228f), float2(-0.62348979711532593f, -0.78183150291442871f), float2(-0.22252093255519867f, -0.97492790222167969f), float2(0.22252093255519867f, -0.97492790222167969f), float2(0.62348979711532593f, -0.78183150291442871f), float2(0.90096884965896606f, -0.43388372659683228f) };
bool splat_line_covers_0(float2 off_0, int ray_0)
{
    float d_1 = dot(off_0, RAY_DIRS_0[ray_0]);
    bool _S16;
    if(d_1 > -1.0f)
    {
        _S16 = d_1 < 64.0f;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        _S16 = (abs(dot(off_0, float2(- RAY_DIRS_0[ray_0].y, RAY_DIRS_0[ray_0].x)))) < 8.0f;
    }
    else
    {
        _S16 = false;
    }
    return _S16;
}

int splat_d0_0(float2 off_1, int ray_1)
{
    return int(floor(dot(off_1, RAY_DIRS_0[ray_1])));
}

float erf_as_0(float x_0)
{
    float ax_0 = abs(x_0);
    float t_0 = 1.0f / (1.0f + 0.32759109139442444f * ax_0);
    float y_0 = 1.0f - t_0 * (0.25482958555221558f + t_0 * (-0.2844967246055603f + t_0 * (1.42141377925872803f + t_0 * (-1.45315206050872803f + t_0 * 1.06140542030334473f)))) * exp(- ax_0 * ax_0);
    float _S17;
    if(x_0 < 0.0f)
    {
        _S17 = - y_0;
    }
    else
    {
        _S17 = y_0;
    }
    return _S17;
}

float splat_line_at_0(float2 off_2, int ray_2, float  lp_0[int(4)], float w0_0, float w1_0)
{
    float d_2 = dot(off_2, RAY_DIRS_0[ray_2]);
    float k_0 = 0.70710676908493042f / exp(lp_0[int(2)] + lp_0[int(3)] * log(max(d_2, 1.0f) / 16.0f));
    float _S18 = dot(off_2, float2(- RAY_DIRS_0[ray_2].y, RAY_DIRS_0[ray_2].x)) - (lp_0[int(0)] + lp_0[int(1)] * (d_2 / 16.0f));
    return lerp(w0_0, w1_0, d_2 - float(int(floor(d_2)))) * (0.5f * (erf_as_0((_S18 + 0.5f) * k_0) - erf_as_0((_S18 - 0.5f) * k_0)));
}

float splat_line_0(float2 off_3, int ray_3, float  lp_1[int(4)], StructuredBuffer<float > params_buf_1, int profile_1)
{
    if(!splat_line_covers_0(off_3, ray_3))
    {
        return 0.0f;
    }
    int d0_0 = splat_d0_0(off_3, ray_3);
    int _S19 = ray_3 % int(2);
    return splat_line_at_0(off_3, ray_3, lp_1, along_weight_int_0(params_buf_1, profile_1, _S19, d0_0), along_weight_int_0(params_buf_1, profile_1, _S19, d0_0 + int(1)));
}

int splat_profile_offset_0(int offset_0)
{
    return offset_0 + int(201);
}

float3 splat_ray_value_0(int2 q_0, float4  r_0[int(3)], StructuredBuffer<float > params_buf_2, int offset_1)
{
    float  lp_2[int(4)] = { r_0[int(1)].x, r_0[int(1)].y, r_0[int(1)].z, r_0[int(1)].w };
    return splat_line_0(float2(q_0) - r_0[int(0)].xy, int(r_0[int(0)].z), lp_2, params_buf_2, splat_profile_offset_0(offset_1)) * r_0[int(2)].xyz;
}

float4 SplatLine(float4 pos_0 : SV_Position, nointerpolation uint rec_0 : TEXCOORD0) : SV_TARGET
{
    float4  r_1[int(3)];
    r_1[int(0)] = _SplatRays.Load(rec_0 * 3U);
    r_1[int(1)] = _SplatRays.Load(rec_0 * 3U + 1U);
    r_1[int(2)] = _SplatRays.Load(rec_0 * 3U + 2U);
    int2 _S20 = int2(floor(pos_0.xy));
    int _S21 = ((_ParamOffset));
    return float4(splat_ray_value_0(_S20, r_1, _GlareParams, _S21), 0.0f);
}

