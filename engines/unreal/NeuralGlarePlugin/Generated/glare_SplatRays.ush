#pragma pack_matrix(column_major)
#ifdef SLANG_HLSL_ENABLE_NVAPI
#include "nvHLSLExtns.h"
#endif

#ifndef __DXC_VERSION_MAJOR
// warning X3557: loop doesn't seem to do anything, forcing loop to unroll
#pragma warning(disable : 3557)
#endif

RWStructuredBuffer<uint > _SplatCount : register(u2);

Texture2D<float4 > _Source : register(t0);

StructuredBuffer<float > _GlareParams : register(t6);

RWStructuredBuffer<float4 > _SplatSources : register(u3);

RWStructuredBuffer<float4 > _SplatRaysOut : register(u5);

RWStructuredBuffer<float4 > _SplatCornersOut : register(u6);

float BufferParams_get_0(StructuredBuffer<float > this_buf_0, int index_0)
{
    return this_buf_0.Load(index_0);
}

void dense_0(StructuredBuffer<float > params_buf_0, int offset_0, float  x_0[int(8)], out float  _S1[int(1)])
{
    float  y_0[int(1)];
    y_0[int(0)] = BufferParams_get_0(params_buf_0, offset_0 + int(8)) + BufferParams_get_0(params_buf_0, offset_0) * x_0[int(0)] + BufferParams_get_0(params_buf_0, offset_0 + int(1)) * x_0[int(1)] + BufferParams_get_0(params_buf_0, offset_0 + int(2)) * x_0[int(2)] + BufferParams_get_0(params_buf_0, offset_0 + int(3)) * x_0[int(3)] + BufferParams_get_0(params_buf_0, offset_0 + int(4)) * x_0[int(4)] + BufferParams_get_0(params_buf_0, offset_0 + int(5)) * x_0[int(5)] + BufferParams_get_0(params_buf_0, offset_0 + int(6)) * x_0[int(6)] + BufferParams_get_0(params_buf_0, offset_0 + int(7)) * x_0[int(7)];
    _S1 = y_0;
    return;
}

void dense_1(StructuredBuffer<float > params_buf_1, int offset_1, float  x_1[int(3)], out float  _S2[int(8)])
{
    int _S3 = offset_1 + int(24);
    float  y_1[int(8)];
    y_1[int(0)] = BufferParams_get_0(params_buf_1, _S3) + BufferParams_get_0(params_buf_1, offset_1) * x_1[int(0)] + BufferParams_get_0(params_buf_1, offset_1 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, offset_1 + int(2)) * x_1[int(2)];
    int _S4 = offset_1 + int(3);
    y_1[int(1)] = BufferParams_get_0(params_buf_1, _S3 + int(1)) + BufferParams_get_0(params_buf_1, _S4) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S4 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S4 + int(2)) * x_1[int(2)];
    int _S5 = offset_1 + int(6);
    y_1[int(2)] = BufferParams_get_0(params_buf_1, _S3 + int(2)) + BufferParams_get_0(params_buf_1, _S5) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S5 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S5 + int(2)) * x_1[int(2)];
    int _S6 = offset_1 + int(9);
    y_1[int(3)] = BufferParams_get_0(params_buf_1, _S3 + int(3)) + BufferParams_get_0(params_buf_1, _S6) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S6 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S6 + int(2)) * x_1[int(2)];
    int _S7 = offset_1 + int(12);
    y_1[int(4)] = BufferParams_get_0(params_buf_1, _S3 + int(4)) + BufferParams_get_0(params_buf_1, _S7) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S7 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S7 + int(2)) * x_1[int(2)];
    int _S8 = offset_1 + int(15);
    y_1[int(5)] = BufferParams_get_0(params_buf_1, _S3 + int(5)) + BufferParams_get_0(params_buf_1, _S8) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S8 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S8 + int(2)) * x_1[int(2)];
    int _S9 = offset_1 + int(18);
    y_1[int(6)] = BufferParams_get_0(params_buf_1, _S3 + int(6)) + BufferParams_get_0(params_buf_1, _S9) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S9 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S9 + int(2)) * x_1[int(2)];
    int _S10 = offset_1 + int(21);
    y_1[int(7)] = BufferParams_get_0(params_buf_1, _S3 + int(7)) + BufferParams_get_0(params_buf_1, _S10) * x_1[int(0)] + BufferParams_get_0(params_buf_1, _S10 + int(1)) * x_1[int(1)] + BufferParams_get_0(params_buf_1, _S10 + int(2)) * x_1[int(2)];
    _S2 = y_1;
    return;
}

float leaky_relu_0(float x_2)
{
    float _S11;
    if(x_2 > 0.0f)
    {
        _S11 = x_2;
    }
    else
    {
        _S11 = 0.00999999977648258f * x_2;
    }
    return _S11;
}

void MLP_eval_0(StructuredBuffer<float > params_buf_2, int offset_2, float  x_3[int(3)], out float  _S12[int(1)])
{
    float  _S13[int(8)];
    dense_1(params_buf_2, offset_2, x_3, _S13);
    float  h_0[int(8)] = _S13;
    h_0[int(0)] = leaky_relu_0(h_0[int(0)]);
    h_0[int(1)] = leaky_relu_0(h_0[int(1)]);
    h_0[int(2)] = leaky_relu_0(h_0[int(2)]);
    h_0[int(3)] = leaky_relu_0(h_0[int(3)]);
    h_0[int(4)] = leaky_relu_0(h_0[int(4)]);
    h_0[int(5)] = leaky_relu_0(h_0[int(5)]);
    h_0[int(6)] = leaky_relu_0(h_0[int(6)]);
    h_0[int(7)] = leaky_relu_0(h_0[int(7)]);
    float  _S14[int(1)];
    dense_0(params_buf_2, offset_2 + int(24) + int(8), h_0, _S14);
    _S12 = _S14;
    return;
}

static const float2  RAY_DIRS_0[int(14)] = { float2(1.0f, 0.0f), float2(0.90096884965896606f, 0.43388372659683228f), float2(0.62348979711532593f, 0.78183150291442871f), float2(0.22252093255519867f, 0.97492790222167969f), float2(-0.22252093255519867f, 0.97492790222167969f), float2(-0.62348979711532593f, 0.78183150291442871f), float2(-0.90096884965896606f, 0.43388372659683228f), float2(-1.0f, 0.0f), float2(-0.90096884965896606f, -0.43388372659683228f), float2(-0.62348979711532593f, -0.78183150291442871f), float2(-0.22252093255519867f, -0.97492790222167969f), float2(0.22252093255519867f, -0.97492790222167969f), float2(0.62348979711532593f, -0.78183150291442871f), float2(0.90096884965896606f, -0.43388372659683228f) };
float bright_logit_0(float2 v_0, StructuredBuffer<float > params_buf_3, int offset_3, int ray_0)
{
    float _S15 = dot(RAY_DIRS_0[ray_0], v_0);
    float _S16 = dot(float2(- RAY_DIRS_0[ray_0].y, RAY_DIRS_0[ray_0].x), v_0);
    float _S17;
    if((ray_0 % int(2)) == int(0))
    {
        _S17 = 1.0f;
    }
    else
    {
        _S17 = -1.0f;
    }
    float  x_4[int(3)] = { _S15, _S16, _S17 };
    float  _S18[int(1)];
    MLP_eval_0(params_buf_3, offset_3, x_4, _S18);
    return _S18[int(0)];
}

float bright_norm_0(float2 v_1, StructuredBuffer<float > params_buf_4, int offset_4, int family_0)
{
    return exp(bright_logit_0(v_1, params_buf_4, offset_4, family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(2) + family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(4) + family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(6) + family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(8) + family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(10) + family_0)) + exp(bright_logit_0(v_1, params_buf_4, offset_4, int(12) + family_0));
}

void dense_2(StructuredBuffer<float > params_buf_5, int offset_5, float  x_5[int(8)], out float  _S19[int(4)])
{
    int _S20 = offset_5 + int(32);
    float  y_2[int(4)];
    y_2[int(0)] = BufferParams_get_0(params_buf_5, _S20) + BufferParams_get_0(params_buf_5, offset_5) * x_5[int(0)] + BufferParams_get_0(params_buf_5, offset_5 + int(1)) * x_5[int(1)] + BufferParams_get_0(params_buf_5, offset_5 + int(2)) * x_5[int(2)] + BufferParams_get_0(params_buf_5, offset_5 + int(3)) * x_5[int(3)] + BufferParams_get_0(params_buf_5, offset_5 + int(4)) * x_5[int(4)] + BufferParams_get_0(params_buf_5, offset_5 + int(5)) * x_5[int(5)] + BufferParams_get_0(params_buf_5, offset_5 + int(6)) * x_5[int(6)] + BufferParams_get_0(params_buf_5, offset_5 + int(7)) * x_5[int(7)];
    int _S21 = offset_5 + int(8);
    y_2[int(1)] = BufferParams_get_0(params_buf_5, _S20 + int(1)) + BufferParams_get_0(params_buf_5, _S21) * x_5[int(0)] + BufferParams_get_0(params_buf_5, _S21 + int(1)) * x_5[int(1)] + BufferParams_get_0(params_buf_5, _S21 + int(2)) * x_5[int(2)] + BufferParams_get_0(params_buf_5, _S21 + int(3)) * x_5[int(3)] + BufferParams_get_0(params_buf_5, _S21 + int(4)) * x_5[int(4)] + BufferParams_get_0(params_buf_5, _S21 + int(5)) * x_5[int(5)] + BufferParams_get_0(params_buf_5, _S21 + int(6)) * x_5[int(6)] + BufferParams_get_0(params_buf_5, _S21 + int(7)) * x_5[int(7)];
    int _S22 = offset_5 + int(16);
    y_2[int(2)] = BufferParams_get_0(params_buf_5, _S20 + int(2)) + BufferParams_get_0(params_buf_5, _S22) * x_5[int(0)] + BufferParams_get_0(params_buf_5, _S22 + int(1)) * x_5[int(1)] + BufferParams_get_0(params_buf_5, _S22 + int(2)) * x_5[int(2)] + BufferParams_get_0(params_buf_5, _S22 + int(3)) * x_5[int(3)] + BufferParams_get_0(params_buf_5, _S22 + int(4)) * x_5[int(4)] + BufferParams_get_0(params_buf_5, _S22 + int(5)) * x_5[int(5)] + BufferParams_get_0(params_buf_5, _S22 + int(6)) * x_5[int(6)] + BufferParams_get_0(params_buf_5, _S22 + int(7)) * x_5[int(7)];
    int _S23 = offset_5 + int(24);
    y_2[int(3)] = BufferParams_get_0(params_buf_5, _S20 + int(3)) + BufferParams_get_0(params_buf_5, _S23) * x_5[int(0)] + BufferParams_get_0(params_buf_5, _S23 + int(1)) * x_5[int(1)] + BufferParams_get_0(params_buf_5, _S23 + int(2)) * x_5[int(2)] + BufferParams_get_0(params_buf_5, _S23 + int(3)) * x_5[int(3)] + BufferParams_get_0(params_buf_5, _S23 + int(4)) * x_5[int(4)] + BufferParams_get_0(params_buf_5, _S23 + int(5)) * x_5[int(5)] + BufferParams_get_0(params_buf_5, _S23 + int(6)) * x_5[int(6)] + BufferParams_get_0(params_buf_5, _S23 + int(7)) * x_5[int(7)];
    _S19 = y_2;
    return;
}

void MLP_eval_1(StructuredBuffer<float > params_buf_6, int offset_6, float  x_6[int(3)], out float  _S24[int(4)])
{
    float  _S25[int(8)];
    dense_1(params_buf_6, offset_6, x_6, _S25);
    float  h_1[int(8)] = _S25;
    h_1[int(0)] = leaky_relu_0(h_1[int(0)]);
    h_1[int(1)] = leaky_relu_0(h_1[int(1)]);
    h_1[int(2)] = leaky_relu_0(h_1[int(2)]);
    h_1[int(3)] = leaky_relu_0(h_1[int(3)]);
    h_1[int(4)] = leaky_relu_0(h_1[int(4)]);
    h_1[int(5)] = leaky_relu_0(h_1[int(5)]);
    h_1[int(6)] = leaky_relu_0(h_1[int(6)]);
    h_1[int(7)] = leaky_relu_0(h_1[int(7)]);
    float  _S26[int(4)];
    dense_2(params_buf_6, offset_6 + int(24) + int(8), h_1, _S26);
    _S24 = _S26;
    return;
}

float bright_gain_0(float2 v_2, StructuredBuffer<float > params_buf_7, int offset_7, int ray_1)
{
    return 7.0f * exp(bright_logit_0(v_2, params_buf_7, offset_7, ray_1)) / bright_norm_0(v_2, params_buf_7, offset_7, ray_1 % int(2));
}

void line_params_0(float2 v_3, StructuredBuffer<float > params_buf_8, int offset_8, int ray_2, out float  _S27[int(4)])
{
    float _S28 = dot(RAY_DIRS_0[ray_2], v_3);
    float _S29 = dot(float2(- RAY_DIRS_0[ray_2].y, RAY_DIRS_0[ray_2].x), v_3);
    float _S30;
    if((ray_2 % int(2)) == int(0))
    {
        _S30 = 1.0f;
    }
    else
    {
        _S30 = -1.0f;
    }
    float  x_7[int(3)] = { _S28, _S29, _S30 };
    float  _S31[int(4)];
    MLP_eval_1(params_buf_8, offset_8, x_7, _S31);
    _S27 = _S31;
    return;
}

float2 texel_uv_0(int2 texel_0, int2 size_0)
{
    return (float2(texel_0) + 0.5f) / float2(size_0);
}

float2 field_offset_0(float2 uv_0, int2 size_1)
{
    float2 _S32 = float2(size_1);
    return (uv_0 - 0.5f) * _S32 / length(0.5f * _S32);
}

int splat_bright_offset_0(int offset_9)
{
    return offset_9 + int(201) + int(24) + int(59);
}

int splat_line_offset_0(int offset_10)
{
    return splat_bright_offset_0(offset_10) + int(41);
}

void splat_ray_record_0(int2 p_0, float3 light_0, int2 size_2, StructuredBuffer<float > params_buf_9, int offset_11, int ray_3, out float4  _S33[int(3)])
{
    float2 v_4 = field_offset_0(texel_uv_0(p_0, size_2), size_2);
    float  _S34[int(4)];
    line_params_0(v_4, params_buf_9, splat_line_offset_0(offset_11), ray_3, _S34);
    float4 _S35 = float4(_S34[int(0)], _S34[int(1)], _S34[int(2)], _S34[int(3)]);
    float4 _S36 = float4(bright_gain_0(v_4, params_buf_9, splat_bright_offset_0(offset_11), ray_3) / 7.0f * light_0, 0.0f);
    _S33[int(0)] = float4(float2(p_0), float(ray_3), 0.0f);
    _S33[int(1)] = _S35;
    _S33[int(2)] = _S36;
    return;
}

int2 TextureImage_size_0(Texture2D<float4 > this_tex_0)
{
    uint w_0;
    uint h_2;
    this_tex_0.GetDimensions(w_0, h_2);
    return int2(int(w_0), int(h_2));
}

void splat_ray_corners_0(int2 p_1, int ray_4, out float2  _S37[int(4)])
{
    float2 c_0 = float2(p_1) + 0.5f;
    float2 _S38 = c_0 + -2.0f * RAY_DIRS_0[ray_4];
    float2 _S39 = 9.0f * float2(- RAY_DIRS_0[ray_4].y, RAY_DIRS_0[ray_4].x);
    float2 _S40 = c_0 + 65.0f * RAY_DIRS_0[ray_4];
    float2 _S41 = _S40 - _S39;
    float2 _S42 = _S38 + _S39;
    float2 _S43 = _S40 + _S39;
    _S37[int(0)] = _S38 - _S39;
    _S37[int(1)] = _S41;
    _S37[int(2)] = _S42;
    _S37[int(3)] = _S43;
    return;
}

[numthreads(64, 1, 1)]
void SplatRays(uint3 id_0 : SV_DispatchThreadID)
{
    int _S44 = ((_SplatCapacity));
    uint cap_0 = uint(_S44);
    uint i_0 = id_0.x / 14U;
    int ray_5 = int(id_0.x % 14U);
    if(i_0 >= (min(_SplatCount[int(0)], cap_0)))
    {
        return;
    }
    uint _S45 = 2U * i_0;
    int2 _S46 = int2(_SplatSources[_S45].xy);
    float3 _S47 = _SplatSources[_S45 + 1U].xyz;
    int2 _S48 = TextureImage_size_0(_Source);
    int _S49 = ((_ParamOffset));
    float4  _S50[int(3)];
    splat_ray_record_0(_S46, _S47, _S48, _GlareParams, _S49, ray_5, _S50);
    float4  _S51[int(3)] = _S50;
    uint rec_0 = uint(ray_5 % int(2)) * cap_0 * 7U + i_0 * 7U + uint(ray_5 / int(2));
    uint _S52 = rec_0 * 3U;
    _SplatRaysOut[_S52] = _S51[int(0)];
    _SplatRaysOut[_S52 + 1U] = _S51[int(1)];
    _SplatRaysOut[_S52 + 2U] = _S51[int(2)];
    float2  _S53[int(4)];
    splat_ray_corners_0(_S46, ray_5, _S53);
    uint _S54 = 2U * rec_0;
    _SplatCornersOut[_S54] = float4(_S53[int(0)], _S53[int(1)]);
    _SplatCornersOut[_S54 + 1U] = float4(_S53[int(2)], _S53[int(3)]);
    return;
}

