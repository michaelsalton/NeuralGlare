// The splats' draw (glare.slang splat_ray_*; GlareChain.RecordSplat): one quad per (source, ray) of
// a family, instanced, added into the family's splat sum. The fragment shader is generated
// (engine_glare.slang SplatLine); the vertex shader here only places each quad from the corners
// SplatRays wrote, in pixels, as clip space.
Shader "Hidden/NeuralGlare/SplatLine"
{
    SubShader
    {
        Pass
        {
            Name "SplatLine"
            ZTest Always
            ZWrite Off
            Cull Off
            Blend One One

            HLSLPROGRAM
            #pragma target 5.0
            #pragma vertex SplatVert
            #pragma fragment SplatLine

            // Declared here, not in the generated HLSL: Unity only binds plain uniforms in $Globals
            int _ParamOffset;         // SpikeMLP's start (SplatLine)
            int _Family;              // 0 even, 1 odd: which run of records this draw reads
            int _SplatFamilyStride;   // records per family run: capacity * rays / 2
            float4 _SplatTargetSize;  // (width, height, 1 / width, 1 / height) of the splat target

            #include "../Generated/glare_SplatLine.hlsl"

            StructuredBuffer<float4> _SplatCorners;   // SplatRays' _SplatCornersOut: 2 per record

            struct SplatVaryings
            {
                float4 pos : SV_Position;
                nointerpolation uint rec : TEXCOORD0;
            };

            // Two triangles (0, 1, 2), (2, 1, 3) over the corners (near, -), (far, -), (near, +),
            // (far, +). Pixel y down to clip y up: row 0 at the top, where the compute passes'
            // texel y = 0 is (D3D, Vulkan, Metal; GL would flip).
            SplatVaryings SplatVert(uint vid : SV_VertexID, uint iid : SV_InstanceID)
            {
                uint corner = vid < 3 ? vid : (vid == 3 ? 2 : (vid == 4 ? 1 : 3));
                uint rec = uint(_Family) * uint(_SplatFamilyStride) + iid;
                float4 pair = _SplatCorners[rec * 2 + corner / 2];
                float2 px = (corner & 1) ? pair.zw : pair.xy;
                SplatVaryings o;
                o.pos = float4(px.x * _SplatTargetSize.z * 2.0 - 1.0,
                               1.0 - px.y * _SplatTargetSize.w * 2.0, 0.5, 1.0);
                o.rec = rec;
                return o;
            }
            ENDHLSL
        }
    }
}
