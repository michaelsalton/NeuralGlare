// URP renderer feature: runs GlareChain on the camera colour before post-processing (Phase 3).
// Add it to the URP Renderer asset and assign the 10 compute shaders (+ 2 optional ray-stack ones,
// + 4 compute shaders and the SplatLine shader for the splats), glare_params.bytes and
// glare_params.json (written by unity_parity.py export). The camera must render HDR (URP asset).
// -ngWeights <file.bytes> -ngLayout <file.json> on the command line replace the assigned weights,
// so one build can time any model that runs on the current kernels.
// -ngInput <file.f32> replaces the camera colour as the glare's input by a fixed HDR frame (raw
// little-endian float32 RGBA, row 0 = texel y = 0, as unity_parity.py write_rgba; its size must be
// the camera's), so the splats can be timed on frames with known sources (export_splat.py).
using System;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace NeuralGlare
{
    public sealed class NeuralGlareFeature : ScriptableRendererFeature
    {
        [SerializeField] GlareShaders shaders = new();
        [SerializeField] TextAsset weights;     // Data/glare_params.bytes
        [SerializeField] TextAsset layout;      // Data/glare_params.json
        [SerializeField] RenderPassEvent passEvent = RenderPassEvent.BeforeRenderingPostProcessing;
        [Tooltip("Pre-exposure k of the rays (GlareChain.PreExposure); a power of two keeps it exact")]
        [SerializeField] float preExposure = GlareChain.DefaultPreExposure;
        [Tooltip("Efficiency step 1c: every ray's last streak pass into a texture array, the cross filter, brightness and family sums in the composite (layouts with brightness and spikeSource input; needs the two stack shaders). -ngRayStack 0|1 overrides")]
        [SerializeField] bool rayStack = true;
        [Tooltip("Analytic ray splats for compact bright sources (decision log 2026-12-04; weights with LineMLP, the ray stack and the 5 splat shaders). -ngSplat 0|1 overrides")]
        [SerializeField] bool splat = true;
        [Tooltip("Splat sources a frame (GlareChain.SplatCapacity); sources past it stay in the streak. -ngSplatCapacity n overrides")]
        [SerializeField] int splatCapacity = GlareChain.DefaultSplatCapacity;

        GlareChain chain;
        GlarePass pass;

        // The weights actually loaded (GlareTimer records it): the assets assigned here, or the files
        // named by -ngWeights / -ngLayout (both or neither).
        public static string WeightsSource { get; private set; }
        // Whether the loaded chain runs the ray-stack path (GlareChain.RayStack; GlareTimer records it).
        public static bool RayStackUsed { get; private set; }
        // Whether the splats run, for how many sources (GlareChain.Splat / SplatCapacity; GlareTimer records them).
        public static bool SplatUsed { get; private set; }
        public static int SplatCapacityUsed { get; private set; }
        // The fixed input frame (-ngInput), or null for the camera colour (GlareTimer records it).
        public static string InputSource { get; private set; }

        public override void Create()
        {
            pass?.Dispose();
            pass = null;
            chain?.Dispose();
            chain = null;
            string weightsPath = GlareTimer.Arg("-ngWeights"), layoutPath = GlareTimer.Arg("-ngLayout");
            if ((weightsPath == null) != (layoutPath == null))
                throw new ArgumentException("NeuralGlareFeature: give -ngWeights and -ngLayout together");
            bool fromFiles = weightsPath != null;
            if (!shaders.Complete || (!fromFiles && (weights == null || layout == null)))
            {
                Debug.LogWarning("NeuralGlareFeature: assign the compute shaders, weights and layout");
                return;
            }
            string layoutName = fromFiles ? layoutPath : layout.name;
            string weightsName = fromFiles ? weightsPath : weights.name;
            GlareLayout l = GlareLayout.Parse(fromFiles ? File.ReadAllText(layoutPath) : layout.text, layoutName);
            float[] w = l.ReadWeights(fromFiles ? File.ReadAllBytes(weightsPath) : weights.bytes, weightsName);
            string stackArg = GlareTimer.Arg("-ngRayStack");
            if (stackArg != null && stackArg != "0" && stackArg != "1")
                throw new ArgumentException($"NeuralGlareFeature: -ngRayStack {stackArg}, expected 0 or 1");
            string splatArg = GlareTimer.Arg("-ngSplat");
            if (splatArg != null && splatArg != "0" && splatArg != "1")
                throw new ArgumentException($"NeuralGlareFeature: -ngSplat {splatArg}, expected 0 or 1");
            string capacityArg = GlareTimer.Arg("-ngSplatCapacity");
            int capacity = capacityArg != null ? int.Parse(capacityArg) : splatCapacity;
            chain = new GlareChain(shaders, l, w, stackArg != null ? stackArg == "1" : rayStack,
                                   splatArg != null ? splatArg == "1" : splat, capacity)
                { PreExposure = preExposure };
            WeightsSource = weightsName;
            RayStackUsed = chain.RayStack;
            SplatUsed = chain.Splat;
            SplatCapacityUsed = chain.SplatCapacity;
            InputSource = GlareTimer.Arg("-ngInput");
            Debug.Log($"NeuralGlareFeature: weights {weightsName}, ray stack {chain.RayStack}, splat {chain.Splat}"
                      + (chain.Splat ? $" (capacity {chain.SplatCapacity})" : "")
                      + (InputSource != null ? $", input {InputSource}" : ""));
            pass = new GlarePass(chain, InputSource) { renderPassEvent = passEvent };
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            if (chain != null && renderingData.cameraData.cameraType == CameraType.Game)
                renderer.EnqueuePass(pass);
        }

        protected override void Dispose(bool disposing)
        {
            pass?.Dispose();
            chain?.Dispose();
            chain = null;
        }
    }

    sealed class GlarePass : ScriptableRenderPass
    {
        class PassData
        {
            public GlareChain chain;
            public TextureHandle color;
            public Texture2D input;
        }

        readonly GlareChain chain;
        readonly string inputPath;      // -ngInput, or null
        Texture2D input;                // loaded at the first frame, at the camera's size

        public GlarePass(GlareChain chain, string inputPath = null)
        {
            this.chain = chain;
            this.inputPath = inputPath;
            requiresIntermediateTexture = true;     // read the camera colour, never the back buffer
        }

        public void Dispose()
        {
            if (input != null)
                CoreUtils.Destroy(input);
            input = null;
        }

        // The fixed input frame at width x height: float32, linear, point-sampled, uploaded as is.
        Texture2D LoadInput(int width, int height)
        {
            byte[] bytes = File.ReadAllBytes(inputPath);
            int expected = width * height * 4 * sizeof(float);
            if (bytes.Length != expected)
                throw new InvalidDataException($"-ngInput {inputPath}: {bytes.Length} bytes, the camera's {width}x{height} RGBA float32 is {expected}");
            var tex = new Texture2D(width, height, TextureFormat.RGBAFloat, mipChain: false, linear: true)
            {
                name = "NeuralGlare.input",
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp,
                hideFlags = HideFlags.HideAndDontSave,
            };
            tex.SetPixelData(bytes, 0);
            tex.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            return tex;
        }

        public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
        {
            var resources = frameData.Get<UniversalResourceData>();
            if (resources.isActiveTargetBackBuffer)
                return;
            TextureHandle color = resources.activeColorTexture;
            TextureDesc desc = renderGraph.GetTextureDesc(color);
            chain.Resize(desc.width, desc.height);
            if (inputPath != null && (input == null || input.width != desc.width || input.height != desc.height))
            {
                Dispose();
                input = LoadInput(desc.width, desc.height);
            }

            // An unsafe pass: GlareChain records its dispatches into one native CommandBuffer on its
            // own persistent targets, so RenderGraph only needs to see the camera colour.
            using IUnsafeRenderGraphBuilder builder =
                renderGraph.AddUnsafePass<PassData>("NeuralGlare", out PassData data);
            data.chain = chain;
            data.color = color;
            data.input = input;
            builder.UseTexture(color, AccessFlags.ReadWrite);
            builder.AllowPassCulling(false);
            builder.SetRenderFunc((PassData d, UnsafeGraphContext ctx) =>
            {
                CommandBuffer cmd = CommandBufferHelpers.GetNativeCommandBuffer(ctx.cmd);
                if (d.input != null)
                    d.chain.Record(cmd, d.input);   // the fixed frame (-ngInput) in place of the camera's
                else
                    d.chain.Record(cmd, d.color);
                cmd.Blit(d.chain.Output, d.color);   // back into the camera colour, outside the timed scopes
            });
        }
    }
}
