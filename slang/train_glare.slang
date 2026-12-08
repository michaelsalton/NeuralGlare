// slangpy entry points for glare.slang. Training side only.

import slangpy;
import pyramid;
import mlp;
import glare;

// An (H, W, 3) float tensor, as torch stores an RGB image.
struct TensorImage : IImage
{
    Tensor<float, 3> tensor;

    int2 size() { return int2(tensor.shape[1], tensor.shape[0]); }
    [Differentiable] float3 load(int2 texel)
    {
        return float3(no_diff tensor.load(texel.y, texel.x, 0), no_diff tensor.load(texel.y, texel.x, 1),
                      no_diff tensor.load(texel.y, texel.x, 2));
    }
    [Differentiable] float3 bilinear(no_diff float2 p) { return bilinear_from_loads(this, p); }
    [Differentiable] float3 bilinear_zero(no_diff float2 p) { return bilinear_zero_from_loads(this, p); }
}

struct DiffTensorImage : IImage
{
    DiffTensor<float, 3> tensor;
    int2 size() { return int2(tensor.shape[1], tensor.shape[0]); }
    [Differentiable]
    float3 load(int2 texel)
    {
        return float3(tensor.load(texel.y, texel.x, 0), tensor.load(texel.y, texel.x, 1),
                      tensor.load(texel.y, texel.x, 2));
    }
    [Differentiable] float3 bilinear(no_diff float2 p) { return bilinear_from_loads(this, p); }
    [Differentiable] float3 bilinear_zero(no_diff float2 p) { return bilinear_zero_from_loads(this, p); }
}

// An image array (pyramid.slang IImageArray): an (N, H, W, 3) tensor whose slice k is image k,
// e.g. ray k's last streak pass (the ray stack, efficiency step 1c). Taps from four loads, as
// DiffTensorImage.
struct DiffTensorStack : IImageArray
{
    DiffTensor<float, 4> tensor;
    int2 size() { return int2(tensor.shape[2], tensor.shape[1]); }
    [Differentiable]
    float3 load(int ray, int2 texel)
    {
        // The array form indexes in shape order (ray, y, x, channel); slangpy's vector form is
        // the reverse (x first), so it isn't used here.
        int r[4] = { ray, texel.y, texel.x, 0 };
        int g[4] = { ray, texel.y, texel.x, 1 };
        int b[4] = { ray, texel.y, texel.x, 2 };
        return float3(tensor.load(r), tensor.load(g), tensor.load(b));
    }
    [Differentiable]
    float3 bilinear(int ray, no_diff float2 p)
    {
        ImageSlice<DiffTensorStack> slice = { this, ray };
        return bilinear_from_loads(slice, p);
    }
    [Differentiable]
    float3 bilinear_zero(int ray, no_diff float2 p)
    {
        ImageSlice<DiffTensorStack> slice = { this, ray };
        return bilinear_zero_from_loads(slice, p);
    }
}

struct TensorParams : IParams
{
    DiffTensor<float, 1> tensor;

    [Differentiable]
    float get(int index) { return tensor.load(index); }
}

// The downsample chain on torch-layout (H, W, 3) tensors, so the whole pyramid runs in Slang
// (train_pyramid.slang's Tensor<float3, 2> doesn't accept torch tensors). Logic: pyramid.slang.
float3 prefilter_pass(int2 texel, int2 out_size, Tensor<float, 3> src)
{
    TensorImage img = { src };
    return prefilter(texel, out_size, img);
}

float3 blur_h_pass(int2 texel, int2 out_size, Tensor<float, 3> src)
{
    TensorImage img = { src };
    return blur_h(texel, out_size, img);
}

float3 blur_v_pass(int2 texel, int2 out_size, Tensor<float, 3> src)
{
    TensorImage img = { src };
    return blur_v(texel, out_size, img);
}

// Teacher forcing (step 3): low is a fixed input, so no gradient flows into it.
[Differentiable]
float3 upsample_pass(int2 texel, int2 out_size, Tensor<float, 3> mip, Tensor<float, 3> low,
                     DiffTensor<float, 1> params)
{
    TensorImage m = { mip };
    TensorImage l = { low };
    TensorParams p = { params };
    return upsample(texel, out_size, m, l, p, 0);
}

// End to end (step 4): low is the output of the level below, so the loss on the final image
// flows back through it. offset selects this level's network in the shared parameter buffer.
[Differentiable]
float3 upsample_chain_pass(int2 texel, int2 out_size, Tensor<float, 3> mip,
                           DiffTensor<float, 3> low, DiffTensor<float, 1> params, int offset)
{
    TensorImage m = { mip };
    DiffTensorImage l = { low };
    TensorParams p = { params };
    return upsample(texel, out_size, m, l, p, offset);
}

// The full-resolution level with the factorised core (glare.slang upsample_core; decision log
// 2026-12-05, factorised core row): as upsample_chain_pass, with CoreMLP's parameters in their own
// buffer `core` (from 0), which carries the gradient.
[Differentiable]
float3 upsample_core_chain_pass(int2 texel, int2 out_size, Tensor<float, 3> mip,
                                DiffTensor<float, 3> low, DiffTensor<float, 1> params, int offset,
                                DiffTensor<float, 1> core)
{
    TensorImage m = { mip };
    DiffTensorImage l = { low };
    TensorParams p = { params };
    TensorParams q = { core };
    return upsample_core(texel, out_size, m, l, p, offset, q, 0);
}

// One channel's weight of one tap with the factorised core, at screen positions uv of a frame of
// this size: the level's network in `level` (no gradient), CoreMLP's in `core` (gradient).
[Differentiable]
float core_tap_weight(float2 uv, int2 size, Tensor<float, 1> level, DiffTensor<float, 1> core,
                      int channel, int tap)
{
    FixedParams p = { level };
    TensorParams q = { core };
    float3 w[TAPS] = weights_core(uv, size, p, 0, q, 0);
    return w[tap][channel];
}

// CoreMLP's (inputs, hidden, outputs, PARAM_COUNT).
int4 core_mlp_sizes()
{
    return int4(CoreMLP.IN_SIZE, CoreMLP.HIDDEN_SIZE, CoreMLP.OUT_SIZE, CoreMLP.PARAM_COUNT);
}

// LevelMLP's (inputs, hidden, outputs, PARAM_COUNT): how Python sizes and offsets the shared
// parameter buffer, so glare.slang stays the one source of truth for the network shape.
int4 level_mlp_sizes()
{
    return int4(LevelMLP.IN_SIZE, LevelMLP.HIDDEN_SIZE, LevelMLP.OUT_SIZE, LevelMLP.PARAM_COUNT);
}

// One channel's (0 R, 1 G, 2 B) tap weights at screen positions uv, in upsample()'s order:
// mip(x), mip(x + o), mip(x - o), up(low)(x); the own-mip taps after them are read by tap_weight
// (a float4 can't hold six). size is unused (the weights see uv only); it stays so the Python
// callers don't change.
[Differentiable]
float4 filter_weights(float2 uv, int2 size, DiffTensor<float, 1> params, int channel)
{
    TensorParams p = { params };
    float3 w[TAPS] = weights(uv, p, 0);
    return float4(w[0][channel], w[1][channel], w[2][channel], w[3][channel]);
}

// One channel's weight of any tap, in upsample()'s order: 4 the own-mip tent (decision log
// 2026-11-13), 5 the own-mip 5x5 binomial (2026-11-16). Differentiable, for the core width
// oracle's fit of the full-resolution level to target tap weights (decision log 2026-12-05).
[Differentiable]
float tap_weight(float2 uv, DiffTensor<float, 1> params, int channel, int tap)
{
    TensorParams p = { params };
    float3 w[TAPS] = weights(uv, p, 0);
    return w[tap][channel];
}


// Spikes (glare.slang). One pass of one ray: src is S_stage (mip 0 for stage 0), a DiffTensor
// so the loss reaches the earlier passes' profile logits through it. scale: the pre-exposure factor
// of this pass (glare.slang streak; 1 for no pre-exposure).
[Differentiable]
float3 streak_pass(int2 texel, DiffTensor<float, 3> src, DiffTensor<float, 1> params, int profile,
                   int ray, int stage, float scale)
{
    DiffTensorImage s = { src };
    TensorParams p = { params };
    return streak(texel, s, p, profile, ray, stage, scale);
}

// streak_pass on an image whose texels are 1 / texel_step output pixels wide (glare.slang
// streak_at_scale; efficiency step 2c, the splat's residual rays at a lower resolution).
[Differentiable]
float3 streak_at_scale_pass(int2 texel, DiffTensor<float, 3> src, DiffTensor<float, 1> params,
                            int profile, int ray, int stage, float scale, float texel_step)
{
    DiffTensorImage s = { src };
    TensorParams p = { params };
    return streak_at_scale(texel, s, p, profile, ray, stage, scale, texel_step);
}

// A ray's last pass, added to its family's sum so far.
[Differentiable]
float3 streak_accumulate_pass(int2 texel, DiffTensor<float, 3> src, DiffTensor<float, 3> acc,
                              DiffTensor<float, 1> params, int profile, int ray, int stage,
                              float scale)
{
    DiffTensorImage s = { src };
    DiffTensorImage a = { acc };
    TensorParams p = { params };
    return streak_accumulate(texel, s, a, p, profile, ray, stage, scale);
}

// The final frame: the full-resolution output mixed with the two families' rays.
[Differentiable]
float3 spike_pass(int2 texel, int2 out_size, DiffTensor<float, 3> base, DiffTensor<float, 3> even,
                  DiffTensor<float, 3> odd, DiffTensor<float, 1> params, int offset)
{
    DiffTensorImage b = { base };
    DiffTensorImage e = { even };
    DiffTensorImage o = { odd };
    TensorParams p = { params };
    return spike_composite(texel, out_size, b, e, o, p, offset);
}

// SpikeMLP's (inputs, hidden, outputs, PARAM_COUNT) and the streaks' (RAYS, PASSES, STREAK_TAPS,
// PROFILE_COUNT): how Python sizes the spike section of
// the parameter buffer, which follows the levels: [levels x LevelMLP][SpikeMLP][profile logits].
int4 spike_mlp_sizes()
{
    return int4(SpikeMLP.IN_SIZE, SpikeMLP.HIDDEN_SIZE, SpikeMLP.OUT_SIZE, SpikeMLP.PARAM_COUNT);
}

int4 spike_sizes()
{
    return int4(RAYS, PASSES, STREAK_TAPS, PROFILE_COUNT);
}

// One channel's spike mix weights at screen positions uv: (pyramid, even rays, odd rays).
[Differentiable]
float3 spike_mix(float2 uv, DiffTensor<float, 1> params, int offset, int channel)
{
    TensorParams p = { params };
    float3 w[MIX] = spike_weights(uv, p, offset);
    return float3(w[0][channel], w[1][channel], w[2][channel]);
}

// The per-ray cross filter (glare.slang ray_cross_accumulate): a ray's last-pass output filtered
// across the ray, added to its family's sum. offset: where RayMLP starts in params.
[Differentiable]
float3 ray_cross_accumulate_pass(int2 texel, int2 out_size, DiffTensor<float, 3> src,
                                 DiffTensor<float, 3> acc, DiffTensor<float, 1> params, int offset,
                                 int ray, float scale)
{
    DiffTensorImage s = { src };
    DiffTensorImage a = { acc };
    TensorParams p = { params };
    return ray_cross_accumulate(texel, out_size, s, a, p, offset, ray, scale);
}

// The cross filter's tap weights (-1, 0, +1 px along n_k) for ray `ray` at field vectors v
// (field_offset): the pre-fit regresses through it, and the views save it.
[Differentiable]
float3 cross_mix(float2 v, DiffTensor<float, 1> params, int offset, int ray)
{
    TensorParams p = { params };
    float a[CROSS_TAPS] = cross_weights(v, p, offset, ray);
    return float3(a[0], a[1], a[2]);
}

// RayMLP's (inputs, hidden, outputs, PARAM_COUNT): the cross section of the parameter buffer,
// after the spike section: [levels x LevelMLP][SpikeMLP][profile logits][RayMLP].
int4 ray_mlp_sizes()
{
    return int4(RayMLP.IN_SIZE, RayMLP.HIDDEN_SIZE, RayMLP.OUT_SIZE, RayMLP.PARAM_COUNT);
}

// Per-ray brightness (glare.slang ray_bright_accumulate, decision log 2026-11-19): the cross-filtered
// ray times e^{z_k}, added to its family's sum. offset: RayMLP's start (BrightMLP follows it).
[Differentiable]
float3 ray_bright_accumulate_pass(int2 texel, int2 out_size, DiffTensor<float, 3> src,
                                  DiffTensor<float, 3> acc, DiffTensor<float, 1> params, int offset,
                                  int ray, float scale)
{
    DiffTensorImage s = { src };
    DiffTensorImage a = { acc };
    TensorParams p = { params };
    return ray_bright_accumulate(texel, out_size, s, a, p, offset, ray, scale);
}

// The final frame with per-ray brightness: each family divided by its normaliser, not by 7.
// offset: SpikeMLP's start, as spike_pass.
[Differentiable]
float3 spike_bright_pass(int2 texel, int2 out_size, DiffTensor<float, 3> base,
                         DiffTensor<float, 3> even, DiffTensor<float, 3> odd,
                         DiffTensor<float, 1> params, int offset)
{
    DiffTensorImage b = { base };
    DiffTensorImage e = { even };
    DiffTensorImage o = { odd };
    TensorParams p = { params };
    return spike_composite_bright(texel, out_size, b, e, o, p, offset);
}

// The final frame from the ray stack (glare.slang spike_composite_stack, efficiency step 1c): rays
// holds every ray's last streak pass (RAYS, H, W, 3); the cross filter, brightness and family sums
// happen here. scale: 1 / pre-exposure. offset: SpikeMLP's start, as spike_bright_pass.
[Differentiable]
float3 spike_stack_pass(int2 texel, int2 out_size, DiffTensor<float, 3> base,
                        DiffTensor<float, 4> rays, DiffTensor<float, 1> params, int offset,
                        float scale)
{
    DiffTensorImage b = { base };
    DiffTensorStack r = { rays };
    TensorParams p = { params };
    return spike_composite_stack(texel, out_size, b, r, p, offset, scale);
}

// Ray `ray`'s gain g_k = 7 e^{z_k} / Z at field vectors v (field_offset): the pre-fit regresses
// through it, and the views save it. offset: BrightMLP's start.
[Differentiable]
float ray_gain(float2 v, DiffTensor<float, 1> params, int offset, int ray)
{
    TensorParams p = { params };
    return bright_gain(v, p, offset, ray);
}

// BrightMLP's (inputs, hidden, outputs, PARAM_COUNT): after RayMLP,
// [levels x LevelMLP][SpikeMLP][profile logits][RayMLP][BrightMLP].
int4 bright_mlp_sizes()
{
    return int4(BrightMLP.IN_SIZE, BrightMLP.HIDDEN_SIZE, BrightMLP.OUT_SIZE, BrightMLP.PARAM_COUNT);
}

// ------------------------------------------------------------------- analytic ray splats
// (glare.slang splat_line, decision log 2026-11-30.) Training evaluates splat_line elementwise,
// one thread per (source, pixel offset) of one ray with its own copy of the line's parameters,
// and torch places the values in the frame (train_splat.py): a gather over sources per texel
// needs a loop whose reverse mode serialises on the shared parameters (160 s for one source).
// The engines draw the same splat_line as quads.

// Parameters read without gradient: the streak's profile logits, which the splat only reads.
struct FixedParams : IParams
{
    Tensor<float, 1> tensor;

    [Differentiable]
    float get(int index) { return no_diff tensor.load(index); }
}

// LineMLP's (inputs, hidden, outputs, PARAM_COUNT): after BrightMLP,
// [levels x LevelMLP][SpikeMLP][profile logits][RayMLP][BrightMLP][LineMLP].
int4 line_mlp_sizes()
{
    return int4(LineMLP.IN_SIZE, LineMLP.HIDDEN_SIZE, LineMLP.OUT_SIZE, LineMLP.PARAM_COUNT);
}

// LineMLPWide's (inputs, hidden, outputs, PARAM_COUNT) (glare.slang; research only).
int4 line_mlp_wide_sizes()
{
    return int4(LineMLPWide.IN_SIZE, LineMLPWide.HIDDEN_SIZE, LineMLPWide.OUT_SIZE,
                LineMLPWide.PARAM_COUNT);
}

// LineRGBMLP's (inputs, hidden, outputs, PARAM_COUNT) (glare.slang; research only).
int4 line_mlp_rgb_sizes()
{
    return int4(LineRGBMLP.IN_SIZE, LineRGBMLP.HIDDEN_SIZE, LineRGBMLP.OUT_SIZE,
                LineRGBMLP.PARAM_COUNT);
}

// The splat's extent, so Python sizes a source's window from glare.slang: (SPLAT_REACH, the
// half-width cut rounded up).
int2 splat_sizes()
{
    return int2(SPLAT_REACH, int(ceil(SPLAT_HALF_WIDTH)));
}

// s(p) of every texel of an (H, W, 3) frame (glare.slang splat_weight).
float splat_weight_pass(int2 texel, Tensor<float, 3> src)
{
    TensorImage img = { src };
    return splat_weight(texel, img);
}

// The field vector (glare.slang field_offset) at a pixel position given as floats (x, y): a
// source's, for the networks evaluated once per source.
float2 source_field(float2 pixel, int2 size)
{
    return field_offset((pixel + 0.5) / float2(size), size);
}

// LineMLP's (a, b, a', b') for ray `ray` at field vectors v. offset: LineMLP's start.
[Differentiable]
float4 line_params_pass(float2 v, DiffTensor<float, 1> params, int offset, int ray)
{
    TensorParams p = { params };
    float lp[4] = line_params(v, p, offset, ray);
    return float4(lp[0], lp[1], lp[2], lp[3]);
}

// As line_params_pass, with LineMLPWide (decision log 2026-12-06, wider LineMLP row).
[Differentiable]
float4 line_params_wide_pass(float2 v, DiffTensor<float, 1> params, int offset, int ray)
{
    TensorParams p = { params };
    float lp[4] = line_params_hidden<LINE_WIDE_HIDDEN, TensorParams>(v, p, offset, ray);
    return float4(lp[0], lp[1], lp[2], lp[3]);
}

// LineRGBMLP's (a, b, a', b') of colour channel `channel` for ray `ray` at field vectors v
// (decision log 2026-12-06, splat line per colour channel row). Training draws each channel's line
// with splat_line_w_pass and that channel's parameters, so no other pass changes.
[Differentiable]
float4 line_params_rgb_pass(float2 v, DiffTensor<float, 1> params, int offset, int ray, int channel)
{
    TensorParams p = { params };
    float lp[LINE_PARAMS] = line_params_rgb(v, p, offset, ray, channel);
    return float4(lp[0], lp[1], lp[2], lp[3]);
}

// Ray `ray`'s share of a source's light at pixel offset off = q - p (glare.slang splat_line), for
// line parameters lp. Elementwise: off and lp are tensors of the same shape (lp one copy per
// element, so every gradient lands in its own slot). profile: where the profile logits start in
// params, which take no gradient.
[Differentiable]
float splat_line_pass(float2 off, int ray, float4 lp, Tensor<float, 1> params, int profile)
{
    FixedParams p = { params };
    float l[4] = { lp.x, lp.y, lp.z, lp.w };
    return splat_line(off, ray, l, p, profile);
}

// splat_line_pass with the along-ray weights from a table (glare.slang splat_line_table; the
// along-ray profile oracle, decision log 2026-12-04): table holds SPLAT_REACH values per family.
[Differentiable]
float splat_line_table_pass(float2 off, int ray, float4 lp, Tensor<float, 1> table)
{
    FixedParams t = { table };
    float l[4] = { lp.x, lp.y, lp.z, lp.w };
    return splat_line_table(off, ray, l, t, 0);
}

// The splat's smooth along-ray curve (glare.slang along_weight_curve; decision log 2026-12-04):
// W(d) of family `family`, from the streak's profile logits in params (no gradient) at `profile`
// and the curve's (b, g) per family in curve (gradient).
[Differentiable]
float along_curve_pass(int family, int d, Tensor<float, 1> params, int profile,
                       DiffTensor<float, 1> curve)
{
    FixedParams p = { params };
    TensorParams c = { curve };
    return along_weight_curve(p, profile, c, 0, family, d);
}

// SplatLightMLP's (inputs, hidden, outputs, PARAM_COUNT) (glare.slang; research only).
int4 splat_light_sizes()
{
    return int4(SplatLightMLP.IN_SIZE, SplatLightMLP.HIDDEN_SIZE, SplatLightMLP.OUT_SIZE,
                SplatLightMLP.PARAM_COUNT);
}

// The splat light budget (decision log 2026-12-07, a splat light budget design row): ray `ray`'s
// (a_R, a_G, a_B, alpha) at field vectors v.
[Differentiable]
float4 splat_light_pass(float2 v, DiffTensor<float, 1> params, int offset, int ray)
{
    TensorParams p = { params };
    float o[SPLAT_LIGHT_OUT] = splat_light_params(v, p, offset, ray);
    return float4(o[0], o[1], o[2], o[3]);
}

// One channel's factor at integer distance d, al = (a, alpha): torch gathers it per element at
// splat_d0 and splat_d0 + 1, as the along-ray weights.
[Differentiable]
float splat_light_factor_pass(float2 al, int d)
{
    return splat_light_factor(al.x, al.y, d);
}

// The light al = (a, alpha) adds to one ray of family `family`, per unit of its light; the
// profile logits in params (no gradient) at `profile`, the curve's (b, g) in curve (gradient).
[Differentiable]
float splat_light_added_pass(float2 al, int family, Tensor<float, 1> params, int profile,
                             DiffTensor<float, 1> curve)
{
    FixedParams p = { params };
    TensorParams c = { curve };
    return splat_light_added(p, profile, c, 0, family, al.x, al.y);
}

// splat_d0: the along-ray table index below each offset, so torch gathers w0 = W(d0), w1 = W(d0 + 1).
int splat_d0_pass(float2 off, int ray)
{
    return splat_d0(off, ray);
}

// A line with per-element along-ray weights (glare.slang splat_line_w). ow = (off.x, off.y, w0, w1)
// in one tensor: with off, w0 and w1 apart the backward pass's tensor arguments took 328 bytes of
// push constants, over Vulkan's 256, and the run hung (decision log 2026-12-04, smooth curve row).
// off gets no gradient (splat_line_w's off is no_diff).
[Differentiable]
float splat_line_w_pass(float4 ow, int ray, float4 lp)
{
    float l[4] = { lp.x, lp.y, lp.z, lp.w };
    return splat_line_w(ow.xy, ray, l, ow.z, ow.w);
}

// The engines' splat passes (glare.slang splat_ray_record / splat_ray_corners / splat_ray_value;
// engine_glare.slang SplatRays and SplatLine), for the tests that tie them to the training path.
// offset: SpikeMLP's start in params. Row `row` of the record of ray `ray` of a source at texel p.
float4 splat_record_pass(int2 p, float3 light, int2 size, Tensor<float, 1> params, int offset,
                         int ray, int row)
{
    FixedParams fp = { params };
    float4 r[SPLAT_RECORD] = splat_ray_record(p, light, size, fp, offset, ray);
    return r[row];
}

// Corners 2 * pair and 2 * pair + 1 of the quad of ray `ray` of a source at texel p.
float4 splat_corners_pass(int2 p, int ray, int pair)
{
    float2 q[4] = splat_ray_corners(p, ray);
    return float4(q[2 * pair], q[2 * pair + 1]);
}

// A record's light at pixel q (r0..r2: its rows).
float3 splat_value_pass(int2 q, float4 r0, float4 r1, float4 r2, Tensor<float, 1> params, int offset)
{
    FixedParams fp = { params };
    float4 r[SPLAT_RECORD] = { r0, r1, r2 };
    return splat_ray_value(q, r, fp, offset);
}

// The final frame from the ray stack plus the splat families (glare.slang
// spike_composite_stack_splat). As spike_stack_pass otherwise.
[Differentiable]
float3 spike_stack_splat_pass(int2 texel, int2 out_size, DiffTensor<float, 3> base,
                              DiffTensor<float, 4> rays, DiffTensor<float, 3> splat_even,
                              DiffTensor<float, 3> splat_odd, DiffTensor<float, 1> params,
                              int offset, float scale)
{
    DiffTensorImage b = { base };
    DiffTensorStack r = { rays };
    DiffTensorImage e = { splat_even };
    DiffTensorImage o = { splat_odd };
    TensorParams p = { params };
    return spike_composite_stack_splat(texel, out_size, b, r, e, o, p, offset, scale);
}

// ------------------------------------------------------------------------- radial glow
// (glare.slang glow section, decision log 2026-12-04.) Training precomputes the frozen model's
// parts once per frame (the full-resolution level's output and the two ray families from the
// stack, stack_family_pass) and the glow's chain, so a step runs only glow_gather_pass and
// glow_composite_pass. spike_stack_glow_pass is the engines' one-pass form, for the tests.

// (GLOW_LEVELS, GLOW_TAPS, GLOW_PROFILE_COUNT, GLOW_MIX) and GlowMLP's (inputs, hidden, outputs,
// PARAM_COUNT): the glow's own buffer is [GlowMLP][profile logits], appended to ray_bright's in the
// weights file.
int4 glow_sizes()
{
    return int4(GLOW_LEVELS, GLOW_TAPS, GLOW_PROFILE_COUNT, GLOW_MIX);
}

int4 glow_mlp_sizes()
{
    return int4(GlowMLP.IN_SIZE, GlowMLP.HIDDEN_SIZE, GlowMLP.OUT_SIZE, GlowMLP.PARAM_COUNT);
}

// One chain step: glow_down_h (scale: pre-exposure k from the input, 1 after), then glow_down_v.
float3 glow_down_h_pass(int2 texel, Tensor<float, 3> src, float scale)
{
    TensorImage img = { src };
    return glow_down_h(texel, img, scale);
}

float3 glow_down_v_pass(int2 texel, Tensor<float, 3> src)
{
    TensorImage img = { src };
    return glow_down_v(texel, img);
}

// The chain's levels 1..GLOW_LEVELS as tensors.
struct TensorGlowChain : IGlowChain
{
    Tensor<float, 3> l1;
    Tensor<float, 3> l2;
    Tensor<float, 3> l3;
    Tensor<float, 3> l4;
    Tensor<float, 3> l5;
    Tensor<float, 3> l6;
    int2 full;

    int2 full_size() { return full; }
    float3 read(int level, float2 p)
    {
        switch (level)
        {
        case 1: { TensorImage i = { l1 }; return bilinear_zero_from_loads(i, p); }
        case 2: { TensorImage i = { l2 }; return bilinear_zero_from_loads(i, p); }
        case 3: { TensorImage i = { l3 }; return bilinear_zero_from_loads(i, p); }
        case 4: { TensorImage i = { l4 }; return bilinear_zero_from_loads(i, p); }
        case 5: { TensorImage i = { l5 }; return bilinear_zero_from_loads(i, p); }
        default: { TensorImage i = { l6 }; return bilinear_zero_from_loads(i, p); }
        }
    }
}

// The glow at level-1 texels (glare.slang glow_gather). params: the glow's buffer; offset:
// GlowMLP's start in it.
[Differentiable]
float3 glow_gather_pass(int2 texel, Tensor<float, 3> l1, Tensor<float, 3> l2, Tensor<float, 3> l3,
                        Tensor<float, 3> l4, Tensor<float, 3> l5, Tensor<float, 3> l6, int2 full,
                        DiffTensor<float, 1> params, int offset)
{
    TensorGlowChain chain = { l1, l2, l3, l4, l5, l6, full };
    TensorParams p = { params };
    return glow_gather(texel, chain, p, offset);
}

// One family's (sum e^{z_k} S'_k, Z) from the ray stack (glare.slang stack_families): 0 even, 1 odd.
float4 stack_family_pass(int2 texel, int2 out_size, DiffTensor<float, 4> rays,
                         DiffTensor<float, 1> params, int offset, int family)
{
    DiffTensorStack r = { rays };
    TensorParams p = { params };
    float4 f[2] = stack_families(texel, out_size, r, p, offset);
    return f[family];
}

float4 load4(Tensor<float, 3> t, int2 texel)
{
    return float4(t.load(texel.y, texel.x, 0), t.load(texel.y, texel.x, 1),
                  t.load(texel.y, texel.x, 2), t.load(texel.y, texel.x, 3));
}

// The final frame from its precomputed parts (glare.slang glow_composite): base (H, W, 3), even and
// odd (H, W, 4) from stack_family_pass, the glow (level-1 size). params: the frozen model's buffer
// (no gradient), offset: SpikeMLP's start; glow_params: the glow's buffer.
[Differentiable]
float3 glow_composite_pass(int2 texel, int2 out_size, Tensor<float, 3> base, Tensor<float, 3> even,
                           Tensor<float, 3> odd, DiffTensor<float, 3> glow,
                           Tensor<float, 1> params, int offset, DiffTensor<float, 1> glow_params,
                           int glow_offset, float scale)
{
    TensorImage b = { base };
    DiffTensorImage g = { glow };
    FixedParams p = { params };
    TensorParams q = { glow_params };
    return glow_composite(texel, out_size, no_diff b.load(texel), no_diff load4(even, texel),
                          no_diff load4(odd, texel), g, p, offset, q, glow_offset, scale);
}

// glow_composite_pass plus the splat family sums (glare.slang glow_composite_splat; decision log
// 2026-12-05, glow on the splat model row): splat_even / splat_odd (H, W, 3), frozen.
[Differentiable]
float3 glow_composite_splat_pass(int2 texel, int2 out_size, Tensor<float, 3> base,
                                 Tensor<float, 3> even, Tensor<float, 3> odd,
                                 DiffTensor<float, 3> glow, Tensor<float, 3> splat_even,
                                 Tensor<float, 3> splat_odd, Tensor<float, 1> params, int offset,
                                 DiffTensor<float, 1> glow_params, int glow_offset, float scale)
{
    TensorImage b = { base };
    TensorImage se = { splat_even };
    TensorImage so = { splat_odd };
    DiffTensorImage g = { glow };
    FixedParams p = { params };
    TensorParams q = { glow_params };
    return glow_composite_splat(texel, out_size, no_diff b.load(texel), no_diff load4(even, texel),
                                no_diff load4(odd, texel), g, no_diff se.load(texel),
                                no_diff so.load(texel), p, offset, q, glow_offset, scale);
}

// The one-pass composite (glare.slang spike_composite_stack_glow), as an engine runs it.
[Differentiable]
float3 spike_stack_glow_pass(int2 texel, int2 out_size, DiffTensor<float, 3> base,
                             DiffTensor<float, 4> rays, DiffTensor<float, 3> glow,
                             DiffTensor<float, 1> params, int offset,
                             DiffTensor<float, 1> glow_params, int glow_offset, float scale)
{
    DiffTensorImage b = { base };
    DiffTensorStack r = { rays };
    DiffTensorImage g = { glow };
    TensorParams p = { params };
    TensorParams q = { glow_params };
    return spike_composite_stack_glow(texel, out_size, b, r, g, p, offset, q, glow_offset, scale);
}

// (theta in degrees, b_out) at field heights H (glare.slang glow_shape).
[Differentiable]
float2 glow_shape_pass(float H, DiffTensor<float, 1> params, int offset)
{
    TensorParams p = { params };
    return glow_shape(H, p, offset);
}

// One channel's composite weights (pyramid, even, odd, glow) at screen positions uv with field
// height H (glare.slang glow_mix_weights): the pre-fit regresses the glow's share through it.
[Differentiable]
float4 glow_mix_pass(float2 uv, float H, Tensor<float, 1> params, int offset,
                     DiffTensor<float, 1> glow_params, int glow_offset, int channel)
{
    FixedParams p = { params };
    TensorParams q = { glow_params };
    float3 w[GLOW_MIX] = glow_mix_weights(uv, H, p, offset, q, glow_offset);
    return float4(w[0][channel], w[1][channel], w[2][channel], w[3][channel]);
}
