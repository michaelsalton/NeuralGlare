// Upsample passes of the glare pyramid. Each level's MLP maps screen position to filter
// weights, and the pass is a plain weighted sum of its taps, so the output is linear in the
// input light whatever the network outputs.
//
// Five taps: this level's mip at the texel, the mip at +o and -o along the direction from the
// frame centre (field-aligned offsets, for coma; decision log 2026-11-04), the result of the
// level below upsampled with a 3x3 tent (sample_tent; bilinear before decision log 2026-11-12,
// which made a point in an unblurred mip 0 a square block), and the 3x3 tent of this level's own
// mip (decision log 2026-11-13): at the full-resolution level, whose mip is the input frame, a
// round +-1 px shoulder that, unlike the offset taps, doesn't vanish at the frame centre (o = 0),
// and the 5x5 binomial of this level's own mip (sample_binomial5, decision log 2026-11-16): at the
// full-resolution level the off-axis +-2 px shoulder, which no mix of the other taps reaches
// without spilling past 3 px. Six taps. Mixed by w = softmax(MLP(uv)), one softmax per colour channel (per-channel weights, decision
// log 2026-11-09). Each channel's weights are positive
// and sum to 1, so no output is negative and a flat image stays flat. A point's light is
// conserved only up to the offset field's Jacobian: o grows with distance from the centre, so
// the +o / -o taps read the mip magnified / shrunk by 1 +- 1/R (R = the level's half-diagonal in
// texels) and scale its energy by (1 +- 1/R)^-2, up to +-6 % per unit weight at a 60 x 34 level
// (decision log 2026-11-04). With the offset and own-mip taps at weight 0 it is the Step 1 lerp;
// URP bloom with a tent upsample is the special case t = scatter everywhere.

module glare;

import pyramid;
import mlp;

public static const int CHANNELS = 3;
public typealias LevelMLP = MLP<2, 16, 18>;                   // TAPS x CHANNELS, channel-major
public static const int TAPS = LevelMLP.OUT_SIZE / CHANNELS;  // mip(x), mip(x + o), mip(x - o), up(low)(x),
                                                              // tent(mip)(x), binomial5(mip)(x): the
                                                              // low tap stays index 3

// One softmax per colour channel: z holds N logits per channel, channel-major (R's N, then G's,
// then B's; M = N * CHANNELS). Each channel's weights are positive and sum to 1, so each channel
// keeps its own light, and a white source keeps its total colour.
[Differentiable]
public float3[N] softmax_rgb<let N : int, let M : int>(float z[M])
{
    float3 w[N];
    [ForceUnroll]
    for (int c = 0; c < CHANNELS; ++c)
    {
        float zc[N];
        [ForceUnroll]
        for (int i = 0; i < N; ++i)
            zc[i] = z[c * N + i];
        float wc[N] = softmax<N>(zc);
        [ForceUnroll]
        for (int i = 0; i < N; ++i)
            w[i][c] = wc[i];
    }
    return w;
}

// The radial tap offset H * d_hat, in texels of a target of this size: the vector from the
// frame centre, scaled so the corners have length 1. It is zero at the centre, so the taps fade
// out there with no seam where d_hat flips, and the measured coma is zero there too.
public float2 field_offset(float2 uv, int2 size)
{
    float2 p = (uv - 0.5) * float2(size);        // texels from the frame centre
    return p / length(0.5 * float2(size));
}

// This level's tap weights at a screen position: softmax(MLP(uv)) per channel. Positive and
// summing to 1 in each channel; with two taps it is the old lerp, sigmoid(z1 - z0). The radial
// input MLP(H) was tried and rejected (decision log 2026-11-04).
[Differentiable]
public float3[TAPS] weights<P : IParams>(no_diff float2 uv, P params, no_diff int offset)
{
    float x[2] = { uv.x, uv.y };
    float z[LevelMLP.OUT_SIZE] = LevelMLP.eval(params, offset, x);
    return softmax_rgb<TAPS, LevelMLP.OUT_SIZE>(z);
}

[Differentiable]
public float3 upsample<I : IImage, J : IImage, P : IParams>(no_diff int2 texel, no_diff int2 out_size,
                                                            I mip, J low, P params,
                                                            no_diff int offset)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    return upsample_weighted(texel, out_size, mip, low, weights(uv, params, offset));
}

// The core's field dependence (decision log 2026-12-05, CoreMLP row). The full-resolution
// level's core taps, own mip (a delta there: its mip is the input), tent and binomial, set the
// core's width, which the lens varies with the field height H (sharp at the centre, widest near
// H = 0.55, narrower at the edge). LevelMLP(uv) can't fit that non-monotone radial function
// (core width oracle). Factorised (decision log 2026-12-05, factorised core row): per channel,
// LevelMLP keeps the core taps' total weight, and CoreMLP(H) alone splits it between them, so the
// split depends on H only, as a rotationally symmetric lens's does. (An H-only logit offset on top
// of LevelMLP's split can't: that split varies with direction by up to e^4.9 at fixed H.)
// Output layer at 0: an even split, a third each.
public typealias CoreMLP = MLP<1, 8, 9>;                     // 3 core taps x CHANNELS, channel-major
public static const int CORE_TAPS = CoreMLP.OUT_SIZE / CHANNELS;

// The tap a core offset applies to: own mip, tent, binomial (upsample_weighted's 0, 4, 5).
int core_tap(int j)
{
    return j == 0 ? 0 : j + 3;
}

[Differentiable]
public float3[TAPS] weights_core<P : IParams, Q : IParams>(no_diff float2 uv, no_diff int2 size,
                                                           P params, no_diff int offset, Q core,
                                                           no_diff int core_offset)
{
    float x[2] = { uv.x, uv.y };
    float z[LevelMLP.OUT_SIZE] = LevelMLP.eval(params, offset, x);
    float h[1] = { no_diff length(field_offset(uv, size)) };
    float d[CoreMLP.OUT_SIZE] = CoreMLP.eval(core, core_offset, h);
    [ForceUnroll]
    for (int c = 0; c < CHANNELS; ++c)
    {
        // core taps' logits <- Z + log_softmax(d): after the softmax the core's total is
        // exp(Z) / sum exp(z), as before, and its split is softmax(d)
        float zc[CORE_TAPS], dc[CORE_TAPS];
        [ForceUnroll]
        for (int j = 0; j < CORE_TAPS; ++j)
        {
            zc[j] = z[c * TAPS + core_tap(j)];
            dc[j] = d[c * CORE_TAPS + j];
        }
        float Z = logsumexp<CORE_TAPS>(zc) - logsumexp<CORE_TAPS>(dc);
        [ForceUnroll]
        for (int j = 0; j < CORE_TAPS; ++j)
            z[c * TAPS + core_tap(j)] = Z + dc[j];
    }
    return softmax_rgb<TAPS, LevelMLP.OUT_SIZE>(z);
}

// upsample with the factorised core: the full-resolution level when the model has a CoreMLP.
[Differentiable]
public float3 upsample_core<I : IImage, J : IImage, P : IParams, Q : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I mip, J low, P params, no_diff int offset, Q core,
    no_diff int core_offset)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    return upsample_weighted(texel, out_size, mip, low,
                             weights_core(uv, out_size, params, offset, core, core_offset));
}

// The upsample's taps mixed by given per-channel weights w (upsample: from the network).
[Differentiable]
public float3 upsample_weighted<I : IImage, J : IImage>(no_diff int2 texel, no_diff int2 out_size,
                                                        I mip, J low, float3 w[TAPS])
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float2 o = no_diff field_offset(uv, out_size) / float2(out_size);   // texels -> uv
    float3 c = no_diff mip.load(texel);
    float3 a = sample_bilinear(mip, uv + o);
    float3 b = sample_bilinear(mip, uv - o);
    float3 l = sample_tent(low, uv);    // the offset taps a, b stay bilinear: blurring them smears the coma
    float3 s = sample_tent(mip, uv);    // own-mip tent: the +-1 texel shoulder (2026-11-13)
    float3 g = sample_binomial5(mip, uv); // own-mip 5x5 binomial: the +-2 texel shoulder (2026-11-16)
    return w[0] * c + w[1] * a + w[2] * b + w[3] * l + w[4] * s + w[5] * g;
}

// ------------------------------------------------------------------------------------- spikes
// The aperture's starburst (decision log 2026-11-04), a term after the full-resolution level.
// 14 rays at fixed angles k * 360 / 14 (the 7-blade diaphragm doesn't rotate), in two families:
// even k and odd k, with different widths and falloffs. The ray opposite ray k is ray k + 7, of
// the other family, so every line through a source is asymmetric.
//
// Each ray is a streak filter (as Kawase's star filter) on mip 0, built in passes of T taps:
//     S_0 = mip0,   S_{p+1}(x) = sum_n c[f][p][n] * S_p(x - n * T^p * e_k),   n = 0..T-1
// Pass p moves light by one base-T digit (0..T-1) x T^p texels, so the passes reach every
// distance 0..63 texels exactly once: a point gets a continuous ray, and the ray's profile is
// the product of one weight per digit. T = 4 in 3 passes (two passes of 8 taps cost the same, as
// every pass is fetch-bound: efficiency step 2a, decision log 2026-11-25). c[f][p] = softmax of
// this family's logits for the pass:
// positive and summing to 1, so each ray keeps its light. The logits are global (one profile per
// family, shared by the channels), not per pixel; SpikeMLP(uv) sets how much light goes to each
// family per pixel and channel. Grey profiles suffice: the exact halo's tint is constant over
// 6..64 px (decision log 2026-11-09).

public static const int RAYS = 14;
public static const int MIX = 3;                                   // pyramid, even rays, odd rays
public typealias SpikeMLP = MLP<2, 16, 9>;                         // MIX x CHANNELS, channel-major

// e_k = (cos, sin) of k * 360 / 14 in texel space (x right, y down), as literals so every
// compiler gets the same values.
static const float2 RAY_DIRS[RAYS] = {
    float2(1.000000000, 0.000000000),
    float2(0.900968868, 0.433883739),
    float2(0.623489802, 0.781831482),
    float2(0.222520934, 0.974927912),
    float2(-0.222520934, 0.974927912),
    float2(-0.623489802, 0.781831482),
    float2(-0.900968868, 0.433883739),
    float2(-1.000000000, 0.000000000),
    float2(-0.900968868, -0.433883739),
    float2(-0.623489802, -0.781831482),
    float2(-0.222520934, -0.974927912),
    float2(0.222520934, -0.974927912),
    float2(0.623489802, -0.781831482),
    float2(0.900968868, -0.433883739),
};

// Pre-exposure (efficiency step 1a, decision log 2026-11-24). An engine may store the streak passes'
// outputs in fp16, whose range ends at 65504, below a real sun (3.8e5 in goegap_road_4k). Every
// weight depends on uv only, so the rays are linear in light: scaling the light by k before it is
// stored and by 1/k after changes nothing but where the values sit in fp16's range (exactly, for k a
// power of two). So every ray function takes a scale, multiplied into its output: the host passes
// k to the first streak pass, 1/k to the pass that adds the ray to its family's float32 sum, and 1
// to the others (k * 1/k when one pass does both). k is the host's pre-exposure, as Unreal's
// PreExposure: a game would set it per frame from its exposure.

// The streak geometry: STREAK_TAPS taps per pass; PASSES passes reach 0..63 texels (4^3 = 64).
// The profile logits follow SpikeMLP, family-major then pass-major ([f][p][n]).
public static const int STREAK_TAPS = 4;
public static const int PASSES = 3;
public static const int PROFILE_COUNT = 2 * PASSES * STREAK_TAPS;

// One pass of ray `ray`: S_{stage+1} at a texel from S_stage (src), times scale (pre-exposure, above).
// profile: where the logits start in the parameter buffer. The gather reads from x - d * e_k, so a
// source's light lands at +d * e_k: the ray points along e_k. Zero outside the frame
// (sample_bilinear_zero).
[Differentiable]
public float3 streak<I : IImage, P : IParams>(no_diff int2 texel, I src, P params,
                                              no_diff int profile, no_diff int ray,
                                              no_diff int stage, no_diff float scale)
{
    return streak_at_scale(texel, src, params, profile, ray, stage, scale, 1.0);
}

// streak on an image whose texels are 1 / texel_step output pixels wide: the tap spacing is
// 4^stage * texel_step texels, so a ray keeps its length in output pixels (0..63) at any
// resolution. texel_step = 1 is streak. For the splat's residual rays at a lower resolution
// (efficiency step 2c, decision log 2026-11-25): at half resolution texel_step = 0.5, so the
// first pass's taps fall between texels and the bilinear fetch widens the ray.
[Differentiable]
public float3 streak_at_scale<I : IImage, P : IParams>(no_diff int2 texel, I src, P params,
                                                       no_diff int profile, no_diff int ray,
                                                       no_diff int stage, no_diff float scale,
                                                       no_diff float texel_step)
{
    int base = profile + ((ray % 2) * PASSES + stage) * STREAK_TAPS;
    float z[STREAK_TAPS];
    [ForceUnroll]
    for (int n = 0; n < STREAK_TAPS; ++n)
        z[n] = params.get(base + n);
    float c[STREAK_TAPS] = softmax<STREAK_TAPS>(z);
    float2 step = RAY_DIRS[ray] * (float(1 << (2 * stage)) * texel_step);   // 4^stage px
    float3 sum = float3(0.0);
    [ForceUnroll]
    for (int n = 0; n < STREAK_TAPS; ++n)
        sum += c[n] * sample_bilinear_zero(src, float2(texel) - float(n) * step);
    return scale * sum;
}

// The last pass of a ray, times scale, added to its family's running sum (acc) of the rays before it.
[Differentiable]
public float3 streak_accumulate<I : IImage, J : IImage, P : IParams>(no_diff int2 texel, I src,
                                                                     J acc, P params,
                                                                     no_diff int profile,
                                                                     no_diff int ray,
                                                                     no_diff int stage,
                                                                     no_diff float scale)
{
    return acc.load(texel) + streak(texel, src, params, profile, ray, stage, scale);
}

// ------------------------------------------------------------------- per-ray cross filter
// After a ray's last streak pass, CROSS_TAPS taps across the ray (decision log 2026-11-19):
//     S'(x) = sum_m a_m(x, k) * S_3(x - (m - 1) * n_k),   n_k = (-e_y, e_x), m = 0, 1, 2
// so tap m moves a source's light by (m - 1) px across ray k: symmetric weights widen the ray,
// lopsided ones shift it sideways, (0, 1, 0) is the plain ray. a = softmax(RayMLP(x)), positive and
// summing to 1. Input x = (e_k . v, n_k . v, +-1 for the even / odd family), v = field_offset =
// H * d_hat at the receiving texel: the field in the ray's own frame, no trig, continuous at the
// frame centre (where it becomes one filter per family). Grey, as the ray profiles. Light is kept up
// to the frame border (read as 0) and up to the weights being taken at the receiver, not the source.

public static const int CROSS_TAPS = 3;                    // -1, 0, +1 px across the ray
public typealias RayMLP = MLP<3, 8, CROSS_TAPS>;          // (e.v, n.v, family) -> tap logits

[Differentiable]
public float[CROSS_TAPS] cross_weights<P : IParams>(no_diff float2 v, P params,
                                                    no_diff int offset, no_diff int ray)
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float x[3] = { dot(e, v), dot(n, v), (ray % 2 == 0) ? 1.0 : -1.0 };
    float z[CROSS_TAPS] = RayMLP.eval(params, offset, x);
    return softmax<CROSS_TAPS>(z);
}

// A ray's cross filter on its last pass's output src (S_3): S'_k at a texel. The gather reads from
// x - (m - 1) * n_k, so tap m's light lands at +(m - 1) * n_k (as streak).
[Differentiable]
public float3 ray_cross<I : IImage, P : IParams>(no_diff int2 texel, no_diff int2 out_size, I src,
                                                 P params, no_diff int offset, no_diff int ray)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float2 v = no_diff field_offset(uv, out_size);
    return ray_cross_weighted(texel, src, ray, cross_weights(v, params, offset, ray));
}

// The cross filter's taps on src mixed by given weights a (ray_cross: from RayMLP).
[Differentiable]
public float3 ray_cross_weighted<I : IImage>(no_diff int2 texel, I src, no_diff int ray,
                                             float a[CROSS_TAPS])
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float3 sum = float3(0.0);
    [ForceUnroll]
    for (int m = 0; m < CROSS_TAPS; ++m)
        sum += a[m] * sample_bilinear_zero(src, float2(texel) - float(m - CROSS_TAPS / 2) * n);
    return sum;
}

// The cross-filtered ray, times scale (pre-exposure: 1/k), added to its family's running sum.
[Differentiable]
public float3 ray_cross_accumulate<I : IImage, J : IImage, P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I src, J acc, P params, no_diff int offset,
    no_diff int ray, no_diff float scale)
{
    return acc.load(texel) + scale * ray_cross(texel, out_size, src, params, offset, ray);
}

// ---------------------------------------------------------------------- per-ray brightness
// Ray k's gain (decision log 2026-11-19): g_k(x) = 7 softmax_j(z_j(x)) over its family's 7 rays,
// z = BrightMLP(e_j . v, n_j . v, +-1 for the family), RayMLP's inputs, grey. g sums to 7 over a
// family, so it moves light between a family's rays and SpikeMLP still sets the family's total.
// The softmax's normaliser is pulled out of the family sum:
//     sum_k g_k S'_k = (7 / Z) sum_k e^{z_k} S'_k,   Z = sum_j e^{z_j}
// so each ray's cross pass adds e^{z_k} S'_k (ray_bright_accumulate, one BrightMLP evaluation) and
// the composite divides each family's sum by its Z (spike_composite_bright) where spike_composite
// divides by 7. At v = 0 a family's rays all get the same input, so g = 1: no coma on axis.
// Layout: BrightMLP follows RayMLP. BrightMLP's output bias is common to every ray, so softmax
// cancels it: its gradient is 0.

public typealias BrightMLP = MLP<3, 8, 1>;                 // (e.v, n.v, family) -> brightness logit

[Differentiable]
public float bright_logit<P : IParams>(no_diff float2 v, P params, no_diff int offset,
                                       no_diff int ray)
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float x[3] = { dot(e, v), dot(n, v), (ray % 2 == 0) ? 1.0 : -1.0 };
    float z[1] = BrightMLP.eval(params, offset, x);
    return z[0];
}

// Z = sum of e^{z_j} over a family's 7 rays (family 0 even, 1 odd) at field vector v.
[Differentiable]
public float bright_norm<P : IParams>(no_diff float2 v, P params, no_diff int offset,
                                      no_diff int family)
{
    float sum = 0.0;
    [ForceUnroll]
    for (int j = 0; j < RAYS / 2; ++j)
        sum += exp(bright_logit(v, params, offset, 2 * j + family));
    return sum;
}

// g_k = 7 e^{z_k} / Z: the gain itself (the pre-fit and the views; the passes never form it).
[Differentiable]
public float bright_gain<P : IParams>(no_diff float2 v, P params, no_diff int offset,
                                      no_diff int ray)
{
    return float(RAYS / 2) * exp(bright_logit(v, params, offset, ray))
           / bright_norm(v, params, offset, ray % 2);
}

// The cross-filtered ray times e^{z_k} and scale (pre-exposure: 1/k), added to its family's running
// sum. offset: RayMLP's start (BrightMLP's is after it).
[Differentiable]
public float3 ray_bright_accumulate<I : IImage, J : IImage, P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I src, J acc, P params, no_diff int offset,
    no_diff int ray, no_diff float scale)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float2 v = no_diff field_offset(uv, out_size);
    float z = bright_logit(v, params, offset + RayMLP.PARAM_COUNT, ray);
    return acc.load(texel) + (scale * exp(z)) * ray_cross(texel, out_size, src, params, offset, ray);
}

// ---------------------------------------------------------------------- the ray stack
// Efficiency step 1c (decision log 2026-11-24): every ray's last streak pass S_3 kept in its own
// slice of an image array (pyramid.slang IImageArray), so one composite pass does each ray's
// cross filter and brightness and forms both family sums and their normalisers in registers
// (spike_composite_stack). Same arithmetic as ray_bright_accumulate + spike_composite_bright,
// without storing the float32 family sums.

// ray k's term in its family's sum and its e^{z_k}, from the stack (ray_bright_accumulate's add).
[Differentiable]
float4 stacked_ray<R : IImageArray, P : IParams>(no_diff int2 texel, no_diff int2 out_size,
                                                 no_diff float2 v, R rays, P params,
                                                 no_diff int cross, no_diff int ray)
{
    ImageSlice<R> slice = { rays, ray };
    float e = exp(bright_logit(v, params, cross + RayMLP.PARAM_COUNT, ray));
    return float4(e * ray_cross(texel, out_size, slice, params, cross, ray), e);
}

// spike_composite_bright with the families formed here from the stack: rays holds S_3 of every
// ray (times the pre-exposure k), scale is 1/k. Families summed ray 0, 2, 4, ... and 1, 3, 5, ...
// as the per-ray passes do. One even and one odd ray per iteration, so the sums stay in named
// registers (no dynamically indexed local array); a loop, not unrolled, to bound register use.
// offset: SpikeMLP's start; the profile logits (PROFILE_COUNT), RayMLP and BrightMLP follow.
[Differentiable]
public float3 spike_composite_stack<I : IImage, R : IImageArray, P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I base, R rays, P params, no_diff int offset,
    no_diff float scale)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float3 w[MIX] = spike_weights(uv, params, offset);
    float4 f[2] = stack_families(texel, out_size, rays, params, offset);
    return w[0] * base.load(texel)
           + w[1] * (scale * f[0].rgb) / f[0].w + w[2] * (scale * f[1].rgb) / f[1].w;
}

// Both families' (sum_k e^{z_k} S'_k, Z) at a texel, from the stack (even rays 0, 2, 4, ..., then
// odd). offset: SpikeMLP's start, as spike_composite_stack.
[Differentiable]
public float4[2] stack_families<R : IImageArray, P : IParams>(no_diff int2 texel,
                                                              no_diff int2 out_size, R rays,
                                                              P params, no_diff int offset)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float2 v = no_diff field_offset(uv, out_size);
    int cross = offset + SpikeMLP.PARAM_COUNT + PROFILE_COUNT;
    float4 even = float4(0.0);                          // (sum_k e^{z_k} S'_k, Z) of each family
    float4 odd = float4(0.0);
    [MaxIters(RAYS / 2)]
    for (int j = 0; j < RAYS / 2; ++j)
    {
        even += stacked_ray(texel, out_size, v, rays, params, cross, 2 * j);
        odd += stacked_ray(texel, out_size, v, rays, params, cross, 2 * j + 1);
    }
    float4 f[2] = { even, odd };
    return f;
}

// How the full-resolution output and the two families mix at a screen position:
// softmax(SpikeMLP(uv)) over (pyramid, even rays, odd rays), one per channel.
[Differentiable]
public float3[MIX] spike_weights<P : IParams>(no_diff float2 uv, P params, no_diff int offset)
{
    float x[2] = { uv.x, uv.y };
    float z[SpikeMLP.OUT_SIZE] = SpikeMLP.eval(params, offset, x);
    return softmax_rgb<MIX, SpikeMLP.OUT_SIZE>(z);
}

// The final frame: base is the full-resolution level's output, even / odd the sums of each
// family's 7 rays at mip 0's resolution. Dividing by 7 makes each family's mean ray carry its
// weight's share of the light, so the weights still sum to 1 in each channel and light is kept.
[Differentiable]
public float3 spike_composite<I : IImage, J : IImage, K : IImage, P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I base, J even, K odd, P params, no_diff int offset)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float3 w[MIX] = spike_weights(uv, params, offset);
    float3 e = sample_bilinear(even, uv);
    float3 o = sample_bilinear(odd, uv);
    return w[0] * base.load(texel) + (w[1] * e + w[2] * o) * (1.0 / float(RAYS / 2));
}

// spike_composite with per-ray brightness: even / odd hold sum_k e^{z_k} S'_k (ray_bright_accumulate),
// so each family is divided by its normaliser Z at this texel instead of by 7. offset: SpikeMLP's
// start; BrightMLP's follows the profile logits (PROFILE_COUNT) and RayMLP.
[Differentiable]
public float3 spike_composite_bright<I : IImage, J : IImage, K : IImage, P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I base, J even, K odd, P params, no_diff int offset)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float3 w[MIX] = spike_weights(uv, params, offset);
    float2 v = no_diff field_offset(uv, out_size);
    int bright = offset + SpikeMLP.PARAM_COUNT + PROFILE_COUNT + RayMLP.PARAM_COUNT;
    float3 e = sample_bilinear(even, uv);
    float3 o = sample_bilinear(odd, uv);
    return w[0] * base.load(texel) + w[1] * e / bright_norm(v, params, bright, 0)
           + w[2] * o / bright_norm(v, params, bright, 1);
}

// ------------------------------------------------------------------- analytic ray splats
// Option 3 (decision log 2026-11-30). For compact, bright source pixels each of the 14 rays is
// drawn as an analytic line instead of streaked: the streak's bilinear taps can't draw the lens's
// thin, tilted, width-varying ray (machinery oracles, 2026-11-30). A source pixel p with weight
// s(p) (splat_weight) gives s L to the splat and (1 - s) L to the streak; the pyramid keeps all of
// it, so light is conserved and a source fades between the two paths instead of popping.
//
// Ray k of a source at p puts on a pixel q, with d = (q - p) . e_k along and c = (q - p) . n_k
// across the ray:
//     L s g_k / 7 * W_f(d) * G(c; mu(d), sigma(d))
// W_f: the streak's own along-ray weights for family f (along_weight_int: one softmax weight per
//      base-4 digit of d, the profile logits the streak uses), joined linearly between integer d
//      and to 0 at d = -1 and 64, so the line carries exactly the streak's light per ray.
// G:   a unit-area Gaussian across the ray integrated over 1 px (erf), centred on
//      mu(d) = a + b d / SPLAT_D0 (a tilt: fits the lens's ray position to 0.017 px), of width
//      sigma(d) = exp(a' + b' ln(max(d, 1) / SPLAT_D0)) (even rays widen, odd ones narrow).
// (a, b, a', b') = LineMLP(e_k . v, n_k . v, family) at the SOURCE's field vector v (the PSF
// depends on where the source is; an engine evaluates it once per source, not per fragment).
// g_k / 7 = e^{z_k} / Z: per-ray brightness (BrightMLP), also at the source. The composite adds
// each family's splat sum next to its streak sum (spike_composite_stack_splat).

public static const float SPLAT_LOG2_LO = 8.0;      // s's brightness ramp: 0 at luminance 2^8 ...
public static const float SPLAT_LOG2_HI = 10.0;     // ... 1 at 2^10 (the point grid's 1e4: s = 1)
public static const float SPLAT_COMPACT_LO = 0.25;  // its compactness ramp, L / (3x3 sum of L):
public static const float SPLAT_COMPACT_HI = 0.5;   // 0 below 0.25, 1 above 0.5 (a lone pixel: 1)
public static const float SPLAT_D0 = 16.0;          // distance (texels) the line parameters refer to
public static const int SPLAT_REACH = 64;           // W_f is 0 from here on, as the streak's 0..63
public static const float SPLAT_HALF_WIDTH = 8.0;   // a line is cut to |c| < this (texels): an
                                                    // engine's quad; 8 px > |mu| + 6 sigma at the
                                                    // lens's widest (sigma <= 0.8, |mu| <= ~1.1)

public static const int LINE_HIDDEN = 8;
public typealias LineMLP = MLP<3, LINE_HIDDEN, 4>;  // (e.v, n.v, family) at the source -> (a, b, a', b')
// Research only (decision log 2026-12-06, wider LineMLP row): the same network 32 wide. Training
// reaches it through train_glare.slang's line_params_wide_pass; the engines and every splat run
// saved before 2026-12-06 use LineMLP.
public static const int LINE_WIDE_HIDDEN = 32;
public typealias LineMLPWide = MLP<3, LINE_WIDE_HIDDEN, 4>;
// Research only (decision log 2026-12-06, splat line per colour channel row): LineMLPWide with a
// line per colour channel, (a, b, a', b') for R, G, B, channel-major. Off axis each colour's ray
// sits at its own position and width (lateral colour); each channel's line is splat_line_at with
// its own parameters, so each channel keeps its light per ray. Training reaches it through
// train_glare.slang's line_params_rgb_pass; no engine draws it yet.
public static const int LINE_PARAMS = 4;            // (a, b, a', b')
public typealias LineRGBMLP = MLP<3, LINE_WIDE_HIDDEN, LINE_PARAMS * CHANNELS>;

float luminance_709(float3 c)
{
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): HLSL has no erf intrinsic.
[Differentiable]
// Its derivative is written by hand: autodiff through abs(x) gives abs'(0) = sign(0) = 0, so the
// slope at exactly x = 0 came out 0 instead of 2 / sqrt(pi) (a line whose centre sits exactly on a
// pixel edge lost its position gradient there). erf's own slope, 2 / sqrt(pi) exp(-x^2), stands in
// for the approximation's (A&S is erf to 1.5e-7 and its slope to 1.1e-4).
[ForwardDerivative(erf_as_fwd)]
[BackwardDerivative(erf_as_bwd)]
public float erf_as(float x)
{
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
               + t * (-1.453152027 + t * 1.061405429))));
    float y = 1.0 - poly * exp(-ax * ax);
    return x < 0.0 ? -y : y;
}

float erf_slope(float x)
{
    return 1.1283791671 * exp(-x * x);             // 2 / sqrt(pi) exp(-x^2)
}

DifferentialPair<float> erf_as_fwd(DifferentialPair<float> x)
{
    return diffPair(erf_as(x.p), erf_slope(x.p) * x.d);
}

void erf_as_bwd(inout DifferentialPair<float> x, float d_out)
{
    x = diffPair(x.p, erf_slope(x.p) * d_out);
}

// s(p): how much of a source pixel's light the splat takes. Bright (luminance ramp) and compact
// (most of its 3x3 neighbourhood's light in the pixel itself: a lone pixel, not a sun disc's
// interior, whose rays the streak draws well enough, decision log 2026-11-30). Fixed, not learned.
public float splat_weight<I : IImage>(int2 texel, I src)
{
    float l = luminance_709(src.load(texel));
    if (l <= 0.0)
        return 0.0;
    int2 size = src.size();
    float sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = texel + int2(dx, dy);
            if (all(q >= 0) && all(q < size))
                sum += luminance_709(src.load(q));
        }
    return smoothstep(SPLAT_LOG2_LO, SPLAT_LOG2_HI, log2(l))
           * smoothstep(SPLAT_COMPACT_LO, SPLAT_COMPACT_HI, l / sum);
}

// The streak's weight at integer distance d (0..63) of family f: a point's light reaches d along
// exactly one path through the passes, one tap per base-4 digit of d (glare.slang streak).
[Differentiable]
public float along_weight_int<P : IParams>(P params, no_diff int profile, no_diff int family,
                                           no_diff int d)
{
    if (d < 0 || d >= SPLAT_REACH)
        return 0.0;
    float w = 1.0;
    [ForceUnroll]
    for (int p = 0; p < PASSES; ++p)
    {
        int base = profile + (family * PASSES + p) * STREAK_TAPS;
        float z[STREAK_TAPS];
        [ForceUnroll]
        for (int n = 0; n < STREAK_TAPS; ++n)
            z[n] = params.get(base + n);
        float c[STREAK_TAPS] = softmax<STREAK_TAPS>(z);
        w *= c[(d >> (2 * p)) & (STREAK_TAPS - 1)];
    }
    return w;
}

// The line networks' input for ray `ray` of a source at field vector v: (e.v, n.v, family).
float[3] line_input(float2 v, int ray)
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float x[3] = { dot(e, v), dot(n, v), (ray % 2 == 0) ? 1.0 : -1.0 };
    return x;
}

// The line parameters (a, b, a', b') of ray `ray` for a source at field vector v, from an
// MLP<3, Hidden, 4> on (e.v, n.v, family) starting at `offset`.
[Differentiable]
public float[4] line_params_hidden<let Hidden : int, P : IParams>(no_diff float2 v, P params,
                                                                 no_diff int offset, no_diff int ray)
{
    float x[3] = no_diff line_input(v, ray);
    return MLP<3, Hidden, 4>.eval(params, offset, x);
}

// LineRGBMLP's line parameters (a, b, a', b') of colour channel `channel` (0 R, 1 G, 2 B) of ray
// `ray` for a source at field vector v (decision log 2026-12-06, splat line per colour channel).
[Differentiable]
public float[LINE_PARAMS] line_params_rgb<P : IParams>(no_diff float2 v, P params, no_diff int offset,
                                                       no_diff int ray, no_diff int channel)
{
    float x[3] = no_diff line_input(v, ray);
    float o[LineRGBMLP.OUT_SIZE] = LineRGBMLP.eval(params, offset, x);
    float lp[LINE_PARAMS];
    [ForceUnroll]
    for (int i = 0; i < LINE_PARAMS; ++i)
        lp[i] = o[channel * LINE_PARAMS + i];
    return lp;
}

// LineMLP's line parameters (a, b, a', b') of ray `ray` for a source at field vector v.
[Differentiable]
public float[4] line_params<P : IParams>(no_diff float2 v, P params, no_diff int offset,
                                         no_diff int ray)
{
    return line_params_hidden<LINE_HIDDEN, P>(v, params, offset, ray);
}

// Whether ray `ray`'s line of a source reaches offset `off` = q - p at all: -1 < d < SPLAT_REACH
// and |c| < SPLAT_HALF_WIDTH. Callers test it before reading the line's parameters, so pixels a
// line doesn't touch cost nothing and pass it no gradient.
public bool splat_line_covers(float2 off, int ray)
{
    float2 e = RAY_DIRS[ray];
    float d = dot(off, e);
    return d > -1.0 && d < float(SPLAT_REACH) && abs(dot(off, float2(-e.y, e.x))) < SPLAT_HALF_WIDTH;
}

// Ray `ray`'s share of a splat source's light at offset `off` = q - p (texels), for line
// parameters lp (line_params, or given). Without s, L and the gain. Integrates to the ray's
// streak light: W_f joins its integer samples linearly (a trapezoid sum is the samples' sum) and
// G has unit area over the pixels across (up to the cut at SPLAT_HALF_WIDTH). The along-ray
// weights are the streak's and take no gradient here: the streak trains them.
[Differentiable]
public float splat_line<P : IParams>(no_diff float2 off, no_diff int ray, float lp[4], P params,
                                     no_diff int profile)
{
    if (!splat_line_covers(off, ray))
        return 0.0;
    int d0 = splat_d0(off, ray);
    return splat_line_at(off, ray, lp, no_diff along_weight_int(params, profile, ray % 2, d0),
                         no_diff along_weight_int(params, profile, ray % 2, d0 + 1));
}

// The integer distance along ray `ray` below offset off: the along-ray weights splat_line joins
// are those at splat_d0 and splat_d0 + 1.
public int splat_d0(float2 off, int ray)
{
    return int(floor(dot(off, RAY_DIRS[ray])));
}

// ---------------------------------------------- the splat's smooth along-ray curve (2026-12-04)
// The along-ray profile oracle (decision log 2026-12-04) found the streak's base-4 digit profile,
// with its steps at 16 / 32 / 48 px, costs 6.4 delta_coma against a smooth curve fitted to the lens.
// The splat's own along-ray weights: the streak's W_f below SPLAT_CURVE_D0, and from there
//     W(d) = s(d) * sum_{k >= D0} W_f(k) / sum_{k >= D0} s(k),   s(d) = exp(b ln d + g (ln d)^2)
// so the far ray keeps the streak's light and only its shape changes (b, g per family, from
// curve[offset + family * SPLAT_CURVE_PARAMS]).
public static const int SPLAT_CURVE_D0 = 9;
public static const int SPLAT_CURVE_PARAMS = 2;     // (b, g) per family

[Differentiable]
float curve_shape(no_diff int d, float b, float g)
{
    float l = log(float(d));
    return exp(b * l + g * l * l);
}

[Differentiable]
public float along_weight_curve<P : IParams, Q : IParams>(P params, no_diff int profile, Q curve,
                                                          no_diff int offset, no_diff int family,
                                                          no_diff int d)
{
    if (d < 0 || d >= SPLAT_REACH)
        return 0.0;
    if (d < SPLAT_CURVE_D0)
        return no_diff along_weight_int(params, profile, family, d);
    float b = curve.get(offset + family * SPLAT_CURVE_PARAMS);
    float g = curve.get(offset + family * SPLAT_CURVE_PARAMS + 1);
    float far = 0.0;
    float shape = 0.0;
    [MaxIters(SPLAT_REACH - SPLAT_CURVE_D0)]
    for (int k = SPLAT_CURVE_D0; k < SPLAT_REACH; ++k)
    {
        far += no_diff along_weight_int(params, profile, family, k);
        shape += curve_shape(k, b, g);
    }
    return curve_shape(d, b, g) * (far / shape);
}

// ------------------------------------------------------ the splat light budget (2026-12-07)
// Research only (decision log 2026-12-07, a splat light budget design row). Ray k of a splat
// source scales its light per channel c by
//     f_c(d) = e^{a_c} t(d),   t(d) = (max(d, SPLAT_CURVE_D0) / SPLAT_D0)^alpha
// on top of BrightMLP's gain, with (a_R, a_G, a_B, alpha) = SplatLightMLP(e . v, n . v, family)
// (BrightMLP's inputs; a = A tanh(raw / A), so a ray's light changes by at most e^A). f may add
// light: the light it adds to a ray, per unit of the ray's light (L_c s g_k / 7), is
// splat_light_added, and the composite takes it back at the source's own pixel, so every source
// keeps its light. Zero output (a = alpha = 0) is the splat without it.
public static const int SPLAT_LIGHT_HIDDEN = 8;         // BrightMLP's width: the init copies it
public static const int SPLAT_LIGHT_OUT = CHANNELS + 1;  // a_R, a_G, a_B, alpha
public static const float SPLAT_LIGHT_A_MAX = 1.0;
public typealias SplatLightMLP = MLP<3, SPLAT_LIGHT_HIDDEN, SPLAT_LIGHT_OUT>;

// Ray `ray`'s (a_R, a_G, a_B, alpha) at field vector v, a bounded.
[Differentiable]
public float[SPLAT_LIGHT_OUT] splat_light_params<P : IParams>(no_diff float2 v, P params,
                                                              no_diff int offset, no_diff int ray)
{
    float x[3] = no_diff line_input(v, ray);
    float o[SPLAT_LIGHT_OUT] = SplatLightMLP.eval(params, offset, x);
    [ForceUnroll]
    for (int c = 0; c < CHANNELS; ++c)
        o[c] = SPLAT_LIGHT_A_MAX * tanh(o[c] / SPLAT_LIGHT_A_MAX);
    return o;
}

// One channel's factor f = e^a t(d) at integer distance d along the ray.
[Differentiable]
public float splat_light_factor(float a, float alpha, no_diff int d)
{
    return exp(a + alpha * log(float(max(d, SPLAT_CURVE_D0)) / SPLAT_D0));
}

// The light the factor (a, alpha) adds to one ray of family `family`, per unit of the ray's light:
// sum over the splat's reach of W(d) (f(d) - 1), W the curve's along-ray weights.
[Differentiable]
public float splat_light_added<P : IParams, Q : IParams>(P params, no_diff int profile, Q curve,
                                                         no_diff int offset, no_diff int family,
                                                         float a, float alpha)
{
    float sum = 0.0;
    [MaxIters(SPLAT_REACH)]
    for (int d = 0; d < SPLAT_REACH; ++d)
        sum += along_weight_curve(params, profile, curve, offset, family, d)
               * (splat_light_factor(a, alpha, d) - 1.0);
    return sum;
}

// A line with given along-ray weights w0, w1 at splat_d0 and splat_d0 + 1 (0 where it doesn't
// reach): training gathers them per element from an along_weight_curve table, so their gradients
// don't contend.
[Differentiable]
public float splat_line_w(no_diff float2 off, no_diff int ray, float lp[4], float w0, float w1)
{
    if (!splat_line_covers(off, ray))
        return 0.0;
    return splat_line_at(off, ray, lp, w0, w1);
}

// splat_line with the curve's along-ray weights (the reference an engine evaluates or tabulates).
[Differentiable]
public float splat_line_curve<P : IParams, Q : IParams>(no_diff float2 off, no_diff int ray, float lp[4],
                                                        P params, no_diff int profile, Q curve,
                                                        no_diff int offset)
{
    if (!splat_line_covers(off, ray))
        return 0.0;
    int d0 = splat_d0(off, ray);
    return splat_line_at(off, ray, lp,
                         no_diff along_weight_curve(params, profile, curve, offset, ray % 2, d0),
                         no_diff along_weight_curve(params, profile, curve, offset, ray % 2, d0 + 1));
}

// splat_line with the along-ray weights read from a table: SPLAT_REACH values per family at
// table[offset + family * SPLAT_REACH + d], 0 outside 0..SPLAT_REACH - 1 (the along-ray profile
// oracle, decision log 2026-12-04: a profile the streak's base-4 digits can't make).
[Differentiable]
public float splat_line_table<P : IParams>(no_diff float2 off, no_diff int ray, float lp[4], P table,
                                           no_diff int offset)
{
    if (!splat_line_covers(off, ray))
        return 0.0;
    int d0 = splat_d0(off, ray);
    return splat_line_at(off, ray, lp, no_diff table_weight(table, offset, ray % 2, d0),
                         no_diff table_weight(table, offset, ray % 2, d0 + 1));
}

[Differentiable]
public float table_weight<P : IParams>(P table, no_diff int offset, no_diff int family, no_diff int d)
{
    if (d < 0 || d >= SPLAT_REACH)
        return 0.0;
    return table.get(offset + family * SPLAT_REACH + d);
}

// A line's light at offset off for along-ray weights w0, w1 at floor(d) and floor(d) + 1 (joined
// linearly), with the cross-section of line parameters lp.
[Differentiable]
float splat_line_at(no_diff float2 off, no_diff int ray, float lp[4], float w0, float w1)
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float d = dot(off, e);
    float c = dot(off, n);
    int d0 = int(floor(d));
    float t = d - float(d0);
    float W = lerp(w0, w1, t);
    float mu = lp[0] + lp[1] * (d / SPLAT_D0);
    float sigma = exp(lp[2] + lp[3] * log(max(d, 1.0) / SPLAT_D0));
    float k = 0.70710678 / sigma;                   // 1 / (sqrt(2) sigma)
    float G = 0.5 * (erf_as((c - mu + 0.5) * k) - erf_as((c - mu - 0.5) * k));
    return W * G;
}

// spike_composite_stack plus each family's splat sum (the splat sums already carry each ray's
// e^{z_k} / Z, at the source): the same mix weights w[1], w[2] as the streaked rays.
[Differentiable]
public float3 spike_composite_stack_splat<I : IImage, R : IImageArray, J : IImage, K : IImage,
                                          P : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I base, R rays, J splat_even, K splat_odd, P params,
    no_diff int offset, no_diff float scale)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float3 w[MIX] = spike_weights(uv, params, offset);
    return spike_composite_stack(texel, out_size, base, rays, params, offset, scale)
           + w[1] * splat_even.load(texel) + w[2] * splat_odd.load(texel);
}

// The engines' splats (splat step 6, decision log 2026-12-04, engine build). An engine draws each
// (source, ray) as one quad, rasterised with additive blending into its family's splat sum: a
// compute pass turns each detected source into RAYS records (splat_ray_record) and quads
// (splat_ray_corners), and the fragment pass evaluates splat_ray_value at its pixel. The same
// splat_line, offsets and parameters as train_splat.py's splat_families.

public static const int SPLAT_RECORD = 3;   // float4s per (source, ray) record

// Where the splat's networks start in the parameter buffer, from SpikeMLP's start (as
// stack_families): [SpikeMLP][profile logits][RayMLP][BrightMLP][LineMLP].
public int splat_profile_offset(int offset)
{
    return offset + SpikeMLP.PARAM_COUNT;
}

public int splat_bright_offset(int offset)
{
    return offset + SpikeMLP.PARAM_COUNT + PROFILE_COUNT + RayMLP.PARAM_COUNT;
}

public int splat_line_offset(int offset)
{
    return splat_bright_offset(offset) + BrightMLP.PARAM_COUNT;
}

// Ray `ray`'s record for a source at texel p of a frame of this size, carrying light s L:
// (p, ray, 0), LineMLP's (a, b, a', b'), and the light times the ray's gain e^{z_k} / Z, both
// networks at the source's field vector (train_splat.py source_terms). offset: SpikeMLP's start.
public float4[SPLAT_RECORD] splat_ray_record<P : IParams>(int2 p, float3 light, int2 size, P params,
                                                          int offset, int ray)
{
    float2 v = field_offset(texel_uv(p, size), size);
    float lp[4] = line_params(v, params, splat_line_offset(offset), ray);
    float gain = bright_gain(v, params, splat_bright_offset(offset), ray) / float(RAYS / 2);
    float4 r[SPLAT_RECORD] = { float4(float2(p), float(ray), 0.0), float4(lp[0], lp[1], lp[2], lp[3]),
                               float4(gain * light, 0.0) };
    return r;
}

// The quad holding ray `ray`'s line of a source at texel p, in pixel coordinates (pixel q covers
// [q, q + 1)): every pixel splat_line_covers (-1 < d < SPLAT_REACH, |c| < SPLAT_HALF_WIDTH, at
// pixel centres) with a pixel's margin, so rasterisation, which tests pixel centres, misses none.
// Corners (d, c): (near, -), (far, -), (near, +), (far, +).
public float2[4] splat_ray_corners(int2 p, int ray)
{
    float2 e = RAY_DIRS[ray];
    float2 n = float2(-e.y, e.x);
    float2 c = float2(p) + 0.5;
    float d0 = -2.0;
    float d1 = float(SPLAT_REACH) + 1.0;
    float w = SPLAT_HALF_WIDTH + 1.0;
    float2 q[4] = { c + d0 * e - w * n, c + d1 * e - w * n, c + d0 * e + w * n, c + d1 * e + w * n };
    return q;
}

// A record's light at pixel q: splat_line at offset q - p, times the record's light.
// offset: SpikeMLP's start.
public float3 splat_ray_value<P : IParams>(int2 q, float4 r[SPLAT_RECORD], P params, int offset)
{
    float2 off = float2(q) - r[0].xy;
    float lp[4] = { r[1].x, r[1].y, r[1].z, r[1].w };
    return splat_line(off, int(r[0].z), lp, params, splat_profile_offset(offset)) * r[2].rgb;
}

// ------------------------------------------------------------------------- radial glow
// The off-axis coma glow between the rays (decision log 2026-12-04, the radial glow design row):
// a fan of light along the field direction, outward and inward of each source, that widens with
// distance. A cone trace: each receiving pixel x (field direction d_hat, radius r from the frame
// centre) gathers, per sub-family s = out (+1) / in (-1), GLOW_TAPS taps along its radial line at
// distances d_j (geometric, 8..63 px) from the source point x - s d_j d_hat, each read from a blur
// chain at the level whose width is d_j tan(theta) (trilinear), times the Jacobian r_j / r
// (r_j = r - s d_j: a radial gather stretches the source's light tangentially by r / r_j) and a
// profile weight:
//     g(x) = sum_s b_s sum_j w_{s,j} (r_j / r) chain(x - s d_j d_hat; lod_j)
// w_s = softmax of GLOW_TAPS global grey logits per sub-family, b_out = sigmoid(beta),
// b_in = 1 - b_out. Each tap is a normalised blur moved along a line, so a source's glow
// integrates to 1 (up to the frame border and taps that would cross the centre, which read 0).
// theta, beta and the glow's share per channel come from GlowMLP(H) at the receiver; the share is
// a 4th softmax entry beside SpikeMLP's three (glow_mix_weights), so light is kept.
//
// Blur chain (glow_down_h / glow_down_v): GLOW_LEVELS 2x downsamples of the input frame, each by
// the 6-tap binomial [1 5 10 10 5 1] / 32 per axis, centred on each 2 x 2 block, 0 outside: round
// and centroid-exact where URP's chain has a 0.87 -> 7 px gap and a box chain is square
// (chain_compare.py). Level l has ceil(size / 2^l) texels, and its texel i is centred on
// full-resolution pixel (i + 0.5) 2^l - 0.5 exactly, whatever the frame's size (glow_level_coords).
// Every level holds light per full-resolution pixel (each filter's taps sum to 1), so a level read
// back bilinearly keeps a point's light.
//
// The glow is gathered at level 1's resolution (half: glow_gather's receivers are level-1 texels)
// and read bilinearly by the composite. A half-resolution receiver grid can't hold a blur finer
// than level 1, so lod is clamped to [1, GLOW_LEVELS] and the input itself is never read (the
// design row's L from level 0 up, narrowed: the near taps at small theta keep level 1's 1.4 px).
// Pre-exposure: the first downsample takes the rays' k (glow_down_h's scale), so the chain and
// the glow hold k times the light, and the composite's scale (1/k) undoes it, as the ray stack.

public static const int GLOW_LEVELS = 6;
public static const int GLOW_TAPS = 16;                     // per sub-family
public static const int GLOW_PROFILE_COUNT = 2 * GLOW_TAPS; // out's logits, then in's
public static const float GLOW_THETA_MIN_DEG = 5.0;         // theta = 5 + 35 sigmoid(z): the
public static const float GLOW_THETA_RANGE_DEG = 35.0;      // oracle's grid, 5..40 degrees
public static const int GLOW_MIX = MIX + 1;                 // pyramid, even rays, odd rays, glow
public typealias GlowMLP = MLP<1, 8, 5>;                    // H -> (3 share logits, theta, beta)

static const float GLOW_FILTER[6] = { 0.03125, 0.15625, 0.3125, 0.3125, 0.15625, 0.03125 };

// d_j = 8 (63 / 8)^(j / 15), px, as literals so every compiler gets the same values.
static const float GLOW_DIST[GLOW_TAPS] = {
    8.000000, 9.179944, 10.533921, 12.087601, 13.870437, 15.916229, 18.263761, 20.957537,
    24.048627, 27.595631, 31.665793, 36.336275, 41.695620, 47.845431, 54.902297, 63.000000 };

// log2 of each level's rms width (levels 1..GLOW_LEVELS, full-resolution px) of a point, the level
// read back bilinearly at full resolution. Calibrated from this chain, fixed before training: the
// same at every sub-pixel phase, rms^2 = 2, 9, 37, 149, 597, 2389 px^2 (v_{l+1} = 4 v_l + 1), the
// centroid exact (test_glow.py test_chain_widths_match_the_calibration).
static const float GLOW_LOG2_WIDTH[GLOW_LEVELS] = {
    0.500000, 1.584963, 2.604727, 3.609584, 4.610794, 5.611096 };

// One horizontal step of the chain: level l + 1's columns from level l (or the input), times
// scale (pre-exposure: k from the input, 1 after). Output size (ceil(w / 2), h).
public float3 glow_down_h<I : IImage>(int2 texel, I src, float scale)
{
    float3 sum = float3(0.0);
    [ForceUnroll]
    for (int t = 0; t < 6; ++t)
        sum += GLOW_FILTER[t] * load_zero(src, int2(2 * texel.x - 2 + t, texel.y));
    return scale * sum;
}

// The vertical step after glow_down_h: output size (w, ceil(h / 2)).
public float3 glow_down_v<I : IImage>(int2 texel, I src)
{
    float3 sum = float3(0.0);
    [ForceUnroll]
    for (int t = 0; t < 6; ++t)
        sum += GLOW_FILTER[t] * load_zero(src, int2(texel.x, 2 * texel.y - 2 + t));
    return sum;
}

// Size of level `level` of a frame of size `full`: ceil(full / 2^level).
public int2 glow_level_size(int2 full, int level)
{
    return (full + (1 << level) - 1) >> level;
}

// Continuous texel coordinates in level `level` (integers are texel centres) of full-resolution
// pixel coordinates p.
public float2 glow_level_coords(float2 p, int level)
{
    return (p + 0.5) / float(1 << level) - 0.5;
}

// The chain as the cone trace reads it: a bilinear tap of level `level` (1..GLOW_LEVELS) at
// that level's texel coordinates p, 0 outside the level. full_size: the frame's size. Training
// keeps each level in a tensor; an engine binds one texture per level.
public interface IGlowChain
{
    public int2 full_size();
    public float3 read(int level, float2 p);
}

// lod (1..GLOW_LEVELS) whose width is `width` px: log2 width linear between the calibrated levels,
// clamped at both ends.
[Differentiable]
public float glow_lod(float width)
{
    float lw = log2(max(width, 1e-6));
    if (lw <= GLOW_LOG2_WIDTH[0])
        return 1.0;
    [ForceUnroll]
    for (int i = 0; i < GLOW_LEVELS - 1; ++i)
    {
        if (lw < GLOW_LOG2_WIDTH[i + 1])
            return float(i + 1) + (lw - GLOW_LOG2_WIDTH[i]) / (GLOW_LOG2_WIDTH[i + 1] - GLOW_LOG2_WIDTH[i]);
    }
    return float(GLOW_LEVELS);
}

// The chain at full-resolution pixel coordinates p and level lod: two bilinear taps, lerped. The
// chain is data (no gradient); lod's fraction carries theta's gradient.
[Differentiable]
public float3 glow_trilinear<C : IGlowChain>(C chain, no_diff float2 p, float lod)
{
    int lo = min(int(no_diff floor(lod)), GLOW_LEVELS - 1);
    float t = lod - float(lo);
    float3 a = no_diff chain.read(lo, no_diff glow_level_coords(p, lo));
    float3 b = no_diff chain.read(lo + 1, no_diff glow_level_coords(p, lo + 1));
    return lerp(a, b, t);
}

// GlowMLP at field height H: (share logit R, G, B, theta's logit, beta).
[Differentiable]
public float[GlowMLP.OUT_SIZE] glow_mlp<P : IParams>(no_diff float H, P params, no_diff int offset)
{
    float x[1] = { H };
    return GlowMLP.eval(params, offset, x);
}

// (theta in degrees, b_out) at field height H: the views and the pre-fit.
[Differentiable]
public float2 glow_shape<P : IParams>(no_diff float H, P params, no_diff int offset)
{
    float z[GlowMLP.OUT_SIZE] = glow_mlp(H, params, offset);
    return float2(GLOW_THETA_MIN_DEG + GLOW_THETA_RANGE_DEG * sigmoid(z[3]), sigmoid(z[4]));
}

// The glow at level-1 texel `texel` (k times the light, as the chain). offset: GlowMLP's start;
// the profile logits follow it (out's GLOW_TAPS, then in's).
[Differentiable]
public float3 glow_gather<C : IGlowChain, P : IParams>(no_diff int2 texel, C chain, P params,
                                                      no_diff int offset)
{
    float2 full = no_diff float2(chain.full_size());
    float2 x = float2(texel) * 2.0 + 0.5;                  // the receiver, full-resolution px
    float2 rel = x - (0.5 * full - 0.5);                    // from the frame centre
    float r = length(rel);
    if (r < 1e-3)
        return float3(0.0);
    float2 dh = rel / r;
    float2 shape = glow_shape(r / length(0.5 * full), params, offset);
    float tan_theta = tan(radians(shape.x));
    float3 sum = float3(0.0);
    [ForceUnroll]
    for (int s = 0; s < 2; ++s)
    {
        float sign = s == 0 ? 1.0 : -1.0;                   // out: the source is nearer the centre
        float z[GLOW_TAPS];
        [ForceUnroll]
        for (int j = 0; j < GLOW_TAPS; ++j)
            z[j] = params.get(offset + GlowMLP.PARAM_COUNT + s * GLOW_TAPS + j);
        float w[GLOW_TAPS] = softmax<GLOW_TAPS>(z);
        float3 fam = float3(0.0);
        [MaxIters(GLOW_TAPS)]
        for (int j = 0; j < GLOW_TAPS; ++j)
        {
            float d = GLOW_DIST[j];
            float rj = r - sign * d;
            if (rj > 0.0)
                fam += (w[j] * (rj / r)) * glow_trilinear(chain, x - (sign * d) * dh,
                                                          glow_lod(d * tan_theta));
        }
        sum += (s == 0 ? shape.y : 1.0 - shape.y) * fam;
    }
    return sum;
}

// The composite's weights with the glow: softmax per channel over (pyramid, even rays, odd rays,
// glow), the first three logits SpikeMLP(uv)'s, the 4th GlowMLP(H)'s share logit. offset:
// SpikeMLP's start in params; glow_offset: GlowMLP's in glow_params (an engine passes one buffer
// twice).
[Differentiable]
public float3[GLOW_MIX] glow_mix_weights<P : IParams, Q : IParams>(no_diff float2 uv,
                                                                  no_diff float H, P params,
                                                                  no_diff int offset,
                                                                  Q glow_params,
                                                                  no_diff int glow_offset)
{
    float x[2] = { uv.x, uv.y };
    float zs[SpikeMLP.OUT_SIZE] = SpikeMLP.eval(params, offset, x);
    float zg[GlowMLP.OUT_SIZE] = glow_mlp(H, glow_params, glow_offset);
    float z[GLOW_MIX * CHANNELS];
    [ForceUnroll]
    for (int c = 0; c < CHANNELS; ++c)
    {
        [ForceUnroll]
        for (int i = 0; i < MIX; ++i)
            z[c * GLOW_MIX + i] = zs[c * MIX + i];
        z[c * GLOW_MIX + MIX] = zg[c];
    }
    return softmax_rgb<GLOW_MIX, GLOW_MIX * CHANNELS>(z);
}

// The final frame with the glow, from its parts: base (the full-resolution level's output), the
// two families' (sum e^{z_k} S'_k, Z) (stack_families) and the half-resolution glow (glow_gather's
// output, read bilinearly). scale: 1 / pre-exposure, for the rays and the glow alike. With the
// glow's share 0 it is spike_composite_stack's arithmetic exactly.
[Differentiable]
public float3 glow_composite<G : IImage, P : IParams, Q : IParams>(
    no_diff int2 texel, no_diff int2 out_size, float3 base, float4 even, float4 odd, G glow,
    P params, no_diff int offset, Q glow_params, no_diff int glow_offset, no_diff float scale)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float H = no_diff length(field_offset(uv, out_size));
    float3 w[GLOW_MIX] = glow_mix_weights(uv, H, params, offset, glow_params, glow_offset);
    float3 g = glow.bilinear(no_diff glow_level_coords(float2(texel), 1));
    return w[0] * base
           + w[1] * (scale * even.rgb) / even.w + w[2] * (scale * odd.rgb) / odd.w
           + w[3] * (scale * g);
}

// glow_composite plus each family's splat sum (decision log 2026-12-05, glow on the splat model
// row): as spike_composite_stack_splat, the splat sums (already carrying each ray's e^{z_k} / Z)
// take their family's mix weight, here the glow-aware w[1], w[2]. Share of the glow 0: the splat
// model's composite.
[Differentiable]
public float3 glow_composite_splat<G : IImage, P : IParams, Q : IParams>(
    no_diff int2 texel, no_diff int2 out_size, float3 base, float4 even, float4 odd, G glow,
    float3 splat_even, float3 splat_odd, P params, no_diff int offset, Q glow_params,
    no_diff int glow_offset, no_diff float scale)
{
    float2 uv = no_diff texel_uv(texel, out_size);
    float H = no_diff length(field_offset(uv, out_size));
    float3 w[GLOW_MIX] = glow_mix_weights(uv, H, params, offset, glow_params, glow_offset);
    float3 g = glow.bilinear(no_diff glow_level_coords(float2(texel), 1));
    return w[0] * base
           + w[1] * ((scale * even.rgb) / even.w + splat_even)
           + w[2] * ((scale * odd.rgb) / odd.w + splat_odd)
           + w[3] * (scale * g);
}

// spike_composite_stack plus the glow, in one pass (the engines).
[Differentiable]
public float3 spike_composite_stack_glow<I : IImage, R : IImageArray, G : IImage, P : IParams,
                                         Q : IParams>(
    no_diff int2 texel, no_diff int2 out_size, I base, R rays, G glow, P params, no_diff int offset,
    Q glow_params, no_diff int glow_offset, no_diff float scale)
{
    float4 f[2] = stack_families(texel, out_size, rays, params, offset);
    return glow_composite(texel, out_size, base.load(texel), f[0], f[1], glow, params, offset,
                          glow_params, glow_offset, scale);
}
