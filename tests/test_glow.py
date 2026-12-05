"""The radial glow (slang/glare.slang glow section, decision log 2026-12-04, the radial glow design
row) via train_glare.slang, before any training. The tests are the design row's:
- the blur chain's level widths match the calibration, its centroid is exact, it keeps light
- on a point source at H = 0.8 with theta = 15 deg, the cone has one peak across the radial line,
  its rms width is within 10 % of d tan(theta) at 12 / 24 / 48 px, it drifts sideways < 0.1 px,
  and it keeps its light to 1 %
- outward light lands away from the frame centre, inward light towards it
- with the glow's share at 0 the composite is ray_bright's exactly, and the composite from
  precomputed parts is the one-pass one
- gradients of theta, beta and the profile logits match finite differences

As in test_spikes.py, every differentiable entry point's first call passes params that require
grad (slangpy 0.43.1 decides from an entry point's first call whether it is differentiable).
"""

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy
import torch
from scipy import ndimage

SLANG_DIR = Path(__file__).parents[1] / "slang"
WIDTH_VAR = (2.0, 9.0, 37.0, 149.0, 597.0, 2389.0)   # calibrated rms^2 per level (glare.slang)
FW, FH = 1920, 1080

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA torch")


@pytest.fixture(scope="module")
def module():
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[SLANG_DIR])
    return spy.Module.load_from_file(device, "train_glare.slang")


def layout(module):
    v, n = module.glow_sizes(), module.glow_mlp_sizes()
    return {"levels": int(v.x), "taps": int(v.y), "profile": int(v.z), "mix": int(v.w),
            "inputs": int(n.x), "hidden": int(n.y), "outputs": int(n.z), "net": int(n.w)}


def logit(p):
    return float(np.log(p / (1 - p)))


def glow_params(module, theta=15.0, b_out_logit=30.0, share_logit=-1.0, profile=None, seed=None):
    """[GlowMLP][profile logits]. seed None: the output layer 0, so theta, b_out and the share are
    the same everywhere (b_out_logit 30: outward only); else random hidden and output weights
    (small) around those biases. profile: the 2 x taps logits (default uniform)."""
    lay = layout(module)
    i, h, o = lay["inputs"], lay["hidden"], lay["outputs"]
    p = torch.zeros(lay["net"] + lay["profile"])
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        p[:i * h + h] = torch.randn(i * h + h, generator=g)
        p[i * h + h:i * h + h + h * o] = 0.3 * torch.randn(h * o, generator=g)
    p[lay["net"] - o:lay["net"]] = torch.tensor(
        [share_logit] * 3 + [logit((theta - 5.0) / 35.0), b_out_logit])
    if profile is not None:
        p[lay["net"]:] = torch.as_tensor(profile, dtype=torch.float32)
    return p.cuda().requires_grad_(True)


def chain(module, src, k=1.0):
    out, a = [], src
    for lvl in range(layout(module)["levels"]):
        h, w = a.shape[:2]
        a = module.glow_down_h_pass(texel=spy.grid((h, (w + 1) // 2)), src=a,
                                    scale=k if lvl == 0 else 1.0)
        a = module.glow_down_v_pass(texel=spy.grid(((h + 1) // 2, (w + 1) // 2)), src=a)
        out.append(a)
    return out


def gather(module, src, params):
    h, w = src.shape[:2]
    c = chain(module, src)
    return module.glow_gather_pass(texel=spy.grid(((h + 1) // 2, (w + 1) // 2)), l1=c[0], l2=c[1],
                                   l3=c[2], l4=c[3], l5=c[4], l6=c[5], full=spy.int2(w, h),
                                   params=params, offset=0)


def to_full(g, lo, n):
    """The half-resolution glow's channel 1 read back bilinearly (glare.slang glow_composite) on
    the n x n window of full-resolution pixels starting at lo = (x, y)."""
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    a = g.detach().cpu().numpy()[..., 1].astype(np.float64)
    return ndimage.map_coordinates(a, [(yy + lo[1] + 0.5) / 2 - 0.5, (xx + lo[0] + 0.5) / 2 - 0.5],
                                   order=1, mode="nearest")


def centre():
    return np.array([(FW - 1) / 2, (FH - 1) / 2])


def point_at(H, angle_deg=30.0):
    c = centre()
    return np.round(c + H * np.hypot(FW / 2, FH / 2)
                    * np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))]))


def impulse(p):
    img = torch.zeros(FH, FW, 3, device="cuda")
    img[int(p[1]), int(p[0])] = 1.0
    return img


@needs_cuda
def test_sizes(module):
    lay = layout(module)
    assert (lay["inputs"], lay["hidden"], lay["outputs"], lay["net"]) == (1, 8, 5, 61)
    assert (lay["levels"], lay["taps"], lay["profile"], lay["mix"]) == (6, 16, 32, 4)
    assert lay["net"] + lay["profile"] == 93          # the design row's 93 new parameters


@needs_cuda
@pytest.mark.parametrize("phase", [(0, 0), (1, 0), (3, 5), (17, 42), (63, 1)])
def test_chain_widths_match_the_calibration(module, phase):
    """Every level of a point, read back bilinearly at full resolution: rms within 2 % of the
    calibration, centroid within 0.05 px, light kept (512 px frame: no border)."""
    n = 512
    img = torch.zeros(n, n, 3, device="cuda")
    x0, y0 = 224 + phase[0], 224 + phase[1]
    img[y0, x0] = 1.0
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    for lvl, m in enumerate(chain(module, img), 1):
        a = m.cpu().numpy()[..., 1].astype(np.float64)
        s = 2 ** lvl
        up = ndimage.map_coordinates(a, [(yy + .5) / s - .5, (xx + .5) / s - .5], order=1,
                                     mode="constant")
        t = up.sum()
        cx, cy = (up * xx).sum() / t, (up * yy).sum() / t
        rms = np.sqrt((up * (xx - cx) ** 2).sum() / t)
        assert abs(rms / np.sqrt(WIDTH_VAR[lvl - 1]) - 1) < 0.02, (lvl, rms)
        assert abs(cx - x0) < 0.05 and abs(cy - y0) < 0.05, (lvl, cx - x0, cy - y0)
        assert abs(t - 1) < 1e-4, (lvl, t)


@needs_cuda
def test_chain_sizes_are_ceil_halves(module):
    img = torch.zeros(1080, 1920, 3, device="cuda")
    sizes = [tuple(m.shape[:2]) for m in chain(module, img)]
    assert sizes == [(540, 960), (270, 480), (135, 240), (68, 120), (34, 60), (17, 30)]


@needs_cuda
def test_cone_on_a_point_at_the_edge(module):
    """H = 0.8, theta 15 deg, outward only, uniform profile: across the radial line at 12 / 24 /
    48 px from the source one peak, rms within 10 % of d tan(theta), drift < 0.1 px; light 1 +- 1 %."""
    src = point_at(0.8)
    theta = np.radians(15.0)
    g = gather(module, impulse(src), glow_params(module))
    n = 192
    lo = (src - n / 2).astype(int)
    full = to_full(g, lo, n)
    assert abs(full.sum() - 1) < 0.01, full.sum()
    dh = (src - centre()) / np.hypot(*(src - centre()))
    nh = np.array([-dh[1], dh[0]])
    for rho in (12, 24, 48):
        t = np.arange(-2.5 * rho * np.tan(theta), 2.5 * rho * np.tan(theta) + 1e-9, 0.25)
        p = src + rho * dh - lo
        prof = ndimage.map_coordinates(full, [p[1] + t * nh[1], p[0] + t * nh[0]], order=1)
        peaks = (ndimage.maximum_filter1d(prof, 9) == prof) & (prof > 0.1 * prof.max())
        rms = np.sqrt((prof * t ** 2).sum() / prof.sum())
        drift = (prof * t).sum() / prof.sum()
        assert peaks.sum() == 1, (rho, np.nonzero(peaks))
        assert abs(rms / (rho * np.tan(theta)) - 1) < 0.10, (rho, rms)
        assert abs(drift) < 0.1, (rho, drift)


@needs_cuda
@pytest.mark.parametrize("b_out_logit, outward", [(30.0, True), (-30.0, False)])
def test_outward_light_lands_away_from_the_centre(module, b_out_logit, outward):
    src = point_at(0.6, angle_deg=200.0)
    g = gather(module, impulse(src), glow_params(module, b_out_logit=b_out_logit))
    n = 192
    lo = (src - n / 2).astype(int)
    full = to_full(g, lo, n)
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    c = np.array([(full * xx).sum(), (full * yy).sum()]) / full.sum() + lo
    r_glow, r_src = np.hypot(*(c - centre())), np.hypot(*(src - centre()))
    assert (r_glow > r_src + 10) if outward else (r_glow < r_src - 10), (r_glow, r_src)


def spike_params(module, seed=2):
    """[SpikeMLP][profile logits][RayMLP][BrightMLP], random, mix biases as test_spikes.py."""
    s = int(module.spike_mlp_sizes().w)
    count = int(module.spike_sizes().w)
    r, b = int(module.ray_mlp_sizes().w), int(module.bright_mlp_sizes().w)
    p = torch.randn(s + count + r + b, generator=torch.Generator().manual_seed(seed)) * 0.5
    p[s - 9:s] = torch.tensor([0.5, -0.5, -1.0] * 3)
    return p.cuda().requires_grad_(True), s


def ray_stack(module, img, params, profile):
    h, w = img.shape[:2]
    last = []
    for k in range(14):
        s = img
        for stage in range(3):
            s = module.streak_pass(texel=spy.grid((h, w)), src=s, params=params, profile=profile,
                                   ray=k, stage=stage, scale=1.0)
        last.append(s)
    return torch.stack(last)


@needs_cuda
def test_share_zero_is_ray_bright_and_parts_match_one_pass(module):
    h, w = 160, 200
    params, profile = spike_params(module)
    img = torch.zeros(h, w, 3, device="cuda")
    img[30, 40] = 1.0
    img[120, 170] = 2.0
    base = torch.rand(h, w, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    base.requires_grad_(True)
    rays = ray_stack(module, img, params, profile)
    glow = torch.rand(h // 2, w // 2, 3, device="cuda").requires_grad_(True)
    grid, size, = spy.grid((h, w)), spy.int2(w, h)

    def one_pass(gp):
        return module.spike_stack_glow_pass(texel=grid, out_size=size, base=base, rays=rays,
                                            glow=glow, params=params, offset=0, glow_params=gp,
                                            glow_offset=0, scale=1.0)

    want = module.spike_stack_pass(texel=grid, out_size=size, base=base, rays=rays, params=params,
                                   offset=0, scale=1.0).detach()
    off = one_pass(glow_params(module, share_logit=-1e30)).detach()
    torch.testing.assert_close(off, want, rtol=0, atol=0)

    gp = glow_params(module, share_logit=-2.0, seed=3)
    fused = one_pass(gp).detach()
    with torch.no_grad():
        fam = [module.stack_family_pass(texel=grid, out_size=size, rays=rays, params=params,
                                        offset=0, family=f) for f in (0, 1)]
    parts = module.glow_composite_pass(texel=grid, out_size=size, base=base.detach(), even=fam[0],
                                       odd=fam[1], glow=glow, params=params.detach(), offset=0,
                                       glow_params=gp, glow_offset=0, scale=1.0).detach()
    torch.testing.assert_close(parts, fused, rtol=1e-6, atol=1e-6 * fused.abs().max().item())
    assert (fused - want).abs().max() > 1e-3, "the glow's share should change the frame"


@needs_cuda
def test_glow_composite_splat(module):
    """glow_composite_splat (decision log 2026-12-05, glow on the splat model row): with zero splat
    sums it is glow_composite (to float32 round-off); with the glow's share 0 it is the splat model's composite
    (spike_stack_splat_pass); and each family's splat sum enters with that family's glow-aware mix
    weight (glow_mix_pass's w[1], w[2])."""
    h, w = 160, 200
    params, profile = spike_params(module)
    img = torch.zeros(h, w, 3, device="cuda")
    img[30, 40] = 1.0
    img[120, 170] = 2.0
    gen = torch.Generator("cuda").manual_seed(1)
    base = torch.rand(h, w, 3, device="cuda", generator=gen)
    rays = ray_stack(module, img, params, profile)
    glow = torch.rand(h // 2, w // 2, 3, device="cuda", generator=gen).requires_grad_(True)
    se = torch.rand(h, w, 3, device="cuda", generator=gen)
    so = torch.rand(h, w, 3, device="cuda", generator=gen)
    zero = torch.zeros_like(se)
    grid, size = spy.grid((h, w)), spy.int2(w, h)
    with torch.no_grad():
        fam = [module.stack_family_pass(texel=grid, out_size=size, rays=rays, params=params,
                                        offset=0, family=f) for f in (0, 1)]

    def composite(gp, e, o):
        return module.glow_composite_splat_pass(
            texel=grid, out_size=size, base=base, even=fam[0], odd=fam[1], glow=glow,
            splat_even=e, splat_odd=o, params=params.detach(), offset=0, glow_params=gp,
            glow_offset=0, scale=1.0).detach()

    gp = glow_params(module, share_logit=-2.0, seed=3)
    got = composite(gp, zero, zero)
    want = module.glow_composite_pass(texel=grid, out_size=size, base=base, even=fam[0],
                                      odd=fam[1], glow=glow, params=params.detach(), offset=0,
                                      glow_params=gp, glow_offset=0, scale=1.0).detach()
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)   # + 0 can change fma contraction

    off = composite(glow_params(module, share_logit=-1e30), se, so)
    splat = module.spike_stack_splat_pass(texel=grid, out_size=size,
                                          base=base.clone().requires_grad_(True), rays=rays,
                                          splat_even=se.clone().requires_grad_(True),
                                          splat_odd=so.clone().requires_grad_(True),
                                          params=params, offset=0, scale=1.0).detach()
    torch.testing.assert_close(off, splat, rtol=1e-6, atol=1e-6 * splat.abs().max().item())

    added = (composite(gp, se, so) - got).cpu().numpy().astype(np.float64)
    yy, xx = np.mgrid[:h, :w]
    uv_np = np.stack([(xx + 0.5) / w, (yy + 0.5) / h], -1).reshape(-1, 2)
    H = np.linalg.norm((uv_np - 0.5) * [w, h], axis=1) / np.linalg.norm([w / 2, h / 2])
    uv = torch.tensor(uv_np, dtype=torch.float32, device="cuda")
    Ht = torch.tensor(H, dtype=torch.float32, device="cuda")
    for c in range(3):
        m = module.glow_mix_pass(uv=uv, H=Ht, params=params.detach(), offset=0, glow_params=gp,
                                 glow_offset=0, channel=c).detach().cpu().numpy().astype(np.float64)
        expect = (m[:, 1] * se[..., c].cpu().numpy().ravel()
                  + m[:, 2] * so[..., c].cpu().numpy().ravel())
        assert np.allclose(added[..., c].ravel(), expect, rtol=1e-4, atol=1e-6)


@needs_cuda
def test_gradients_match_finite_differences(module):
    """d(sum weight * glow) / d(theta's logit, beta, three profile logits), central differences in
    float64 of float32 sums: 2 % (the trilinear lod is piecewise linear in log width)."""
    h, w = 256, 320
    img = torch.zeros(h, w, 3, device="cuda")
    for x, y, v in ((30, 20, 1.0), (290, 230, 2.0), (250, 40, 1.5), (60, 200, 0.7)):
        img[y, x] = v
    gen = torch.Generator().manual_seed(5)
    profile = torch.randn(32, generator=gen) * 0.5
    params = glow_params(module, theta=17.0, b_out_logit=0.4, share_logit=0.0, profile=profile,
                         seed=4)
    weight = torch.rand(h // 2, w // 2, 3, generator=gen).cuda()
    c = chain(module, img)

    def loss(p):
        g = module.glow_gather_pass(texel=spy.grid((h // 2, w // 2)), l1=c[0], l2=c[1], l3=c[2],
                                    l4=c[3], l5=c[4], l6=c[5], full=spy.int2(w, h), params=p,
                                    offset=0)
        return (g * weight).sum()

    loss(params).backward()
    grad = params.grad.cpu().numpy()
    n = layout(module)["net"]
    for i, eps in ((n - 2, 1e-2), (n - 1, 1e-2), (n + 0, 1e-2), (n + 7, 1e-2), (n + 20, 1e-2)):
        p = params.detach().clone()
        p[i] += eps
        up = float(loss(p.requires_grad_(True)))
        p = params.detach().clone()
        p[i] -= eps
        down = float(loss(p.requires_grad_(True)))
        fd = (up - down) / (2 * eps)
        assert abs(grad[i] - fd) <= 0.02 * abs(fd) + 1e-6, (i, grad[i], fd)
