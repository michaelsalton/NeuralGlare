"""Analytic ray splats (slang/glare.slang splat section, decision log 2026-11-30) via
train_glare.slang: a line carries its streak ray's light (to ~1 %: pixels sample it at their
centres along the ray), sits at mu(d) with width sigma(d) across, the selection weight picks lone
bright pixels only, and the line's gradient matches finite differences.

As in test_spikes.py, every splat_line_pass call passes line parameters that require grad
(slangpy 0.43.1 decides from an entry point's first call whether it is differentiable).
"""

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy
import torch

SLANG_DIR = Path(__file__).parents[1] / "slang"
B = 66                                  # window half-size around the source (>= what a line reaches)
LP = (0.3, 0.2, float(np.log(0.4)), 0.1)   # a, b, a', b': off-centre, tilted, widening

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA torch")


@pytest.fixture(scope="module")
def module():
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[SLANG_DIR])
    return spy.Module.load_from_file(device, "train_glare.slang")


def window():
    o = torch.arange(-B, B + 1, device="cuda")
    dy, dx = torch.meshgrid(o, o, indexing="ij")
    return torch.stack([dx, dy], -1).float().contiguous()


def profile(seed=0):
    """Random streak profile logits (both families, every pass): the splat must follow any profile."""
    return torch.tensor(np.random.default_rng(seed).normal(size=24), dtype=torch.float32, device="cuda")


def line(module, ray, lp=LP, logits=None):
    off = window()
    t = torch.tensor(lp, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    t.requires_grad_(True)
    v = module.splat_line_pass(off=off, ray=ray, lp=t, params=profile() if logits is None else logits,
                               profile=0)
    return v, t, off


def streak_weights(logits, family):
    """The streak's light at integer distance d: one softmax weight per base-4 digit (glare.slang)."""
    z = logits.cpu().numpy().reshape(2, 3, 4)[family]
    c = np.exp(z - z.max(1, keepdims=True))
    c /= c.sum(1, keepdims=True)
    return np.array([c[0][d % 4] * c[1][(d // 4) % 4] * c[2][d // 16] for d in range(64)])


@needs_cuda
def test_sizes(module):
    v = module.line_mlp_sizes()
    assert (int(v.x), int(v.z)) == (3, 4)
    s = module.splat_sizes()
    assert int(s.x) == 64 and B ** 2 >= int(s.x) ** 2 + int(s.y) ** 2   # the window holds a line


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1, 4, 9])
def test_wide_line_mlp_matches_numpy(module, ray):
    """line_params_wide_pass is mlp.slang's MLP<3, 32, 4> (leaky ReLU 0.01) on (e.v, n.v, family)
    (decision log 2026-12-06, wider LineMLP row)."""
    v = module.line_mlp_wide_sizes()
    n_in, hidden, n_out, count = int(v.x), int(v.y), int(v.z), int(v.w)
    assert (n_in, hidden, n_out) == (3, 32, 4)
    rng = np.random.default_rng(ray)
    p = rng.normal(0.0, 0.5, count).astype(np.float32)
    field = rng.uniform(-1.0, 1.0, (16, 2)).astype(np.float32)
    o = n_in * hidden + hidden
    w1, b1 = p[:n_in * hidden].reshape(hidden, n_in), p[n_in * hidden:o]
    w2, b2 = p[o:o + hidden * n_out].reshape(n_out, hidden), p[o + hidden * n_out:]
    a = ray * np.pi / 7                                              # glare.slang RAY_DIRS
    e, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    x = np.stack([field @ e, field @ n, np.full(16, 1.0 if ray % 2 == 0 else -1.0)], 1)
    h = x @ w1.T + b1
    want = np.where(h > 0, h, 0.01 * h) @ w2.T + b2
    got = module.line_params_wide_pass(v=torch.from_numpy(field).cuda(), params=torch.from_numpy(p).cuda(),
                                       offset=0, ray=ray)
    np.testing.assert_allclose(got.cpu().numpy(), want, rtol=1e-5, atol=1e-5)


def numpy_line_mlp(p, field, ray, n_in, hidden, n_out):
    """mlp.slang's MLP<n_in, hidden, n_out> (leaky ReLU 0.01) on (e.v, n.v, family), flat params
    laid out w1 (hidden x n_in), b1, w2 (n_out x hidden), b2."""
    o = n_in * hidden + hidden
    w1, b1 = p[:n_in * hidden].reshape(hidden, n_in), p[n_in * hidden:o]
    w2, b2 = p[o:o + hidden * n_out].reshape(n_out, hidden), p[o + hidden * n_out:]
    a = ray * np.pi / 7                                              # glare.slang RAY_DIRS
    e, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    x = np.stack([field @ e, field @ n, np.full(len(field), 1.0 if ray % 2 == 0 else -1.0)], 1)
    h = x @ w1.T + b1
    return np.where(h > 0, h, 0.01 * h) @ w2.T + b2


def rgb_from_grey(p, n_in, hidden):
    """LineRGBMLP params from LineMLPWide params p: the hidden layer copied, the output rows and
    biases repeated per channel (channel-major), so every channel starts as the grey line
    (decision log 2026-12-06, splat line per colour channel row: the init)."""
    o = n_in * hidden + hidden
    w2, b2 = p[o:o + hidden * 4].reshape(4, hidden), p[o + hidden * 4:]
    return np.concatenate([p[:o], np.tile(w2, (3, 1)).ravel(), np.tile(b2, 3)]).astype(np.float32)


def rgb_line(module, field, p, ray, channel):
    """line_params_rgb_pass with params that require grad (the entry point's first call must be
    differentiable)."""
    t = torch.from_numpy(np.ascontiguousarray(p)).cuda().requires_grad_(True)
    return module.line_params_rgb_pass(v=torch.from_numpy(field).cuda(), params=t, offset=0, ray=ray,
                                       channel=channel)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1, 4, 9])
def test_rgb_line_mlp_matches_numpy(module, ray):
    """line_params_rgb_pass is MLP<3, 32, 12>, channel c reading outputs 4c .. 4c + 3."""
    v = module.line_mlp_rgb_sizes()
    n_in, hidden, n_out, count = int(v.x), int(v.y), int(v.z), int(v.w)
    assert (n_in, hidden, n_out) == (3, 32, 12)
    assert count == n_in * hidden + hidden + hidden * n_out + n_out
    rng = np.random.default_rng(10 + ray)
    p = rng.normal(0.0, 0.5, count).astype(np.float32)
    field = rng.uniform(-1.0, 1.0, (16, 2)).astype(np.float32)
    want = numpy_line_mlp(p, field, ray, n_in, hidden, n_out)
    for c in range(3):
        got = rgb_line(module, field, p, ray, c).detach().cpu().numpy()
        np.testing.assert_allclose(got, want[:, 4 * c:4 * c + 4], rtol=1e-5, atol=1e-5)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 5, 13])
def test_rgb_init_copy_reproduces_grey(module, ray):
    """The init (rgb_from_grey) gives every channel LineMLPWide's line: stage 2 starts at the
    current best."""
    v = module.line_mlp_wide_sizes()
    n_in, hidden, count = int(v.x), int(v.y), int(v.w)
    rng = np.random.default_rng(20 + ray)
    p = rng.normal(0.0, 0.5, count).astype(np.float32)
    field = rng.uniform(-1.0, 1.0, (64, 2)).astype(np.float32)
    grey = module.line_params_wide_pass(v=torch.from_numpy(field).cuda(),
                                        params=torch.from_numpy(p).cuda(), offset=0, ray=ray)
    q = rgb_from_grey(p, n_in, hidden)
    assert q.size == int(module.line_mlp_rgb_sizes().w)
    for c in range(3):
        got = rgb_line(module, field, q, ray, c).detach().cpu().numpy()
        np.testing.assert_allclose(got, grey.cpu().numpy(), rtol=1e-6, atol=1e-6)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 2, 7])
def test_rgb_lines_keep_each_channels_light(module, ray):
    """Three channels' lines (each its own offset and width, drawn with splat_line_w_pass) carry
    the same light, the flat curve's 1: moving or widening a channel's line moves its light, never
    makes any. Exact across the ray (the cell-integrated Gaussian), so 1e-3 on an axis-aligned ray;
    on a diagonal one, pixels sample the curve at their centres along the ray (as
    test_line_carries_its_streak_rays_light), up to 1.6 % with a flat curve: 2 %."""
    off = window()
    w = torch.full((*off.shape[:2], 2), 1.0 / 64, device="cuda")      # a flat along-ray curve
    ow = torch.cat([off, w], -1).contiguous()
    lps = [LP, (-0.4, 0.5, float(np.log(0.7)), 0.2), (1.1, -0.3, float(np.log(1.3)), -0.1)]
    total = []
    for lp in lps:
        t = torch.tensor(lp, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
        v = module.splat_line_w_pass(ow=ow.clone().requires_grad_(True), ray=ray, lp=t.requires_grad_(True))
        total.append(v.sum().item())
    assert total == pytest.approx([1.0] * 3, rel=1e-3 if ray % 7 == 0 else 0.02)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 3])
def test_rgb_line_params_gradient_matches_finite_difference(module, ray):
    """line_params_rgb_pass's backward: d/dparams against central differences, per channel, on a
    hidden weight (shared by the channels) and on output rows (each channel's own)."""
    v = module.line_mlp_rgb_sizes()
    n_in, hidden, count = int(v.x), int(v.y), int(v.w)
    rng = np.random.default_rng(30 + ray)
    p = rng.normal(0.0, 0.5, count).astype(np.float32)
    field = torch.from_numpy(rng.uniform(-1.0, 1.0, (32, 2)).astype(np.float32)).cuda()
    weight = torch.linspace(0.5, 1.5, 32 * 4, device="cuda").reshape(32, 4)
    o = n_in * hidden + hidden
    for c in range(3):
        def f(t, c=c):
            return (module.line_params_rgb_pass(v=field, params=t, offset=0, ray=ray, channel=c)
                    * weight).sum()

        t = torch.from_numpy(p).cuda().requires_grad_(True)
        f(t).backward()
        g = t.grad.cpu().numpy()
        own = o + 4 * c * hidden                                       # channel c's first w2 row
        other = o + 4 * ((c + 1) % 3) * hidden
        assert np.all(g[other:other + 4 * hidden] == 0), "another channel's rows got a gradient"
        h = 1e-2
        with torch.no_grad():
            for i in (1, n_in * hidden + 2, own, own + hidden + 5, count - 12 + 4 * c + 3):
                e = torch.zeros(count, device="cuda")
                e[i] = h
                pt = torch.from_numpy(p).cuda()
                fd = (f(pt + e) - f(pt - e)) / (2 * h)
                assert np.isclose(g[i], fd.item(), rtol=2e-2, atol=1e-4), (c, i)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1, 4, 9])
def test_line_carries_its_streak_rays_light(module, ray):
    v, _, _ = line(module, ray)
    assert v.sum().item() == pytest.approx(1.0, abs=0.01)   # the streak's weights sum to 1


@needs_cuda
def test_light_per_distance_is_the_streaks(module):
    """Summed across the ray, the light between d - 1/2 and d + 1/2 is the streak's weight at d
    (the linear join keeps each integer sample's share), for an axis-aligned ray."""
    logits = profile(3)
    v, _, off = line(module, 0, logits=logits)
    v, off = v.detach().cpu().numpy(), off.cpu().numpy()
    per_d = np.array([v[off[..., 0] == d].sum() for d in range(64)])
    want = streak_weights(logits, 0)
    assert np.allclose(per_d[1:63], want[1:63], rtol=0.02, atol=1e-6)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 3, 8])
def test_table_line_with_the_streaks_weights_is_the_line(module, ray):
    """splat_line_table with a table of the streak's own W_f (both families) draws splat_line's
    line (the along-ray profile oracle's control, decision log 2026-12-04)."""
    logits = profile(5)
    want, _, off = line(module, ray, logits=logits)
    table = torch.tensor(np.concatenate([streak_weights(logits, 0), streak_weights(logits, 1)]),
                         dtype=torch.float32, device="cuda")
    lp = torch.tensor(LP, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    got = module.splat_line_table_pass(off=off, ray=ray, lp=lp.requires_grad_(True), table=table)
    assert np.allclose(got.detach().cpu().numpy(), want.detach().cpu().numpy(), rtol=1e-5, atol=1e-9)


CURVE = (-0.84, -0.27, 0.14, -0.38)     # (b, g) even, odd: about the lens fit (S2, 2026-12-04)


def curve_table(module, logits, curve):
    fam, d = torch.meshgrid(torch.arange(2, device="cuda", dtype=torch.int32),
                            torch.arange(64, device="cuda", dtype=torch.int32), indexing="ij")
    return module.along_curve_pass(family=fam.contiguous(), d=d.contiguous(), params=logits,
                                   profile=0, curve=curve)


@needs_cuda
def test_curve_is_the_streaks_near_part_and_a_scaled_smooth_far_part(module):
    logits = profile(7)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    got = curve_table(module, logits, curve).detach().cpu().numpy()
    for f in (0, 1):
        w = streak_weights(logits, f)
        d = np.arange(9, 64)
        s = np.exp(CURVE[2 * f] * np.log(d) + CURVE[2 * f + 1] * np.log(d) ** 2)
        want = np.concatenate([w[:9], s * w[9:].sum() / s.sum()])
        assert np.allclose(got[f], want, rtol=1e-5)
        assert got[f].sum() == pytest.approx(w.sum(), rel=1e-5)          # each ray keeps its light


@needs_cuda
@pytest.mark.parametrize("ray", [1, 6])
def test_gathered_line_is_the_table_line(module, ray):
    """splat_line_w with w0, w1 gathered per element at splat_d0 (train_splat.py curve path) draws
    splat_line_table's line for the same table."""
    logits = profile(7)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    table = curve_table(module, logits, curve).detach()
    off = window()
    lp = torch.tensor(LP, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    want = module.splat_line_table_pass(off=off, ray=ray, lp=lp.clone().requires_grad_(True),
                                        table=table.reshape(-1).contiguous())
    pad = torch.nn.functional.pad(table, (1, 1))[ray % 2]              # index 0: d = -1, 65: d = 64
    d0 = module.splat_d0_pass(off=off, ray=ray).long()
    w = torch.stack([pad[(d0 + k).clamp(0, 65)] for k in (1, 2)], -1)
    ow = torch.cat([off, w], -1).contiguous().requires_grad_(True)
    got = module.splat_line_w_pass(ow=ow, ray=ray, lp=lp.clone().requires_grad_(True))
    assert np.allclose(got.detach().cpu().numpy(), want.detach().cpu().numpy(), rtol=1e-6, atol=1e-12)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 3])
def test_line_w_gradient_matches_finite_difference(module, ray):
    """splat_line_w_pass's backward (the pass whose arguments overflowed Vulkan's push constants):
    d/dw0, d/dw1 and d/dlp against central differences, on a window around the source."""
    off = window()
    # LP's mu = a + b d / 16 is exactly 0.5 at d = 16, where an erf_as argument is exactly 0 and
    # autodiff's abs'(0) = sign(0) = 0 drops erf's slope there (measure zero for trained weights):
    # nudged off that coincidence
    lp = torch.tensor((0.31, 0.17) + LP[2:], dtype=torch.float32, device="cuda")
    lp = lp.expand(*off.shape[:2], 4).contiguous()
    w = torch.rand(*off.shape[:2], 2, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    weight = torch.linspace(0.5, 1.5, off.shape[0] * off.shape[1], device="cuda").reshape(off.shape[:2])

    def f(ow, lp):
        return (module.splat_line_w_pass(ow=ow, ray=ray, lp=lp) * weight).sum()

    ow = torch.cat([off, w], -1).contiguous().requires_grad_(True)
    lpg = lp.clone().requires_grad_(True)
    f(ow, lpg).backward()
    assert torch.all(ow.grad[..., :2] == 0), "off got a gradient"
    h = 1e-3
    with torch.no_grad():
        for c in (2, 3):
            e = torch.zeros_like(ow)
            e[..., c] = h
            fd = (f(ow + e, lp) - f(ow - e, lp)) / (2 * h)
            assert np.isclose(ow.grad[..., c].sum().item(), fd.item(), rtol=2e-2, atol=1e-6)
        for c in range(4):
            e = torch.zeros_like(lp)
            e[..., c] = h
            fd = (f(ow.detach(), lp + e) - f(ow.detach(), lp - e)) / (2 * h)
            assert np.isclose(lpg.grad[..., c].sum().item(), fd.item(), rtol=2e-2, atol=1e-6)


@needs_cuda
def test_line_gradient_on_a_pixel_edge(module):
    """With LP, mu = a + b d / 16 is exactly 0.5 at d = 16, so on ray 0 the pixels (16, 0) and
    (16, 1) put an erf_as argument at exactly 0: its hand-written derivative keeps erf's slope
    there (autodiff through abs gave 0, and d/da was off by 0.5 at those pixels)."""
    off = window()
    lp = torch.tensor(LP, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    ow = torch.cat([off, torch.full((*off.shape[:2], 2), 0.5, device="cuda")], -1).contiguous()
    lpg = lp.clone().requires_grad_(True)
    module.splat_line_w_pass(ow=ow, ray=0, lp=lpg).sum().backward()
    h = 1e-3
    e = torch.zeros_like(lp)
    e[..., 0] = h
    with torch.no_grad():
        fd = (module.splat_line_w_pass(ow=ow, ray=0, lp=lp + e)
              - module.splat_line_w_pass(ow=ow, ray=0, lp=lp - e)) / (2 * h)
    i, j = B, B + 16
    for di in (0, 1):
        assert abs(lpg.grad[i + di, j, 0].item() - fd[i + di, j].item()) < 1e-3
    assert (lpg.grad[..., 0] - fd).abs().max().item() < 1e-3


@needs_cuda
def test_curve_gradient_matches_finite_difference(module):
    logits, h = profile(7), 1e-3
    weight = torch.linspace(0.5, 1.5, 128, device="cuda").reshape(2, 64)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    (curve_table(module, logits, curve) * weight).sum().backward()
    for i in range(4):
        f = []
        for s in (-h, h):
            c = torch.tensor(CURVE, dtype=torch.float32, device="cuda")
            c[i] += s
            with torch.no_grad():
                f.append((curve_table(module, logits, c.requires_grad_(True)) * weight).sum().item())
        assert curve.grad[i].item() == pytest.approx((f[1] - f[0]) / (2 * h), rel=0.02, abs=1e-5)


# ---- the splat light budget (decision log 2026-12-07): f_c(d) = e^{a_c} (max(d, 9) / 16)^alpha
LIGHT_D0, LIGHT_A_MAX = 9, 1.0


def numpy_light_factor(a, alpha, d):
    return np.exp(a + alpha * np.log(np.maximum(d, LIGHT_D0) / 16.0))


def light_pass(module, field, p, ray):
    t = torch.from_numpy(np.ascontiguousarray(p)).cuda().requires_grad_(True)
    return module.splat_light_pass(v=torch.from_numpy(field).cuda(), params=t, offset=0, ray=ray)


def light_added(module, al, family, logits, curve):
    """splat_light_added_pass for rows of al = (a, alpha), with al and curve requiring grad."""
    al = torch.as_tensor(np.asarray(al, dtype=np.float32)).cuda().reshape(-1, 2).contiguous()
    fam = torch.full((al.shape[0],), family, dtype=torch.int32, device="cuda")
    return module.splat_light_added_pass(al=al.requires_grad_(True), family=fam, params=logits, profile=0,
                                         curve=curve)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1, 4, 9])
def test_splat_light_mlp_matches_numpy(module, ray):
    """splat_light_pass is MLP<3, 8, 4> on line_input, the colour scales a_c bounded by
    A_MAX tanh(./A_MAX) and the exponent alpha left raw."""
    v = module.splat_light_sizes()
    n_in, hidden, n_out, count = int(v.x), int(v.y), int(v.z), int(v.w)
    assert (n_in, hidden, n_out) == (3, 8, 4)
    assert count == n_in * hidden + hidden + hidden * n_out + n_out
    rng = np.random.default_rng(40 + ray)
    p = rng.normal(0.0, 1.0, count).astype(np.float32)
    field = rng.uniform(-1.0, 1.0, (16, 2)).astype(np.float32)
    raw = numpy_line_mlp(p, field, ray, n_in, hidden, n_out)
    want = np.concatenate([LIGHT_A_MAX * np.tanh(raw[:, :3] / LIGHT_A_MAX), raw[:, 3:]], 1)
    assert np.abs(raw[:, :3]).max() > LIGHT_A_MAX                     # the bound is exercised
    got = light_pass(module, field, p, ray).detach().cpu().numpy()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@needs_cuda
def test_zero_light_net_is_the_current_splat(module):
    """Zero output weights and biases (the init): a_c = alpha = 0, so f = 1 at every distance and
    no light is added, whatever the hidden layer."""
    v = module.splat_light_sizes()
    n_in, hidden, count = int(v.x), int(v.y), int(v.w)
    rng = np.random.default_rng(50)
    p = rng.normal(0.0, 1.0, count).astype(np.float32)
    p[n_in * hidden + hidden:] = 0.0
    field = rng.uniform(-1.0, 1.0, (16, 2)).astype(np.float32)
    for ray in (0, 7):
        assert np.all(light_pass(module, field, p, ray).detach().cpu().numpy() == 0.0)
    d = torch.arange(64, dtype=torch.int32, device="cuda")
    al = torch.zeros(64, 2, device="cuda").requires_grad_(True)
    assert torch.all(module.splat_light_factor_pass(al=al, d=d) == 1.0)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    for f in (0, 1):
        assert torch.all(light_added(module, [0.0, 0.0], f, profile(7), curve) == 0.0)


@needs_cuda
def test_light_factor_matches_numpy(module):
    rng = np.random.default_rng(51)
    al = rng.uniform(-1.0, 1.0, (64, 2)).astype(np.float32)
    d = np.arange(64)
    got = module.splat_light_factor_pass(al=torch.from_numpy(al).cuda().requires_grad_(True),
                                         d=torch.from_numpy(d.astype(np.int32)).cuda())
    want = numpy_light_factor(al[:, 0], al[:, 1], d)
    np.testing.assert_allclose(got.detach().cpu().numpy(), want, rtol=1e-5)
    one = torch.tensor([[0.3, -0.7]], device="cuda").expand(64, 2).contiguous()
    got = module.splat_light_factor_pass(al=one, d=torch.from_numpy(d.astype(np.int32)).cuda()).cpu().numpy()
    assert np.all(got[:LIGHT_D0] == got[LIGHT_D0]) and got[LIGHT_D0 + 1] < got[LIGHT_D0]  # flat near part


@needs_cuda
def test_light_added_is_the_curves_weighted_factor(module):
    """splat_light_added = sum_d W_f(d) (f(d) - 1) with W_f the along-ray curve: the light the
    factor adds to one ray, per unit of the source's ray light."""
    logits = profile(7)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    table = curve_table(module, logits, curve).detach().cpu().numpy()
    al = np.array([[0.4, -0.3], [-0.5, 0.6], [0.1, 0.0]], dtype=np.float32)
    for f in (0, 1):
        got = light_added(module, al, f, logits, curve).detach().cpu().numpy()
        want = [(table[f] * (numpy_light_factor(a, b, np.arange(64)) - 1.0)).sum() for a, b in al]
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1])
def test_scaled_line_adds_exactly_the_budgeted_light(module, ray):
    """Drawing the ray with W_f f instead of W_f (the gathered path, as train_splat.py draws it)
    adds splat_light_added's light to the frame: what Stage 2 subtracts at the source pixel."""
    logits = profile(7)
    curve = torch.tensor(CURVE, dtype=torch.float32, device="cuda").requires_grad_(True)
    table = curve_table(module, logits, curve).detach()
    a, alpha = 0.3, -0.4
    scale = torch.from_numpy(numpy_light_factor(a, alpha, np.arange(64)).astype(np.float32)).cuda()
    off = window()
    lp = torch.tensor(LP, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    d0 = module.splat_d0_pass(off=off, ray=ray).long()
    drawn = []
    for t in (table, table * scale):
        pad = torch.nn.functional.pad(t, (1, 1))[ray % 2]
        w = torch.stack([pad[(d0 + k).clamp(0, 65)] for k in (1, 2)], -1)
        ow = torch.cat([off, w], -1).contiguous().requires_grad_(True)
        drawn.append(module.splat_line_w_pass(ow=ow, ray=ray, lp=lp.clone().requires_grad_(True)).sum().item())
    added = light_added(module, [a, alpha], ray % 2, logits, curve).item()
    assert drawn[1] - drawn[0] == pytest.approx(added, rel=1e-3 if ray % 2 == 0 else 2e-2)


@needs_cuda
def test_light_gradients_match_finite_difference(module):
    """splat_light_added_pass's backward on al = (a, alpha) and on the curve, and
    splat_light_factor_pass's on al, against central differences."""
    logits, h = profile(7), 1e-3
    al0 = np.array([[0.4, -0.3], [-0.5, 0.6]], dtype=np.float32)
    curve0 = np.array(CURVE, dtype=np.float32)

    def f(al, curve, family):
        fam = torch.full((al.shape[0],), family, dtype=torch.int32, device="cuda")
        return (module.splat_light_added_pass(al=al, family=fam, params=logits, profile=0, curve=curve)
                * torch.tensor([0.7, 1.3], device="cuda")).sum()

    for family in (0, 1):
        al = torch.from_numpy(al0).cuda().requires_grad_(True)
        curve = torch.from_numpy(curve0).cuda().requires_grad_(True)
        f(al, curve, family).backward()
        with torch.no_grad():
            for i in range(2):
                for j in range(2):
                    e = torch.zeros(2, 2, device="cuda")
                    e[i, j] = h
                    base = torch.from_numpy(al0).cuda()
                    fd = (f(base + e, torch.from_numpy(curve0).cuda(), family)
                          - f(base - e, torch.from_numpy(curve0).cuda(), family)) / (2 * h)
                    assert al.grad[i, j].item() == pytest.approx(fd.item(), rel=1e-2, abs=1e-5), (family, i, j)
            for i in range(4):
                e = torch.zeros(4, device="cuda")
                e[i] = h
                c = torch.from_numpy(curve0).cuda()
                fd = (f(torch.from_numpy(al0).cuda(), c + e, family)
                      - f(torch.from_numpy(al0).cuda(), c - e, family)) / (2 * h)
                assert curve.grad[i].item() == pytest.approx(fd.item(), rel=2e-2, abs=1e-5), (family, i)

    d = torch.arange(64, dtype=torch.int32, device="cuda")
    weight = torch.linspace(0.5, 1.5, 64, device="cuda")
    al0 = np.random.default_rng(52).uniform(-0.5, 0.5, (64, 2)).astype(np.float32)
    al = torch.from_numpy(al0).cuda().requires_grad_(True)
    (module.splat_light_factor_pass(al=al, d=d) * weight).sum().backward()
    with torch.no_grad():
        for j in range(2):
            e = torch.zeros(64, 2, device="cuda")
            e[:, j] = h
            base = torch.from_numpy(al0).cuda()
            fd = ((module.splat_light_factor_pass(al=base + e, d=d)
                   - module.splat_light_factor_pass(al=base - e, d=d)) / (2 * h) * weight).cpu().numpy()
            np.testing.assert_allclose(al.grad[:, j].cpu().numpy(), fd, rtol=1e-2, atol=1e-5)


@needs_cuda
def test_line_sits_at_mu_with_width_sigma(module):
    a, b, ap, bp = LP
    v, _, off = line(module, 1)
    v, off = v.detach().cpu().numpy(), off.cpu().numpy()
    e = np.array([np.cos(2 * np.pi / 14), np.sin(2 * np.pi / 14)])
    d = off @ e
    c = off @ np.array([-e[1], e[0]])
    sel = (d >= 12) & (d < 52)
    w, r = v[sel], c[sel] - (a + b * d[sel] / 16)
    assert np.sum(w * r) / w.sum() == pytest.approx(0.0, abs=0.01)
    sigma2 = np.exp(ap + bp * np.log(d[sel] / 16)) ** 2 + 1 / 12        # plus the pixel's box
    assert np.sqrt(np.sum(w * r ** 2) / w.sum()) == pytest.approx(
        np.sqrt(np.sum(w * sigma2) / w.sum()), rel=0.02)


@needs_cuda
def test_splat_weight_picks_lone_bright_pixels(module):
    img = torch.zeros(40, 60, 3, device="cuda")
    img[10, 10] = 1e4                    # lone, bright: s = 1
    img[30, 10] = 10.0                   # lone, dim: s = 0
    img[18:25, 38:45] = 1e4              # a 7 x 7 disc: its interior isn't compact
    s = module.splat_weight_pass(texel=spy.grid((40, 60)), src=img).cpu().numpy()
    assert s[10, 10] == pytest.approx(1.0)
    assert s[30, 10] == 0.0
    assert s[19:24, 39:44].max() == 0.0          # interior: 1/9 of its 3x3
    assert s[18:25, 38:45].max() < 1.0           # a corner holds 1/4 of its 3x3: partial at most


@needs_cuda
def test_line_gradient_matches_finite_difference(module):
    ray, h = 3, 1e-3
    v, t, _ = line(module, ray)
    weight = torch.linspace(0.5, 1.5, v.numel(), device="cuda").reshape(v.shape)   # a generic loss
    (v * weight).sum().backward()
    analytic = t.grad.sum((0, 1)).cpu().numpy()
    for i in range(4):
        lo, hi = list(LP), list(LP)
        lo[i] -= h
        hi[i] += h
        with torch.no_grad():
            f = [(line(module, ray, tuple(p))[0] * weight).sum().item() for p in (lo, hi)]
        assert analytic[i] == pytest.approx((f[1] - f[0]) / (2 * h), rel=0.02, abs=1e-4)


# --------------------------------------------------- the engines' passes (engine build, 2026-12-04)
SIZE = (1920, 1080)
SOURCES = [(0, 0), (960, 540), (1700, 120), (300, 1000)]
LIGHT = (2.0, 3.0, 5.0)


def splat_buffer(module, seed=1):
    """A random [SpikeMLP][profile logits][RayMLP][BrightMLP][LineMLP] buffer, SpikeMLP at 0, and
    the profile, BrightMLP and LineMLP offsets (train_splat.py offsets with no levels)."""
    spike = int(module.spike_mlp_sizes().w)
    bright = spike + 24 + int(module.ray_mlp_sizes().w)
    line = bright + int(module.bright_mlp_sizes().w)
    n = line + int(module.line_mlp_sizes().w)
    buf = torch.tensor(np.random.default_rng(seed).normal(scale=0.5, size=n), dtype=torch.float32,
                       device="cuda")
    return buf, spike, bright, line


def record(module, buf, xy, ray):
    rows = [module.splat_record_pass(p=spy.int2(*xy), light=spy.float3(*LIGHT), size=spy.int2(*SIZE),
                                     params=buf, offset=0, ray=ray, row=k) for k in range(3)]
    return [r.cpu().numpy().reshape(4).astype(np.float64) for r in rows]


@needs_cuda
@pytest.mark.parametrize("ray", [0, 1, 6, 13])
def test_engine_record_is_the_training_path(module, ray):
    """SplatRays' record: the source and ray, LineMLP's parameters and the light times the gain,
    as train_splat.py source_terms gets them (field vector at the source, gain e^{z_k} / Z)."""
    buf, _, bright, line = splat_buffer(module)
    px = torch.tensor(SOURCES, dtype=torch.float32, device="cuda")
    v = module.source_field(pixel=px, size=spy.int2(*SIZE))
    lp = module.line_params_pass(v=v, params=buf[line:].clone().requires_grad_(True), offset=0,
                                 ray=ray).detach().cpu().numpy()
    with torch.no_grad():
        gain = (module.ray_gain(v=v, params=buf, offset=bright, ray=ray) / 7).cpu().numpy()
    for i, xy in enumerate(SOURCES):
        r0, r1, r2 = record(module, buf, xy, ray)
        assert np.array_equal(r0, [xy[0], xy[1], ray, 0])
        assert np.allclose(r1, lp[i], rtol=1e-5, atol=1e-6)
        assert np.allclose(r2[:3], gain[i] * np.array(LIGHT), rtol=1e-5)


@needs_cuda
@pytest.mark.parametrize("ray", [2, 5])
def test_engine_value_is_the_training_splat(module, ray):
    """SplatLine's light at each pixel around a source is splat_line at q - p times the record's
    light: what splat_families adds there."""
    buf, spike, _, _ = splat_buffer(module)
    xy = SOURCES[1]
    r0, r1, r2 = record(module, buf, xy, ray)
    off = window()
    lp = torch.tensor(r1, dtype=torch.float32, device="cuda").expand(*off.shape[:2], 4).contiguous()
    want = module.splat_line_pass(off=off, ray=ray, lp=lp.requires_grad_(True), params=buf,
                                  profile=spike).detach().cpu().numpy()[..., None] * r2[:3]
    q = (off + torch.tensor(xy, dtype=torch.float32, device="cuda")).int().contiguous()
    got = module.splat_value_pass(q=q, r0=spy.float4(*r0), r1=spy.float4(*r1), r2=spy.float4(*r2),
                                  params=buf, offset=0).cpu().numpy()
    assert want.sum() > 0.5 * r2[:3].min()          # the line is in the window
    assert np.allclose(got, want, rtol=1e-5, atol=1e-7 * want.max())


@needs_cuda
@pytest.mark.parametrize("ray", list(range(14)))
def test_engine_quad_holds_every_pixel_the_line_covers(module, ray):
    """Rasterisation shades the pixels whose centres are inside the quad: every offset with
    -1 < d < 64 and |c| < 8 (splat_line_covers) has its centre inside, with room to spare."""
    xy = (100, 200)
    a, b = (module.splat_corners_pass(p=spy.int2(*xy), ray=ray, pair=k) for k in (0, 1))
    c0, c1, c2 = np.array([a.x, a.y]), np.array([a.z, a.w]), np.array([b.x, b.y])
    off = window().cpu().numpy()
    e = np.array([np.cos(ray * 2 * np.pi / 14), np.sin(ray * 2 * np.pi / 14)])
    d, c = off @ e, off @ np.array([-e[1], e[0]])
    covered = off[(d > -1) & (d < 64) & (np.abs(c) < 8)]
    centres = covered + np.array(xy) + 0.5
    uv = np.linalg.solve(np.stack([c1 - c0, c2 - c0], 1), (centres - c0).T).T   # quad coordinates
    margin = np.array([1.0 / np.linalg.norm(c1 - c0), 1.0 / np.linalg.norm(c2 - c0)])   # 1 px
    assert (uv >= margin - 1e-6).all() and (uv <= 1 - margin + 1e-6).all()
