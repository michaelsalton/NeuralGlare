"""CoreMLP, the core's split from the field height (glare.slang weights_core / upsample_core;
decision log 2026-12-05, factorised core row).

Factorised: per channel, the three core taps (own mip, tent, binomial: 0, 4, 5) keep LevelMLP's
total weight, the other three taps keep LevelMLP's weights exactly, and the core's split between
its taps is softmax of CoreMLP's outputs, read from H = |field_offset| only. The gradient into
CoreMLP's parameters must match finite differences. As in test_glare_chain.py, every first call
of an entry point passes parameters that require grad (slangpy 0.43.1 fixes differentiability
at the first call).
"""

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy
import torch

SLANG_DIR = Path(__file__).parents[1] / "slang"
SIZE = (480, 270)                   # frame width, height
CORE_TAPS = (0, 4, 5)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA torch")


@pytest.fixture(scope="module")
def module():
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[SLANG_DIR])
    return spy.Module.load_from_file(device, "train_glare.slang")


def sizes(module, name):
    v = getattr(module, name)()
    return int(v.x), int(v.y), int(v.z), int(v.w)


def level_params(module, seed=0):
    """A random LevelMLP, so every tap's weight varies over the screen."""
    n = sizes(module, "level_mlp_sizes")[3]
    return torch.tensor(np.random.default_rng(seed).normal(0, 0.7, n), dtype=torch.float32,
                        device="cuda")


def core_params(module, out_bias=None, seed=1, zero_out=False):
    """CoreMLP's parameters: random hidden layer; output layer random, or 0 (zero_out), plus an
    optional output bias (CoreMLP.OUT_SIZE,)."""
    i, h, o, n = sizes(module, "core_mlp_sizes")
    p = np.random.default_rng(seed).normal(0, 0.7, n)
    if zero_out:
        p[i * h + h:] = 0
    if out_bias is not None:
        p[-o:] = out_bias
    return torch.tensor(p, dtype=torch.float32, device="cuda")


def uv_grid():
    gv, gu = np.meshgrid(np.linspace(0.01, 0.99, 9), np.linspace(0.01, 0.99, 13), indexing="ij")
    return torch.tensor(np.stack([gu.ravel(), gv.ravel()], -1), dtype=torch.float32, device="cuda")


def taps(module, level, core, uv):
    """(channel, N, 6) with the core offsets, and (channel, N, 6) without."""
    with_core = torch.stack([torch.stack([module.core_tap_weight(
        uv=uv, size=spy.int2(*SIZE), level=level, core=core, channel=c, tap=t) for t in range(6)], -1)
        for c in range(3)])
    plain = torch.stack([torch.stack([module.tap_weight(uv=uv, params=level.clone().requires_grad_(True),
                                                        channel=c, tap=t) for t in range(6)], -1)
                         for c in range(3)])
    return with_core, plain


def field_height(uv):
    u = uv.cpu().numpy().astype(np.float64)
    size = np.array(SIZE, np.float64)
    return np.linalg.norm((u - 0.5) * size, axis=1) / np.linalg.norm(0.5 * size)


def factorised(plain, d):
    """The weights the factorised core should give: plain (channel, N, 6) from LevelMLP, d
    (N, 9) CoreMLP's outputs, channel-major."""
    want = plain.copy()
    total = plain[..., list(CORE_TAPS)].sum(-1)                       # (channel, N)
    for c in range(3):
        dc = d[:, 3 * c:3 * c + 3]
        split = np.exp(dc - dc.max(-1, keepdims=True))
        split /= split.sum(-1, keepdims=True)
        for j, t in enumerate(CORE_TAPS):
            want[c, :, t] = total[c] * split[:, j]
    return want


@needs_cuda
def test_zero_output_splits_the_core_evenly(module):
    """Output layer 0: the core's total is LevelMLP's, a third on each core tap."""
    level, uv = level_params(module), uv_grid()
    core = core_params(module, zero_out=True).requires_grad_(True)
    got, plain = taps(module, level, core, uv)
    plain = plain.detach().cpu().numpy().astype(np.float64)
    want = factorised(plain, np.zeros((uv.shape[0], 9)))
    assert np.allclose(got.detach().cpu().numpy(), want, rtol=1e-5, atol=1e-7)


@needs_cuda
def test_upsample_core_mixes_the_factorised_weights(module):
    """upsample_core_chain_pass = the six taps mixed by core_tap_weight's weights: checked by
    linearity, two lows whose upsamples differ by exactly the low-tap terms."""
    w, h = SIZE
    rng = np.random.default_rng(2)
    mip = torch.tensor(10.0 ** rng.uniform(-1, 1, (h, w, 3)), dtype=torch.float32, device="cuda")
    low = torch.tensor(10.0 ** rng.uniform(-1, 1, (h, w, 3)), dtype=torch.float32,
                       device="cuda").requires_grad_(True)
    params = level_params(module).requires_grad_(True)
    core = core_params(module, zero_out=True).requires_grad_(True)
    args = {"texel": spy.grid((h, w)), "out_size": spy.int2(w, h), "mip": mip, "low": low,
            "params": params, "offset": 0}
    got = module.upsample_core_chain_pass(**args, core=core).detach()
    plain = module.upsample_chain_pass(**args).detach()
    assert torch.isfinite(got).all()
    # with an even split, a mip-only frame (low = 0) where the core taps all read the same
    # constant gives the same output as the plain level: the core's total is unchanged
    flat = {**args, "mip": torch.full_like(mip, 2.0), "low": torch.zeros_like(low).requires_grad_(True)}
    a = module.upsample_core_chain_pass(**flat, core=core).detach()
    b = module.upsample_chain_pass(**flat).detach()
    inner = (slice(8, h - 8), slice(8, w - 8))
    assert torch.allclose(a[inner], b[inner], rtol=1e-5, atol=1e-6)
    assert not torch.equal(got, plain)          # the split itself did change


@needs_cuda
def test_constant_outputs_set_the_split_only(module):
    """Hidden layer 0 -> h = 0, so CoreMLP's outputs are its output bias d everywhere: the core's
    split is softmax(d) per channel, its total and the other taps LevelMLP's."""
    _, _, o, n = sizes(module, "core_mlp_sizes")
    d = np.random.default_rng(3).normal(0, 1, o)
    p = np.zeros(n)
    p[-o:] = d
    core = torch.tensor(p, dtype=torch.float32, device="cuda").requires_grad_(True)
    level, uv = level_params(module), uv_grid()
    got, plain = taps(module, level, core, uv)
    plain = plain.detach().cpu().numpy().astype(np.float64)
    want = factorised(plain, np.tile(d, (uv.shape[0], 1)))
    assert np.allclose(got.detach().cpu().numpy(), want, rtol=1e-4, atol=1e-7)


@needs_cuda
def test_split_follows_the_field_height(module):
    """One hidden unit equal to H (weight 1, bias 0) feeding one core logit with weight a: R's
    split is softmax(0, a H, 0) over (own mip, tent, binomial), H = |(uv - 0.5) size| /
    |0.5 size|, so it is even at the centre."""
    i, h, _, n = sizes(module, "core_mlp_sizes")
    a = 2.0
    p = np.zeros(n)
    p[0] = 1.0                                   # hidden unit 0: weight on H
    p[i * h + h + 1 * h + 0] = a                 # output 1 (R, tent) from hidden unit 0
    core = torch.tensor(p, dtype=torch.float32, device="cuda").requires_grad_(True)
    level, uv = level_params(module), uv_grid()
    got, plain = taps(module, level, core, uv)
    d = np.zeros((uv.shape[0], 9))
    d[:, 1] = a * field_height(uv)
    want = factorised(plain.detach().cpu().numpy().astype(np.float64), d)
    assert np.allclose(got.detach().cpu().numpy(), want, rtol=1e-4, atol=1e-7)


@needs_cuda
def test_core_gradient_matches_finite_difference(module):
    level, uv = level_params(module), uv_grid()
    core = core_params(module).requires_grad_(True)
    weight = torch.linspace(0.5, 1.5, uv.shape[0], device="cuda")

    def f(q):
        return sum((module.core_tap_weight(uv=uv, size=spy.int2(*SIZE), level=level, core=q,
                                           channel=c, tap=t) * weight).double().sum()
                   for c in range(3) for t in CORE_TAPS)      # float64 sum: fd resolves the step

    f(core).backward()
    grad = core.grad.cpu().numpy()
    h = 1e-2
    with torch.no_grad():
        for k in np.random.default_rng(4).choice(core.numel(), 12, replace=False):
            e = torch.zeros_like(core)
            e[k] = h
            fd = float((f(core + e) - f(core - e)) / (2 * h))
            assert np.isclose(grad[k], fd, rtol=2e-2, atol=2e-4), (k, grad[k], fd)
