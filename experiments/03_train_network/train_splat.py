"""Phase 2, option 3: analytic ray splats for compact bright sources (decision log 2026-11-30).

The current best model (ray_bright) streaks every pixel's 14 rays with bilinear taps, which can't
draw the lens's thin, tilted, width-varying rays (machinery oracles, decision log 2026-11-30). Here a
compact bright source pixel p (weight s(p), glare.slang splat_weight) gives s L to analytic lines
(glare.slang splat_line) and (1 - s) L to the streak; the pyramid keeps all of it. Each ray's line
has the streak's own along-ray weights, a pixel-integrated Gaussian across, position
mu(d) = a + b d / 16 and width sigma(d) = exp(a' + b' ln(max(d, 1) / 16)), with (a, b, a', b') from
LineMLP at the source's field vector, and the ray's BrightMLP gain at the source.

Two modes, both on top of ray_bright's frozen weights:

    uv run python experiments/03_train_network/train_splat.py --run default --oracle
        Step 4: no LineMLP. Every test source's lines are the lens's own, fitted to its exact 5x
        oversampled PSF (ceiling.fit_cross, xs_line, green, 9 <= r < 63; the position fit
        converted to the tilt by least squares over d = 9..63). Scores the whole model on the test
        point grid: the ceiling of this change inside the real model, and a check of the plumbing
        before any training. The validation frame has no oversampled PSFs, so it isn't scored.

    uv run python experiments/03_train_network/train_splat.py --run default
        Step 5: LineMLP trained alone (ray_bright frozen: every point-grid source has s = 1, so
        trained jointly the streak would get no gradient and drift for the scenes' extended sources).
        Same objective as ray_bright (abs log loss + 0.02 core loss), steps, seed and validation frame.
        LineMLP starts as a thin straight line: output weights 0, biases (0, 0, ln SIGMA0, 0).

    uv run python experiments/03_train_network/train_splat.py --run default --along
        The along-ray profile oracle (decision log 2026-12-04): the trained model (step 5's weights,
        no training) with the splat's along-ray weights from a table: the trained W_f (control), a
        smooth fit to it, and a smooth fit to the lens's profile. Does a profile without the base-4
        steps at 16 / 32 / 48 px lower the error?

Outputs in outputs/03_train_network/<run>/ray_splat/{eval,fits,report}/. The weights file is
ray_bright's buffer with LineMLP appended ([...][BrightMLP][LineMLP]); no engine export yet (the
engines don't draw splats yet: step 6).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import slangpy as spy
import torch

from neuralglare.paths import psf_bank_path, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp
from train_levels import (  # on sys.path via train_points
    LevelMLP,
    bright_mlp,
    environment,
    init_params,
    level_mlp,
    line_mlp,
    ray_mlp,
    spike_layout,
)

STUDY = "ray_splat"
BASE = ("ray_bright", "train_points_bright_abs_fitted_lr0.001_ee0.02_mips1")   # frozen
BASE_ARGS = {"loss": "abs", "ee_weight": 0.02, "mips": 1, "steps": 2000, "lr": 1e-3, "seed": 0}
SIGMA0 = 0.32           # LineMLP's starting width (continuous sigma, px): the oracle's thin line,
                        # pixel rms ~0.43 (decision log 2026-11-30)
ORACLE_R = (9.0, 63.0)  # radii the oracle lines are fitted over: the far rays the splat reaches
ORACLE_CHANNEL = 1      # green: one grey line per ray (colour across the ray <= 0.005)


class Offsets(NamedTuple):
    """Where each part starts in the parameter buffer [levels][SpikeMLP][profile][RayMLP][BrightMLP]
    [LineMLP] (LineMLP lives in its own tensor while training; `line` is its offset in the file)."""
    spike: int
    profile: int
    bright: int
    line: int


def offsets(module, n_levels):
    spike = n_levels * level_mlp(module).param_count
    lay = spike_layout(module)
    bright = spike + lay.param_count + ray_mlp(module).param_count
    return Offsets(spike, spike + lay.net.param_count, bright, bright + bright_mlp(module).param_count)


N_CURVE = 2 * 2         # the smooth along-ray curve's (b, g) per family (glare.slang along_weight_curve)


def line_sizes(module):
    """The parameter counts of the line networks: {count: kind}, kind 'grey' (LineMLP or
    LineMLPWide, one line per ray) or 'rgb' (LineRGBMLP, a line per colour channel)."""
    return {line_mlp(module).param_count: "grey", line_mlp(module, wide=True).param_count: "grey",
            line_mlp(module, rgb=True).param_count: "rgb"}


def is_rgb(module, line):
    kind = line_sizes(module).get(line.numel())
    assert kind is not None, f"{line.numel()} LineMLP parameters"
    return kind == "rgb"


def line_params(module, line, v, ray):
    """The line parameters (a, b, a', b') of ray `ray` at field vectors v from the LineMLP buffer
    `line`, told apart by its size: line_params_pass (LineMLP, 8 hidden), line_params_wide_pass
    (LineMLPWide, 32 hidden; decision log 2026-12-06, wider LineMLP row), each (S, 4); or
    line_params_rgb_pass (LineRGBMLP, a line per colour channel; decision log 2026-12-06, splat
    line per colour channel row), (S, 3, 4) with channels R, G, B."""
    if is_rgb(module, line):
        return torch.stack([module.line_params_rgb_pass(v=v, params=line, offset=0, ray=ray, channel=c)
                            for c in range(3)], 1)
    fn = (module.line_params_pass if line.numel() == line_mlp(module).param_count
          else module.line_params_wide_pass)
    return fn(v=v, params=line, offset=0, ray=ray)


def rgb_from_grey(module, line):
    """LineRGBMLP from LineMLPWide `line`: the hidden layer copied, the output rows and biases
    repeated per channel (channel-major), so every channel draws the grey line (decision log
    2026-12-06, splat line per colour channel row: the init; tests/test_splat.py
    test_rgb_init_copy_reproduces_grey)."""
    net, rgb = line_mlp(module, wide=True), line_mlp(module, rgb=True)
    assert line.numel() == net.param_count and rgb.hidden == net.hidden and rgb.outputs == 3 * net.outputs
    o = net.inputs * net.hidden + net.hidden
    w2 = line[o:o + net.hidden * net.outputs].reshape(net.outputs, net.hidden)
    b2 = line[o + net.hidden * net.outputs:]
    out = torch.cat([line[:o], w2.repeat(3, 1).reshape(-1), b2.repeat(3)]).contiguous()
    assert out.numel() == rgb.param_count
    return out


def split_splat(module, full, off, n_tail=0):
    """A splat weight file [ray_bright][LineMLP][curve][tail of n_tail] as (base, line, curve,
    tail), each contiguous; LineMLP's size (8 or 32 hidden, or the per-channel LineRGBMLP) read
    from the file's."""
    n_line = full.numel() - off.line - N_CURVE - n_tail
    assert n_line in line_sizes(module), f"{full.numel()} parameters: no LineMLP size fits"
    cut = np.cumsum([off.line, n_line, N_CURVE])
    return tuple(full[a:b].contiguous() for a, b in zip([0, *cut], [*cut, full.numel()]))


def line_init(gen, module):
    """LineMLP as a thin straight line everywhere: output weights 0, biases (0, 0, ln SIGMA0, 0)."""
    net = line_mlp(module)
    w = init_params(gen, net)
    w[net.inputs * net.hidden + net.hidden:-net.outputs] = 0          # W2: independent of the field
    assert net.outputs == 4, "init written for glare.slang's (a, b, a', b')"
    w[-net.outputs:] = torch.tensor([0.0, 0.0, float(np.log(SIGMA0)), 0.0], dtype=w.dtype)
    return w


def detect(module, src):
    """The splat sources of a frame: s(p) (glare.slang splat_weight) of every pixel, the (S, 5)
    rows (x, y, s r, s g, s b) of the pixels with s > 0, and the image the streak gets, (1 - s) src."""
    h, w = src.shape[:2]
    s = module.splat_weight_pass(texel=spy.grid((h, w)), src=src)
    ys, xs = torch.nonzero(s > 0, as_tuple=True)
    light = src[ys, xs] * s[ys, xs, None]
    sources = torch.cat([xs[:, None].float(), ys[:, None].float(), light], 1).contiguous()
    return sources, src * (1.0 - s)[..., None]


def curve_table(module, params, profile, curve):
    """The splat's along-ray weights (2, 64) from the curve (glare.slang along_weight_curve),
    differentiable in curve; params: the profile logits' buffer (no gradient)."""
    fam, d = torch.meshgrid(torch.arange(2, device=curve.device, dtype=torch.int32),
                            torch.arange(64, device=curve.device, dtype=torch.int32), indexing="ij")
    return module.along_curve_pass(family=fam.contiguous(), d=d.contiguous(), params=params,
                                   profile=profile, curve=curve)


def light_mlp(module):
    """SplatLightMLP's shape (glare.slang, the splat light budget; research only, decision log
    2026-12-07, a splat light budget design row), read as level_mlp()."""
    v = module.splat_light_sizes()
    net = LevelMLP(int(v.x), int(v.y), int(v.z), int(v.w))
    assert net.param_count == (net.inputs * net.hidden + net.hidden) + (
        net.hidden * net.outputs + net.outputs), f"PARAM_COUNT isn't mlp.slang's layout: {net}"
    return net


def light_init(module, base, off):
    """SplatLightMLP's start: BrightMLP's hidden layer copied (same inputs, same width), output
    weights and biases 0, so a_c = alpha = 0: f = 1 and no light added (tests/test_splat.py
    test_zero_light_net_is_the_current_splat)."""
    net, bright = light_mlp(module), bright_mlp(module)
    assert (net.inputs, net.hidden) == (bright.inputs, bright.hidden), "SplatLightMLP isn't BrightMLP's width"
    n = net.inputs * net.hidden + net.hidden
    out = torch.cat([base[off.bright:off.bright + n].detach(),
                     torch.zeros(net.hidden * net.outputs + net.outputs, device=base.device)]).contiguous()
    assert out.numel() == net.param_count
    return out


def source_light(module, sources, light, shape):
    """Each source's per-ray light factor parameters (a_R, a_G, a_B, alpha), (S, RAYS, 4), from
    SplatLightMLP (`light`, its own buffer) at the source's field vector."""
    h, w = shape[:2]
    v = module.source_field(pixel=sources[:, :2].contiguous(), size=spy.int2(w, h))
    return torch.stack([module.splat_light_pass(v=v, params=light, offset=0, ray=k)
                        for k in range(spike_layout(module).rays)], 1)


def splat_families(module, sources, lines, gains, params, profile, shape, table=None, curve=None, light=None):
    """The (even, odd) splat family sums (H, W, 3): every source's every ray, splat_line evaluated
    elementwise over a window around the source (one copy of the ray's line parameters per element,
    so gradients don't contend), weighted by the ray's gain and the source's light, and added into
    the frame by torch. params: the profile logits' buffer (read without gradient). table: the
    along-ray weights in place of the profile logits' (splat_line_table: 64 per family), or None.
    curve: the smooth curve's (b, g) per family (curve_table), trained: each element gets its own
    copies of the two weights it joins (splat_line_w), gathered here at splat_d0.
    light: per-ray light factors (S, RAYS, 4) from source_light, or None (decision log 2026-12-07,
    a splat light budget): each channel's along-ray weights times f_c(d) (splat_light_factor),
    and the light that adds (splat_light_added, per ray and channel) subtracted inside the
    family's sum at the source's own pixel, so every source keeps its light (up to the spike mix
    weights' variation between the source pixel and the ray)."""
    pad = None
    if curve is not None:
        pad = torch.nn.functional.pad(curve_table(module, params, profile, curve), (1, 1))  # 0: d = -1
    h, w = shape[:2]
    reach, half = (int(v) for v in (module.splat_sizes().x, module.splat_sizes().y))
    r = max(reach, half) + 1
    o = torch.arange(-r, r + 1, device=sources.device)
    dy, dx = torch.meshgrid(o, o, indexing="ij")
    n = len(sources)
    off = torch.stack([dx, dy], -1).float()[None].expand(n, -1, -1, -1).contiguous()   # (S, B, B, 2)
    px = sources[:, 0].long()[:, None, None] + dx
    py = sources[:, 1].long()[:, None, None] + dy
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    index = (py * w + px)[inside]
    fams = [torch.zeros(h * w, 3, device=sources.device) for _ in range(2)]
    if n == 0:
        return [f.reshape(h, w, 3) for f in fams]
    rgb = lines.dim() == 4          # (S, RAYS, 3, 4): a line per colour channel (LineRGBMLP)
    assert not rgb or pad is not None, "per-channel lines are drawn with the trained curve only"
    assert light is None or rgb, "the light budget is drawn with per-channel lines only"

    def draw(k, lp, ow):
        lp = lp[:, None, None, :].expand(-1, off.shape[1], off.shape[2], -1).contiguous()
        if pad is not None:
            return module.splat_line_w_pass(ow=ow, ray=k, lp=lp)
        if table is None:
            return module.splat_line_pass(off=off, ray=k, lp=lp, params=params, profile=profile)  # (S, B, B)
        return module.splat_line_table_pass(off=off, ray=k, lp=lp, table=table)

    if light is not None:
        reach_d = pad.shape[1] - 2
        d_all = torch.arange(reach_d, device=sources.device, dtype=torch.int32)[None].expand(n, -1).contiguous()
        fam_of = [torch.full((n,), f, device=sources.device, dtype=torch.int32) for f in (0, 1)]
        taken = [torch.zeros(n, 3, device=sources.device) for _ in range(2)]

        def al_of(k, c):
            return torch.stack([light[:, k, c], light[:, k, 3]], -1)                  # (S, 2): a_c, alpha

    for k in range(lines.shape[1]):
        ow = None
        if pad is not None:
            d0 = module.splat_d0_pass(off=off, ray=k).long()
            at = [(d0 + j).clamp(0, pad.shape[1] - 1) for j in (1, 2)]
            wt = torch.stack([pad[k % 2][i] for i in at], -1)
            ow = torch.cat([off, wt], -1).contiguous()         # one tensor: fits the push constants
        if light is not None:   # each channel's weights times its factor, gathered as the weights
            v = []
            for c in range(3):
                al = al_of(k, c)
                f = module.splat_light_factor_pass(al=al[:, None].expand(-1, reach_d, -1).contiguous(), d=d_all)
                f = torch.nn.functional.pad(f, (1, 1), value=1.0)                    # as pad: 0 is d = -1
                fw = torch.stack([torch.gather(f, 1, i.reshape(n, -1)).reshape(i.shape) for i in at], -1)
                v.append(draw(k, lines[:, k, c], torch.cat([off, wt * fw], -1).contiguous()))
                added = module.splat_light_added_pass(al=al.contiguous(), family=fam_of[k % 2], params=params,
                                                      profile=profile, curve=curve)    # (S,)
                taken[k % 2] = taken[k % 2] + torch.nn.functional.pad(
                    (added * gains[:, k] * sources[:, 2 + c])[:, None], (c, 2 - c))
            val = torch.stack(v, -1) * gains[:, k, None, None, None] * sources[:, None, None, 2:5]
        elif rgb:   # each channel's own line, its own light (the same W_f and gain)
            v = torch.stack([draw(k, lines[:, k, c], ow) for c in range(3)], -1)        # (S, B, B, 3)
            val = v * gains[:, k, None, None, None] * sources[:, None, None, 2:5]
        else:
            v = draw(k, lines[:, k], ow)
            val = (v * gains[:, k, None, None])[..., None] * sources[:, None, None, 2:5]
        fams[k % 2] = fams[k % 2].index_add(0, index, val[inside])
    if light is not None:       # the added light, paid for by the source's own pixel
        at_source = sources[:, 1].long() * w + sources[:, 0].long()
        fams = [fams[f].index_add(0, at_source, -taken[f]) for f in (0, 1)]
    return [f.reshape(h, w, 3) for f in fams]


def source_terms(module, sources, base, line, off, shape, oracle=None):
    """Each source's field vector, line parameters (S, RAYS, 4), or (S, RAYS, 3, 4) per colour
    channel from LineRGBMLP, and gains e^{z_k} / Z (S, RAYS). Lines from LineMLP (`line`, its own
    buffer), or from `oracle`: {(x, y): (RAYS, 4)}."""
    h, w = shape[:2]
    rays = spike_layout(module).rays
    v = module.source_field(pixel=sources[:, :2].contiguous(), size=spy.int2(w, h))
    if oracle is None:
        lines = torch.stack([line_params(module, line, v, k) for k in range(rays)], 1)
    else:
        lines = torch.tensor(np.stack([oracle[(int(x), int(y))] for x, y in
                                       sources[:, :2].cpu().numpy()]),
                             dtype=torch.float32, device=sources.device)
    with torch.no_grad():
        gains = torch.stack([module.ray_gain(v=v, params=base.detach(), offset=off.bright, ray=k)
                             for k in range(rays)], 1) / (rays / 2)
    return lines, gains


def forward(module, mips, src, base, line, off, oracle=None, table=None, curve=None, core=None, light=None):
    """ray_bright (base) with the splats: the streak from (1 - s) src, the splat families added.
    table / curve: the splat's along-ray weights (splat_families), or None for the streak's.
    core: CoreMLP's parameters (train_points.level), or None. light: SplatLightMLP's parameters
    (the splat light budget, decision log 2026-12-07), or None."""
    sources, streak_src = detect(module, src)
    lines, gains = source_terms(module, sources, base, line, off, src.shape, oracle)
    al = None if light is None else source_light(module, sources, light, src.shape)
    splat = splat_families(module, sources, lines, gains, base.detach(), off.profile, src.shape, table,
                           curve, al)
    return tp.glare(module, mips, src, base, "input", streak_src=streak_src, splat=splat, core=core)


# --------------------------------------------------------------------------- the oracle lines
def oracle_lines(job):
    """One test PSF's 14 lines (a, b, a', b') from its exact 5x PSF: ceiling.fit_cross's xs_line
    (mu = p0 + p1 ln(r / 16), sigma = exp(p2 + p3 ln(r / 16))) over ORACLE_R in each ray's wedge,
    the position converted to the tilt a + b d / 16 by least squares over d = 9..63. A process-pool
    job: (fine PSF,)."""
    import ceiling as cl  # lazy: ceiling imports train_points
    (fine,) = job
    fine = fine.astype(np.float64)
    K = fine.shape[0] // cl.OVERSAMPLE
    geo = cl.xs_geometry(K, cl.OVERSAMPLE)
    region = (geo["r"] >= ORACLE_R[0]) & (geo["r"] < ORACLE_R[1])
    d = np.arange(int(ORACLE_R[0]), int(ORACLE_R[1]) + 1, dtype=np.float64)
    out = []
    for k in range(cl.SPIKES):
        sel = region & (geo["ray"] == k)
        _, p = cl.fit_cross(fine[..., ORACLE_CHANNEL][sel], geo["d"][sel], geo["r"][sel], "xs_line",
                            cl.OVERSAMPLE)
        mu = p[0] + p[1] * np.log(d / cl.XS_R0_PX)
        (a, b), *_ = np.linalg.lstsq(np.stack([np.ones_like(d), d / cl.XS_R0_PX], 1), mu, rcond=None)
        out.append([a, b, p[2], p[3]])
    return np.array(out)


def test_oracle(run, positions):
    """{(x, y): (RAYS, 4)} for the test sources, from the oversampled bank."""
    import ceiling as cl
    path = ROOT / psf_bank_path(run, cl.OVERSAMPLE)
    assert path.exists(), f"{path} missing: run psf_bank.py --oversample {cl.OVERSAMPLE} --only test"
    with np.load(path) as z:
        test = z["split"] == "test"
        pos = [tuple(int(v) for v in p) for p in z["pos_px"][test]]
        fines = z["psf"][test]
    assert sorted(pos) == sorted(tuple(int(v) for v in p) for p in positions), \
        "the oversampled bank's test positions differ from the test frame's"
    with ProcessPoolExecutor() as pool:
        lines = list(pool.map(oracle_lines, [(f,) for f in fines]))
    return dict(zip(pos, lines))


# --------------------------------------------------------------------------- training
def train(module, data, val_data, base, line0, off, args, rng, smooth0=None, light0=None):
    """Adam on LineMLP alone (and the smooth along-ray curve's (b, g) if smooth0 is given), one
    random training frame per step, ray_bright's objective. base carries gradient too (slangpy
    0.43.1's Vulkan backward needs the ray stack's DiffTensors to have gradient buffers, as
    train_points), but only LineMLP (and the curve, and SplatLightMLP if light0 is given) is
    updated. Returns (line, smooth, curve, s, light)."""
    base = base.clone().requires_grad_(True)
    line = line0.clone().cuda().requires_grad_(True)
    smooth = None if smooth0 is None else smooth0.clone().cuda().requires_grad_(True)
    light = None if light0 is None else light0.clone().cuda().requires_grad_(True)
    optimizer = torch.optim.Adam([line] + [t for t in (smooth, light) if t is not None], lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)

    def frames_loss(frames):
        with torch.no_grad():
            return float(np.mean([tp.objective(forward(module, mips, src, base, line, off, curve=smooth, light=light),
                                               ref, src, args).item() for mips, src, ref in frames]))

    curve, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        mips, src, ref = data[rng.integers(len(data))]
        optimizer.zero_grad()
        out = forward(module, mips, src, base, line, off, curve=smooth, light=light)
        assert out.grad_fn is not None, "slangpy dropped autograd"
        loss = tp.objective(out, ref, src, args)
        loss.backward()
        if step == 1:
            curve.append({"step": 0, "train_loss": frames_loss(data), "val_loss": frames_loss(val_data)})
            print(f"step     0: train loss {curve[0]['train_loss']:.4e}  val loss "
                  f"{curve[0]['val_loss']:.4e}", flush=True)
        optimizer.step()
        schedule.step()
        if step % tp.LOG_EVERY == 0 or step == args.steps:
            full, val = frames_loss(data), frames_loss(val_data)
            curve.append({"step": step, "loss": loss.item(), "train_loss": full, "val_loss": val})
            if smooth is not None:
                curve[-1]["smooth"] = smooth.detach().cpu().tolist()
            print(f"step {step:5d}: train loss {full:.4e}  val loss {val:.4e}  (this frame "
                  f"{loss.item():.4e}, {time.perf_counter() - t0:.0f}s)"
                  + (f"  curve {np.round(smooth.detach().cpu().numpy(), 4).tolist()}"
                     if smooth is not None else ""), flush=True)
    return (line.detach(), None if smooth is None else smooth.detach(), curve,
            time.perf_counter() - t0, None if light is None else light.detach())


def score(module, base, line, off, frame, size, ppd, mips, oracle=None, table=None, curve=None,
          core=None, light=None):
    img, ref, positions = frame
    mips_, src, _ = tp.prepare(module, img, mips=mips)
    with torch.no_grad():
        out = forward(module, mips_, src, base, line, off, oracle, table, curve, core, light).cpu().numpy()
        n = len(detect(module, src)[0])
    return tp.window_records(out, ref, positions, size, ppd), n


# ------------------------------------------------------ the along-ray profile oracle (2026-12-04)
ALONG_FIT = (9, 63)     # d range (px) the smooth profiles replace and are fitted over
ALONG_BAND = 1.5        # half-width (px) of the band summed across a ray
ALONG_CLEAR = 2.0       # background pixels are farther than this (px) from every ray line
ALONG_CONTROL_TOL = 1e-5
DELTA_COMA = 2.18e-4    # the smallest validation-FLIP change counted as real (decision log)


def trained_along(params, profile, rays=14, passes=3, taps=4, reach=64):
    """The streak's along-ray weights W_f(d), d = 0..reach - 1, of both families (2, reach), from
    the profile logits at `profile` (glare.slang along_weight_int, in float64)."""
    z = np.asarray(params[profile:profile + 2 * passes * taps], np.float64).reshape(2, passes, taps)
    c = np.exp(z - z.max(-1, keepdims=True))
    c /= c.sum(-1, keepdims=True)
    d = np.arange(reach)
    return np.stack([np.prod([c[f][p][(d >> (2 * p)) & (taps - 1)] for p in range(passes)], 0)
                     for f in (0, 1)])


def log_quad_fit(profile):
    """exp of the least-squares fit ln W = a + b ln d + g (ln d)^2 to profile[d] over ALONG_FIT
    (bins <= 0 left out), evaluated there, and the coefficients."""
    d = np.arange(ALONG_FIT[0], ALONG_FIT[1] + 1)
    y = profile[d]
    ok = y > 0
    X = np.stack([np.ones_like(d, dtype=np.float64), np.log(d), np.log(d) ** 2], 1)
    coef, *_ = np.linalg.lstsq(X[ok], np.log(y[ok]), rcond=None)
    return np.exp(X @ coef), coef


def lens_along(psfs, reach=64):
    """The lens's mean along-ray light profile per family (2, reach): luminance summed in a
    +-ALONG_BAND band across each ray per integer distance d, minus the background (the median at
    that integer radius of the pixels farther than ALONG_CLEAR from every ray line) times the band's
    pixel count, each PSF normalised to its total, mean over the family's rays and the PSFs."""
    lum = psfs @ np.array([0.2126, 0.7152, 0.0722])
    K = lum.shape[1]
    yy, xx = np.mgrid[:K, :K]
    ox, oy = (xx - K // 2).astype(np.float64), (yy - K // 2).astype(np.float64)
    radius = np.rint(np.hypot(ox, oy)).astype(int)
    rays = []
    near = np.zeros((K, K), bool)
    for k in range(14):
        a = k * 2 * np.pi / 14
        d = ox * np.cos(a) + oy * np.sin(a)
        c = -ox * np.sin(a) + oy * np.cos(a)
        di = np.rint(d).astype(int)
        band = (np.abs(c) <= ALONG_BAND) & (di >= 0) & (di < reach)
        rays.append((di[band], band))
        near |= (np.abs(c) <= ALONG_CLEAR) & (d > -1)
    clear = ~near
    out = np.zeros((2, reach))
    for img in lum:
        img = img / img.sum()
        bg = np.array([np.median(img[clear & (radius == r)]) if (clear & (radius == r)).any() else 0.0
                       for r in range(reach)])
        for k, (di, band) in enumerate(rays):
            light = np.bincount(di, weights=img[band], minlength=reach)[:reach]
            count = np.bincount(di, minlength=reach)[:reach]
            out[k % 2] += light - bg * count
    return out / (len(lum) * 7)


def along_tables(trained, lens):
    """{C0, S1, S2}: (2, 64) along-ray weights. C0 the trained W_f; S1 / S2 the trained W_f with
    d in ALONG_FIT replaced by the log-quadratic fit to the trained / the lens's profile, scaled so
    each family's light over ALONG_FIT is the trained one's. Also the fits' coefficients."""
    lo, hi = ALONG_FIT
    tables, coefs = {"C0": trained.copy()}, {}
    for name, src in (("S1", trained), ("S2", lens)):
        t = trained.copy()
        for f in (0, 1):
            fit, coefs[(name, f)] = log_quad_fit(src[f])
            t[f, lo:hi + 1] = fit * trained[f, lo:hi + 1].sum() / fit.sum()
        tables[name] = t
    return tables, coefs


def along_oracle(module, args, split, bank, off, scored, size, ppd, out_dir):
    """The along-ray profile oracle (decision log 2026-12-04): the trained splat model scored with
    the splat's W_f from each along_tables table. Writes train_splat_along{_eval.json, .md}."""
    params = torch.from_numpy(np.load(out_dir["fits"] / f"train_splat_lr{args.lr:g}_params.npy")).cuda()
    base, line = params[:off.line].contiguous(), params[off.line:].contiguous()
    frames = tp.train_frames(bank, *split["train_grid"])
    val_idx = set(frames[split["val_frame"]])
    fit_idx = [i for i in np.nonzero(bank["split"] == "train")[0] if int(i) not in val_idx]
    lens = lens_along(np.asarray(bank["psf"][fit_idx], np.float64))
    trained = trained_along(base.cpu().numpy(), off.profile)
    tables, coefs = along_tables(trained, lens)

    results = {}
    for name, t in tables.items():
        table = torch.tensor(t.reshape(-1), dtype=torch.float32, device="cuda")
        records, n = score(module, base, line, off, scored["test"], size, ppd, args.mips, table=table)
        val_records, _ = score(module, base, line, off, scored["val"], size, ppd, args.mips, table=table)
        results[name] = {"summary": tp.summarize(records), "records": records, "sources": n,
                         "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                 "records": val_records}}
        s = results[name]["summary"]
        print(f"{name}: val {results[name]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)

    ref = json.loads((out_dir["eval"] / f"train_splat_lr{args.lr:g}_eval.json").read_text())
    ref = ref["results"]["trained"]
    c0 = results["C0"]
    control = (abs(c0["val"]["flip"] - ref["val"]["flip"]) <= ALONG_CONTROL_TOL
               and all(abs(c0["summary"][b]["flip"] - ref["summary"][b]["flip"]) <= ALONG_CONTROL_TOL
                       for b in ("centre", "mid", "edge")))
    delta = DELTA_COMA
    gains = {name: c0["val"]["flip"] - results[name]["val"]["flip"] for name in ("S1", "S2")}
    build = control and max(gains.values()) > delta
    steps = {name: {f"{fam} d{d - 1}->{d}": float(t[f][d] / t[f][d - 1])
                    for f, fam in ((0, "even"), (1, "odd")) for d in (16, 32, 48)}
             for name, t in tables.items()}
    steps["lens"] = {f"{fam} d{d - 1}->{d}": float(lens[f][d] / lens[f][d - 1])
                     for f, fam in ((0, "even"), (1, "odd")) for d in (16, 32, 48)}

    (out_dir["eval"] / "train_splat_along_eval.json").write_text(json.dumps({
        "args": vars(args), "fit_range": ALONG_FIT, "band_px": ALONG_BAND, "clear_px": ALONG_CLEAR,
        "fit_psfs": len(fit_idx), "tables": {k: v.tolist() for k, v in tables.items()},
        "lens_profile": lens.tolist(), "fit_coefs": {f"{k[0]}_{'even' if k[1] == 0 else 'odd'}": v.tolist()
                                                     for k, v in coefs.items()},
        "steps": steps, "control": control, "delta_coma": delta, "val_gain": gains,
        "build_smooth_profile": build, "results": results}, indent=2))
    rows = [(f"{'**' if n != 'C0' else ''}{label}{'**' if n != 'C0' else ''}", results[n]["summary"])
            for n, label in (("C0", "C0 trained W (control)"), ("S1", "S1 smoothed trained W"),
                             ("S2", "S2 lens-fitted W"))]
    report = (f"# Phase 2, ray splats: along-ray profile oracle ({args.run})\n\n{tp.table(rows)}\n\n"
              f"Validation frame mean FLIP: C0 {c0['val']['flip']:.5f}, S1 {results['S1']['val']['flip']:.5f} "
              f"(gain {gains['S1']:+.5f}), S2 {results['S2']['val']['flip']:.5f} (gain {gains['S2']:+.5f}); "
              f"delta_coma {delta}.\n\nControl (C0 reproduces train_splat_lr{args.lr:g} to {ALONG_CONTROL_TOL}): "
              f"**{control}**. Build a smooth splat profile: **{build}**.\n\n"
              f"Steps W(d)/W(d-1): {json.dumps(steps)}\n\n"
              f"Design and predictions: decision log 2026-12-04 (splat along-ray profile oracle). The lens "
              f"profile is measured on the {len(fit_idx)} training PSFs outside the validation frame.\n")
    (out_dir["report"] / "train_splat_along.md").write_text(report)
    print("\n" + report)


# ---------------------------------------------- the smooth along-ray curve, trained (2026-12-04)
SPLAT_TAG = "_lr0.001"     # the trained splat model the curve run starts from (train_splat_lr0.001)


class HostFrames:
    """The training frames kept in host memory, each prepared on the GPU (tp.prepare) only when a
    step reads it: the same tensors as preparing them all up front, without holding every frame's
    full-resolution src and ref on the 8 GB card. With all 8 resident, the curve run's backward
    pushed the card past its memory and Windows paged it (minutes per step, 2026-12-05)."""

    def __init__(self, module, pairs, mips):
        self.module, self.pairs, self.mips = module, pairs, mips

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img, ref = self.pairs[i]
        return tp.prepare(self.module, img, ref, mips=self.mips)


def curve_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng):
    """The splat's smooth along-ray curve (glare.slang along_weight_curve; decision log 2026-12-04,
    smooth curve design row): ray_bright frozen; LineMLP from train_splat{SPLAT_TAG} and the curve
    from the along-ray oracle's S2 fit, trained together (--steps 0: the start only, the control).
    Writes train_splat_curve{tag}{_eval.json, _params.npy, .md}."""
    along = json.loads((out_dir["eval"] / "train_splat_along_eval.json").read_text())
    fit = along["fit_coefs"]
    smooth0 = torch.tensor(fit["S2_even"][1:] + fit["S2_odd"][1:], dtype=torch.float32).cuda()  # (b, g) x 2
    params = torch.from_numpy(np.load(out_dir["fits"] / f"train_splat{SPLAT_TAG}_params.npy")).cuda()
    base, line0 = params[:off.line].contiguous(), params[off.line:].contiguous()
    tag = f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "") + ("_init" if args.steps == 0 else "")

    curve, seconds = [], 0.0
    line, smooth = line0, smooth0
    if args.steps > 0:
        data = HostFrames(module, [tp.render(bank, sel, shape) for sel in frames], args.mips)
        val_img, val_ref, _ = scored["val"]
        val_data = HostFrames(module, [(val_img, val_ref)], args.mips)
        line, smooth, curve, seconds, _ = train(module, data, val_data, base, line0, off, args, rng, smooth0)

    results = {}
    runs = [("init", line0, smooth0)] + ([("trained", line, smooth)] if args.steps > 0 else [])
    for name, ln, sm in runs:
        records, n = score(module, base, ln, off, scored["test"], size, ppd, args.mips, curve=sm)
        val_records, _ = score(module, base, ln, off, scored["val"], size, ppd, args.mips, curve=sm)
        results[name] = {"summary": tp.summarize(records), "records": records, "sources": n,
                         "smooth": sm.cpu().tolist(),
                         "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                 "records": val_records}}
        s = results[name]["summary"]
        print(f"{name}: val {results[name]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)

    s2 = along["results"]["S2"]
    init = results["init"]
    control = (abs(init["val"]["flip"] - s2["val"]["flip"]) <= ALONG_CONTROL_TOL
               and all(abs(init["summary"][b]["flip"] - s2["summary"][b]["flip"]) <= ALONG_CONTROL_TOL
                       for b in ("centre", "mid", "edge")))
    best = json.loads((out_dir["eval"] / f"train_splat{SPLAT_TAG}_eval.json").read_text())["results"]["trained"]
    reading = {"control": control}
    if "trained" in results:
        val = results["trained"]["val"]["flip"]
        reading |= {"val_gain_vs_splat": best["val"]["flip"] - val, "val_gain_vs_s2": s2["val"]["flip"] - val,
                    "kept": control and best["val"]["flip"] - val > DELTA_COMA}
        np.save(out_dir["fits"] / f"train_splat_curve{tag}_params.npy",
                torch.cat([base, line, smooth]).cpu().numpy())

    (out_dir["eval"] / f"train_splat_curve{tag}_eval.json").write_text(json.dumps({
        "environment": environment(module.device), "args": vars(args), "start": f"train_splat{SPLAT_TAG}",
        "offsets": off._asdict(), "smooth0": smooth0.cpu().tolist(), "seconds": seconds, "curve": curve,
        "s2_oracle": {"summary": s2["summary"], "val_flip": s2["val"]["flip"]},
        "splat_best": {"summary": best["summary"], "val_flip": best["val"]["flip"]},
        "delta_coma": DELTA_COMA, "reading": reading, "results": results}, indent=2))
    rows = [("splat, stepped W (train_splat" + SPLAT_TAG + ")", best["summary"]),
            ("S2 oracle (lens-fitted curve, untrained)", s2["summary"])]
    rows += [(("curve at start (S2 fit)" if n == "init" else "**curve + LineMLP trained**"), r["summary"])
             for n, r in results.items()]
    val = (f"Validation frame mean FLIP: splat {best['val']['flip']:.5f}, S2 oracle {s2['val']['flip']:.5f}, "
           + ", ".join(f"{n} {r['val']['flip']:.5f}" for n, r in results.items()) + ".\n\n")
    report = (f"# Phase 2, ray splats: smooth along-ray curve ({args.run})\n\n{tp.table(rows)}\n\n{val}"
              f"Control (the start reproduces the S2 oracle to {ALONG_CONTROL_TOL}): **{control}**. "
              f"Reading: {json.dumps(reading)}.\n\n"
              f"Design and predictions: decision log 2026-12-04 (smooth curve design row). ray_bright "
              f"frozen; LineMLP from train_splat{SPLAT_TAG} and the curve from S2's fit, {args.steps} steps, "
              f"lr {args.lr:g}, seed {args.seed}, {seconds:.0f} s.\n")
    (out_dir["report"] / f"train_splat_curve{tag}.md").write_text(report)
    print("\n" + report)


# -------------------------------------------------------------- LineMLP pre-fitted to the lens
PREFIT_START = "train_splat_curve_lr0.001"     # the current best's splat model: its LineMLP and curve
PREFIT_STEPS = 2000
PREFIT_STEPS_WIDE = 5000                        # LineMLPWide (the capacity probe's w32 kept falling)
PREFIT_LR = 1e-2
PREFIT_D = (12.0, 16.0, 24.0, 32.0, 48.0)       # px along the ray where the lines are compared
PREFIT_MU_PX = 0.1                              # the pre-fit loss's scales: offset (px), ln width
PREFIT_LNSIGMA = 0.1


def line_targets(module, line, positions, shape):
    """LineMLP's (a, b, a', b') at sources `positions`, (S, RAYS, 4), or (S, RAYS, 3, 4) per
    colour channel (LineRGBMLP), differentiable in line."""
    h, w = shape[:2]
    pix = torch.tensor(np.asarray(positions, np.float32), device="cuda")
    v = module.source_field(pixel=pix, size=spy.int2(w, h))
    return torch.stack([line_params(module, line, v, k) for k in range(spike_layout(module).rays)], 1)


def line_curves(lp):
    """Offset (px) and ln width at PREFIT_D of lines lp (..., 4): glare.slang splat_line_at."""
    d = torch.tensor(PREFIT_D, dtype=lp.dtype, device=lp.device) if torch.is_tensor(lp) else np.asarray(PREFIT_D)
    lib = torch if torch.is_tensor(lp) else np
    mu = lp[..., 0:1] + lp[..., 1:2] * d / 16.0
    ln_sigma = lp[..., 2:3] + lp[..., 3:4] * lib.log(d / 16.0)
    return mu, ln_sigma


def prefit_lines(module, line0, positions, targets, shape, log, steps=PREFIT_STEPS):
    """LineMLP fitted (Adam, `steps`, PREFIT_LR) from line0 to the lens's lines `targets`
    (S, RAYS, 4) at the training sources: offset and ln width at PREFIT_D, in units of
    PREFIT_MU_PX and PREFIT_LNSIGMA."""
    line = line0.clone().requires_grad_(True)
    mu_t, ls_t = (torch.tensor(x, dtype=torch.float32, device="cuda") for x in line_curves(targets))
    opt = torch.optim.Adam([line], lr=PREFIT_LR)
    for step in range(steps + 1):
        mu, ls = line_curves(line_targets(module, line, positions, shape))
        l_mu = (((mu - mu_t) / PREFIT_MU_PX) ** 2).mean()
        l_ls = (((ls - ls_t) / PREFIT_LNSIGMA) ** 2).mean()
        loss = l_mu + l_ls
        if step % 250 == 0:
            log.append({"step": step, "mu": l_mu.item(), "ln_sigma": l_ls.item()})
            print(f"pre-fit {step:5d}: offset {l_mu.item():.4f}  ln width {l_ls.item():.4f}", flush=True)
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return line.detach()


def line_table(module, lines_by_name, fits, positions, shape):
    """Per H bin and r in PREFIT_D: medians of each named LineMLP's width and |offset error| at
    the given sources, against their fitted lines `fits` (S, RAYS, 4); and the edge's width slope
    (ln sigma at 48 px - at 12 px)."""
    h, w = shape[:2]
    H = np.array([tp.field_height(x, y, w, h) for x, y in positions])
    bins = {name: (H >= lo) & (H < hi) for name, lo, hi in tp.BINS}
    mu_f, ls_f = line_curves(fits)
    out = {}
    for name, lp in lines_by_name.items():
        mu, ls = line_curves(lp)
        out[name] = {b: {"sigma": np.median(np.exp(ls[m]), axis=(0, 1)).tolist(),
                         "mu_err": np.median(np.abs(mu[m] - mu_f[m]), axis=(0, 1)).tolist(),
                         "slope": float(np.median(ls[m][..., -1] - ls[m][..., 0]))}
                     for b, m in bins.items()}
    out["fit"] = {b: {"sigma": np.median(np.exp(ls_f[m]), axis=(0, 1)).tolist(), "mu_err": [0.0] * len(PREFIT_D),
                      "slope": float(np.median(ls_f[m][..., -1] - ls_f[m][..., 0]))} for b, m in bins.items()}
    return out


def prefit_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng):
    """--prefit-lines (decision log 2026-12-05, LineMLP pre-fit row): targets from the training
    PSFs (1x fits), the 1x check on the test PSFs, the pre-fit from PREFIT_START's LineMLP, then
    the fine-tune with PREFIT_START's curve. Writes train_splat_prefit{tag}{_eval.json,
    _params.npy, .md} and, for the glow step, the pre-fit alone as train_splat_prefit{tag}_init.
    --line-hidden 32 (decision log 2026-12-06, wider LineMLP row): LineMLPWide instead, from
    init_params (seed) with the targets' mean as its output bias, PREFIT_STEPS_WIDE steps; the
    runs are named train_splat_prefit_w32{tag}."""
    import error_split as es
    import line_oracle as lo
    tag = f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "")
    wide = args.line_hidden != line_mlp(module).hidden
    assert not wide or args.line_hidden == line_mlp(module, wide=True).hidden, "--line-hidden: 8 or 32"
    name = f"train_splat_prefit{'_w%d' % args.line_hidden if wide else ''}{tag}"
    start = torch.from_numpy(np.load(out_dir["fits"] / f"{PREFIT_START}_params.npy")).cuda()
    base, line_s, curve_s, _ = split_splat(module, start, off)
    train_sel = bank["split"] == "train"
    train_pos = [tuple(int(v) for v in p) for p in bank["pos_px"][train_sel]]
    test_img, test_ref, test_pos = scored["test"]
    test_psfs = bank["psf"][bank["split"] == "test"]
    test_bank_pos = [tuple(int(v) for v in p) for p in bank["pos_px"][bank["split"] == "test"]]
    assert test_bank_pos == [tuple(int(v) for v in p) for p in test_pos], "test sources out of order"
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        targets = np.stack(list(pool.map(lo.pixel_lines, bank["psf"][train_sel])))
        test_fits = np.stack(list(pool.map(lo.pixel_lines, test_psfs)))
    print(f"lines fitted on {len(targets)} training and {len(test_fits)} test PSFs "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)

    prefit_log = []
    steps = PREFIT_STEPS
    line_0 = line_s
    if wide:
        net = line_mlp(module, wide=True)
        line_0 = init_params(torch.Generator().manual_seed(args.seed), net)
        line_0[-net.outputs:] = torch.tensor(targets.reshape(-1, net.outputs).mean(0), dtype=line_0.dtype)
        line_0, steps = line_0.cuda(), PREFIT_STEPS_WIDE
    line_p = prefit_lines(module, line_0, train_pos, targets, shape, prefit_log, steps)
    with torch.no_grad():
        held_out = line_table(module, {"current": line_targets(module, line_s, test_pos, shape).cpu().numpy(),
                                       "pre-fit": line_targets(module, line_p, test_pos, shape).cpu().numpy()},
                              test_fits, test_pos, shape)

    data = HostFrames(module, [tp.render(bank, sel, shape) for sel in frames], args.mips)
    val_img, val_ref, _ = scored["val"]
    val_data = HostFrames(module, [(val_img, val_ref)], args.mips)
    line_t, curve_t, curve_log, seconds, _ = train(module, data, val_data, base, line_p, off, args, rng, curve_s)
    with torch.no_grad():
        held_out["fine-tuned"] = line_table(
            module, {"x": line_targets(module, line_t, test_pos, shape).cpu().numpy()},
            test_fits, test_pos, shape)["x"]

    current = json.loads((out_dir["eval"] / f"{PREFIT_START}_eval.json").read_text())["results"]["trained"]
    results = {}
    for which, ln, cv in (("init", line_p, curve_s), ("trained", line_t, curve_t)):
        records, n = score(module, base, ln, off, scored["test"], size, ppd, args.mips, curve=cv)
        val_records, _ = score(module, base, ln, off, scored["val"], size, ppd, args.mips, curve=cv)
        results[which] = {"summary": tp.summarize(records), "records": records, "sources": n,
                          "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                  "records": val_records}}
        s = results[which]["summary"]
        print(f"{which}: val {results[which]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)
    # check (last: slangpy fixes each entry point's differentiability at its first call, so the
    # no-grad render waits until training is done): the 1x fits drawn as line_oracle.py's lens
    # line score as its 5x fits
    best = torch.from_numpy(np.load(Path(run_dir(tp.EXPERIMENT, args.run, "fits", es.MODEL[0]))
                                    / f"{es.MODEL[1]}_params.npy")).cuda()
    fit_at = dict(zip(test_bank_pos, test_fits))

    def lens_lines(sources, lines):
        out = lines.clone()
        for i, (x, y) in enumerate(sources[:, :2].long().cpu().numpy()):
            if (int(x), int(y)) in fit_at:
                out[i] = torch.tensor(fit_at[(int(x), int(y))], dtype=out.dtype, device=out.device)
        return out
    frame = lo.render(module, test_img, test_ref.astype(np.float32), best, lens_lines)
    check_sum = tp.summarize(tp.window_records(frame, test_ref, test_pos, size, ppd))
    five = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", lo.STUDY)) / "line_oracle_eval.json")
                      .read_text())["results"]["lens line"]
    check = all(abs(check_sum[b]["flip"] - five[b]["flip"]) <= DELTA_COMA for b in ("centre", "mid", "edge"))
    print("1x check: " + " / ".join(f"{check_sum[b]['flip']:.4f} vs {five[b]['flip']:.4f}"
                                    for b in ("centre", "mid", "edge")) + f": {check}", flush=True)

    common = {"environment": environment(module.device), "args": vars(args), "start": PREFIT_START,
              "offsets": off._asdict(), "line_hidden": args.line_hidden,
              "prefit": {"steps": steps, "lr": PREFIT_LR, "d": PREFIT_D,
                                                     "scales": [PREFIT_MU_PX, PREFIT_LNSIGMA], "log": prefit_log},
              "check_1x": {"summary": check_sum, "five_x": five, "passed": check},
              "held_out_lines": held_out, "current": {"summary": current["summary"], "val_flip": current["val"]["flip"]}}
    np.save(out_dir["fits"] / f"{name}_init_params.npy", torch.cat([base, line_p, curve_s]).cpu().numpy())
    np.save(out_dir["fits"] / f"{name}_params.npy", torch.cat([base, line_t, curve_t]).cpu().numpy())
    (out_dir["eval"] / f"{name}_init_eval.json").write_text(json.dumps(
        {**common, "note": "the pre-fit alone; 'trained' holds its scores, for train_glow --splat-base",
         "results": {"trained": results["init"]}}, indent=2))
    (out_dir["eval"] / f"{name}_eval.json").write_text(json.dumps(
        {**common, "seconds": seconds, "curve": curve_log, "results": results}, indent=2))

    def lines_md(b):
        return "\n".join(f"| {b} | {n} | " + " / ".join(f"{s:.3f}" for s in v[b]["sigma"]) + " | "
                         + " / ".join(f"{e:.3f}" for e in v[b]["mu_err"]) + f" | {v[b]['slope']:+.3f} |"
                         for n, v in held_out.items())
    rows = [("current best's splat model (" + PREFIT_START + ")", current["summary"]),
            ("pre-fit only", results["init"]["summary"]), ("**pre-fit + fine-tuned**", results["trained"]["summary"])]
    report = (f"# Phase 2, ray splats: LineMLP ({args.line_hidden} hidden) pre-fitted to the lens's lines "
              f"({args.run})\n\n{tp.table(rows)}\n\n"
              f"Validation frame mean FLIP: current {current['val']['flip']:.5f}, pre-fit "
              f"{results['init']['val']['flip']:.5f}, **fine-tuned {results['trained']['val']['flip']:.5f}**. "
              f"1x check (the 1x fits as line_oracle's lens line, vs its 5x fits, within {DELTA_COMA:g}): "
              f"**{check}** (" + " / ".join(f"{check_sum[b]['flip']:.4f} vs {five[b]['flip']:.4f}"
                                            for b in ("centre", "mid", "edge")) + ").\n\n"
              "## Lines at the held-out test sources\n\n"
              f"Width sigma (px) and |offset - fit's| (px) at d = {', '.join(f'{d:g}' for d in PREFIT_D)} px, "
              "and the width slope ln sigma(48) - ln sigma(12); medians.\n\n"
              "| bin | lines | sigma | offset error | slope |\n|---|---|---|---|---|\n"
              + "\n".join(lines_md(b) for b in ("centre", "mid", "edge")) + "\n\n"
              f"Design and predictions: decision log 2026-12-05 (LineMLP pre-fit row)"
              + (", 2026-12-06 (wider LineMLP row)" if wide else "") + ". ray_bright frozen; "
              f"LineMLP ({args.line_hidden} hidden) pre-fitted on {len(targets)} training PSFs ({steps} steps, "
              f"lr {PREFIT_LR:g}), "
              f"then LineMLP and the curve fine-tuned, {args.steps} steps, lr {args.lr:g}, seed {args.seed}, "
              f"{seconds:.0f} s.\n")
    (out_dir["report"] / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


# ------------------------------------------------ a splat line per colour channel (2026-12-06)
RGB_START = "train_splat_prefit_w32_lr0.001"   # the current best's splat model (radial_glow's start)
RGB_TARGETS = "rgb_targets.npz"                 # stage 0's per-channel lines (rgb_targets.py)
RGB_SPREAD_D = 32.0                             # px along the ray: the held-out check's B - R offset
RGB_FIELD_MIN = 0.3                             # |field_dir . n_k| above which B - R is read signed
RGB_CONTROL_TOL = 1e-5


def signed_spread(lines, positions, shape):
    """The channels' B - R offset (px) at RGB_SPREAD_D of lines (S, RAYS, 3, 4), signed by the
    field direction across each ray, (B - R) sign(field_dir . n_k), n_k = (-sin, cos) of ray k's
    angle k pi / 7 (glare.slang RAY_DIRS; ceiling.xs_geometry's d): {bin: median over the rays
    with |field_dir . n_k| > RGB_FIELD_MIN} (stage 0 amendment, decision log 2026-12-06)."""
    h, w = shape[:2]
    pos = np.asarray(positions, np.float64)
    f = pos + 0.5 - np.array([w / 2, h / 2])
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    a = np.arange(lines.shape[1]) * np.pi / 7
    fn = f @ np.stack([-np.sin(a), np.cos(a)])                       # (S, RAYS)
    mu = lines[..., 0] + lines[..., 1] * RGB_SPREAD_D / 16.0         # (S, RAYS, 3)
    spread = (mu[..., 2] - mu[..., 0]) * np.sign(fn)
    H = np.array([tp.field_height(x, y, w, h) for x, y in positions])
    out = {}
    for name, lo_, hi in tp.BINS:
        m = ((H >= lo_) & (H < hi))[:, None] & (np.abs(fn) > RGB_FIELD_MIN)
        out[name] = float(np.median(spread[m])) if m.any() else float("nan")
    return out


def rgb_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng):
    """--prefit-lines --line-rgb (decision log 2026-12-06, splat line per colour channel row,
    stage 2): LineRGBMLP copied from RGB_START's LineMLPWide (every channel the grey line), pre-fitted
    to stage 0's per-channel targets (PREFIT_STEPS_WIDE steps), then LineRGBMLP and the curve
    fine-tuned as the 32-wide run. Control: the copied init reproduces RGB_START to
    RGB_CONTROL_TOL. Held out: the lines per channel against per-channel fits of the test PSFs,
    and the channels' field-signed B - R offset. Writes train_splat_prefit_w32_rgb{tag}{_eval.json,
    _params.npy, .md} and the pre-fit alone as ..._init."""
    import line_oracle as lo
    import rgb_targets as rt
    tag = f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "")
    name = f"train_splat_prefit_w32_rgb{tag}"
    start = torch.from_numpy(np.load(out_dir["fits"] / f"{RGB_START}_params.npy")).cuda()
    base, line_s, curve_s, _ = split_splat(module, start, off)
    line_c = rgb_from_grey(module, line_s)
    train_pos = [tuple(int(v) for v in p) for p in bank["pos_px"][bank["split"] == "train"]]
    with np.load(out_dir["eval"] / RGB_TARGETS) as z:
        assert [tuple(int(v) for v in p) for p in z["pos_px"]] == train_pos, "stage 0's sources differ"
        targets, targets_grey = z["targets"], z["targets_grey"]                # (S, RAYS, 3, 4), (S, RAYS, 4)
    test_pos = scored["test"][2]
    test_bank_pos = [tuple(int(v) for v in p) for p in bank["pos_px"][bank["split"] == "test"]]
    assert test_bank_pos == [tuple(int(v) for v in p) for p in test_pos], "test sources out of order"
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        fitted = list(pool.map(rt.fit_psf, bank["psf"][bank["split"] == "test"]))
    test_fits = np.stack([[[lo.splat_form(r[1][k, c]) for c in range(3)] for k in range(r[1].shape[0])]
                          for r in fitted])                                      # (S, RAYS, 3, 4)
    print(f"per-channel lines fitted on {len(test_fits)} test PSFs ({time.perf_counter() - t0:.0f} s)",
          flush=True)

    prefit_log = []
    line_p = prefit_lines(module, line_c, train_pos, targets, shape, prefit_log, PREFIT_STEPS_WIDE)
    with torch.no_grad():
        grey_test = line_targets(module, line_s, test_pos, shape).cpu().numpy()        # (S, RAYS, 4)
        copy_test = line_targets(module, line_c, test_pos, shape).cpu().numpy()        # (S, RAYS, 3, 4)
        copy_err = float(np.abs(copy_test - grey_test[:, :, None]).max())
        assert copy_err <= RGB_CONTROL_TOL, f"the copied init isn't the grey line: {copy_err:.2e}"
        # the grey line's pre-fit loss against stage 0's grey targets: where the 32-wide sits on
        # these targets, against which the per-channel pre-fit's last loss is read
        grey_train = line_targets(module, line_s, train_pos, shape)
        mu, ls = line_curves(grey_train)
        mu_t, ls_t = (torch.tensor(x, dtype=torch.float32, device="cuda") for x in line_curves(targets_grey))
        grey_loss = {"mu": (((mu - mu_t) / PREFIT_MU_PX) ** 2).mean().item(),
                     "ln_sigma": (((ls - ls_t) / PREFIT_LNSIGMA) ** 2).mean().item()}
        prefit_test = line_targets(module, line_p, test_pos, shape).cpu().numpy()
    print(f"copied init vs the grey line: max |diff| {copy_err:.1e}; the grey line on stage 0's grey "
          f"targets: offset {grey_loss['mu']:.4f}  ln width {grey_loss['ln_sigma']:.4f}", flush=True)

    data = HostFrames(module, [tp.render(bank, sel, shape) for sel in frames], args.mips)
    val_img, val_ref, _ = scored["val"]
    val_data = HostFrames(module, [(val_img, val_ref)], args.mips)
    line_t, curve_t, curve_log, seconds, _ = train(module, data, val_data, base, line_p, off, args, rng, curve_s)
    with torch.no_grad():
        tuned_test = line_targets(module, line_t, test_pos, shape).cpu().numpy()
    np.save(out_dir["fits"] / f"{name}_init_params.npy", torch.cat([base, line_p, curve_s]).cpu().numpy())
    np.save(out_dir["fits"] / f"{name}_params.npy", torch.cat([base, line_t, curve_t]).cpu().numpy())

    lines_at = {"current": np.repeat(grey_test[:, :, None], 3, 2), "pre-fit": prefit_test,
                "fine-tuned": tuned_test}
    held_out = {ch: line_table(module, {n: v[:, :, c] for n, v in lines_at.items()}, test_fits[:, :, c],
                               test_pos, shape) for c, ch in enumerate("RGB")}
    spread = {n: signed_spread(v, test_pos, shape) for n, v in (("lens", test_fits), ("pre-fit", prefit_test),
                                                               ("fine-tuned", tuned_test))}
    lens_e, model_e = spread["lens"]["edge"], spread["fine-tuned"]["edge"]
    spread_check = bool(np.sign(model_e) == np.sign(lens_e) and abs(model_e - lens_e) <= 0.5 * abs(lens_e))
    print(f"held-out edge B - R at {RGB_SPREAD_D:g} px (field-signed): lens {lens_e:+.3f}, pre-fit "
          f"{spread['pre-fit']['edge']:+.3f}, fine-tuned {model_e:+.3f}: {spread_check}", flush=True)

    current = json.loads((out_dir["eval"] / f"{RGB_START}_eval.json").read_text())["results"]["trained"]
    results = {}
    for which, ln, cv in (("copied", line_c, curve_s), ("init", line_p, curve_s), ("trained", line_t, curve_t)):
        records, n = score(module, base, ln, off, scored["test"], size, ppd, args.mips, curve=cv)
        val_records, _ = score(module, base, ln, off, scored["val"], size, ppd, args.mips, curve=cv)
        results[which] = {"summary": tp.summarize(records), "records": records, "sources": n,
                          "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                  "records": val_records}}
        s = results[which]["summary"]
        print(f"{which}: val {results[which]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)
    bins = ("centre", "mid", "edge")
    cp = results["copied"]
    control = (abs(cp["val"]["flip"] - current["val"]["flip"]) <= RGB_CONTROL_TOL
               and all(abs(cp["summary"][b]["flip"] - current["summary"][b]["flip"]) <= RGB_CONTROL_TOL
                       for b in bins))
    tr = results["trained"]
    reading = {"control": control, "copy_max_diff": copy_err, "held_out_spread": spread_check,
               "val_gain_vs_start": current["val"]["flip"] - tr["val"]["flip"],
               "test_gain_vs_start": {b: current["summary"][b]["flip"] - tr["summary"][b]["flip"] for b in bins}}
    print(f"control (the copied init reproduces {RGB_START} to {RGB_CONTROL_TOL:g}): {control}", flush=True)

    common = {"environment": environment(module.device), "args": vars(args), "start": RGB_START,
              "offsets": off._asdict(), "line_param_count": line_c.numel(),
              "prefit": {"steps": PREFIT_STEPS_WIDE, "lr": PREFIT_LR, "d": PREFIT_D,
                         "scales": [PREFIT_MU_PX, PREFIT_LNSIGMA], "log": prefit_log,
                         "grey_line_on_grey_targets": grey_loss},
              "held_out_lines": held_out, "held_out_spread": spread, "spread_d_px": RGB_SPREAD_D,
              "field_min": RGB_FIELD_MIN, "delta_coma": DELTA_COMA, "reading": reading,
              "current": {"summary": current["summary"], "val_flip": current["val"]["flip"]}}
    (out_dir["eval"] / f"{name}_init_eval.json").write_text(json.dumps(
        {**common, "note": "the pre-fit alone; 'trained' holds its scores, for train_glow --splat-base",
         "results": {"trained": results["init"]}}, indent=2))
    (out_dir["eval"] / f"{name}_eval.json").write_text(json.dumps(
        {**common, "seconds": seconds, "curve": curve_log, "results": results}, indent=2))

    def lines_md(ch, b):
        return "\n".join(f"| {b} | {ch} | {n} | " + " / ".join(f"{s:.3f}" for s in v[b]["sigma"]) + " | "
                         + " / ".join(f"{e:.3f}" for e in v[b]["mu_err"]) + f" | {v[b]['slope']:+.3f} |"
                         for n, v in held_out[ch].items())
    rows = [(f"current best's splat model ({RGB_START})", current["summary"]),
            ("copied init (control)", cp["summary"]), ("pre-fit only", results["init"]["summary"]),
            ("**pre-fit + fine-tuned**", tr["summary"])]
    last = prefit_log[-1]
    report = (f"# Phase 2, ray splats: a splat line per colour channel, stage 2 ({args.run})\n\n"
              f"{tp.table(rows)}\n\n"
              f"Validation frame mean FLIP: current {current['val']['flip']:.5f}, copied "
              f"{cp['val']['flip']:.5f}, pre-fit {results['init']['val']['flip']:.5f}, **fine-tuned "
              f"{tr['val']['flip']:.5f}** (gain {reading['val_gain_vs_start']:+.5f}; delta_coma {DELTA_COMA:g}). "
              f"Control (the copied init reproduces {RGB_START} to {RGB_CONTROL_TOL:g}): **{control}** "
              f"(lines: max |diff| {copy_err:.1e}). No glow: the rule is read at stage 4, after the glow "
              f"refit (stage 3).\n\n"
              f"Pre-fit: last loss offset {last['mu']:.4f} / ln width {last['ln_sigma']:.4f} (per channel "
              f"targets); the grey line on stage 0's grey targets {grey_loss['mu']:.4f} / "
              f"{grey_loss['ln_sigma']:.4f}.\n\n"
              "## Channels' spread at the held-out test sources\n\n"
              f"B - R offset (px) at {RGB_SPREAD_D:g} px, signed by the field direction across the ray "
              f"(rays with |field_dir . n_k| > {RGB_FIELD_MIN:g}); medians.\n\n"
              "| lines | centre | mid | edge |\n|---|---|---|---|\n"
              + "\n".join(f"| {n} | " + " | ".join(f"{v[b]:+.3f}" for b in bins) + " |" for n, v in spread.items())
              + f"\n\nHeld-out check (edge: the lens's sign, within 50 % of its median): **{spread_check}**.\n\n"
              "## Lines per channel at the held-out test sources\n\n"
              f"Width sigma (px) and |offset - the channel's fit| (px) at d = "
              f"{', '.join(f'{d:g}' for d in PREFIT_D)} px, and the width slope ln sigma(48) - ln sigma(12); "
              "medians. 'current' is the grey line, against each channel's fit.\n\n"
              "| bin | channel | lines | sigma | offset error | slope |\n|---|---|---|---|---|---|\n"
              + "\n".join(lines_md(ch, b) for b in bins for ch in "RGB") + "\n\n"
              f"Design and predictions: decision log 2026-12-06 (splat line per colour channel row). "
              f"ray_bright frozen; LineRGBMLP copied from {RGB_START}'s LineMLPWide, pre-fitted on "
              f"{len(targets)} training PSFs ({PREFIT_STEPS_WIDE} steps, lr {PREFIT_LR:g}), then LineRGBMLP "
              f"and the curve fine-tuned, {args.steps} steps, lr {args.lr:g}, seed {args.seed}, {seconds:.0f} s.\n")
    (out_dir["report"] / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


# ------------------------------------------------------------- the splat light budget (2026-12-07)
BUDGET_START = "train_splat_prefit_w32_rgb_lr0.001"   # the current best's splat model (radial_glow's start)
BUDGET_CONTROL_TOL = 1e-5
BUDGET_A_HIGH = 0.8                                   # |a| above which a ray counts as near A_MAX (1)
BUDGET_ORACLE = ("ray_light", "light_oracle_eval.json", "CG1")   # the held-out comparison's fits


def light_summary(module, base, line_light, curve, off, positions, shape):
    """At sources `positions`: per H bin, medians over (source, ray) of the grey ln gain a (the
    channel mean), the tilt alpha and a_B - a_R (light_oracle.param_summary's keys); the share of
    (source, ray, channel) with |a| > BUDGET_A_HIGH; and the light taken from each source's pixel
    as a share of its splat light, per channel, sum_k gain_k splat_light_added_k,c."""
    h, w = shape[:2]
    pix = torch.tensor(np.asarray(positions, np.float32), device="cuda")
    rays = spike_layout(module).rays
    al = source_light(module, torch.cat([pix, torch.zeros(len(pix), 3, device="cuda")], 1), line_light, shape)
    v = module.source_field(pixel=pix, size=spy.int2(w, h))
    gains = torch.stack([module.ray_gain(v=v, params=base, offset=off.bright, ray=k) for k in range(rays)],
                        1) / (rays / 2)
    share = torch.zeros(len(pix), 3, device="cuda")
    for k in range(rays):
        fam = torch.full((len(pix),), k % 2, device="cuda", dtype=torch.int32)
        for c in range(3):
            added = module.splat_light_added_pass(al=torch.stack([al[:, k, c], al[:, k, 3]], -1).contiguous(),
                                                  family=fam, params=base, profile=off.profile, curve=curve)
            share[:, c] += gains[:, k] * added
    al, share = al.cpu().numpy(), share.cpu().numpy()
    H = np.array([tp.field_height(x, y, w, h) for x, y in positions])
    out = {}
    for name, lo_, hi in tp.BINS:
        m = (H >= lo_) & (H < hi)
        if not m.any():
            continue
        p = al[m].reshape(-1, 4)
        out[name] = {"a": float(np.median(p[:, :3].mean(1))), "alpha": float(np.median(p[:, 3])),
                     "a_b_minus_r": float(np.median(p[:, 2] - p[:, 0])),
                     "a_high_share": float((np.abs(p[:, :3]) > BUDGET_A_HIGH).mean()),
                     "taken_median": np.median(share[m], 0).tolist(), "taken_max": share[m].max(0).tolist(),
                     "taken_min": share[m].min(0).tolist()}
    return out


def budget_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng):
    """--splat-budget (decision log 2026-12-07, a splat light budget design row, stage 2): from
    BUDGET_START (LineRGBMLP and the curve), SplatLightMLP initialised from BrightMLP's hidden layer
    with zero outputs (light_init), then SplatLightMLP, LineRGBMLP and the curve trained together;
    no pre-fit. Control: the zero init reproduces BUDGET_START to BUDGET_CONTROL_TOL. Held out:
    the factors at the test sources against the light oracle's CG1 fits. Writes
    train_splat_budget{tag}{_eval.json, _params.npy, .md}; the weights file is
    [ray_bright][LineRGBMLP][curve][SplatLightMLP] (split_splat with n_tail = SplatLightMLP's count)."""
    tag = f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "")
    name = f"train_splat_budget{tag}"
    start = torch.from_numpy(np.load(out_dir["fits"] / f"{BUDGET_START}_params.npy")).cuda()
    base, line_s, curve_s, _ = split_splat(module, start, off)
    assert is_rgb(module, line_s), f"{BUDGET_START} has no per-channel lines"
    light0 = light_init(module, base, off)
    base_before = base.clone()

    data = HostFrames(module, [tp.render(bank, sel, shape) for sel in frames], args.mips)
    val_img, val_ref, _ = scored["val"]
    val_data = HostFrames(module, [(val_img, val_ref)], args.mips)
    line_t, curve_t, curve_log, seconds, light_t = train(module, data, val_data, base, line_s, off, args, rng,
                                                         curve_s, light0)
    assert torch.equal(base, base_before), "the frozen ray_bright weights changed"
    np.save(out_dir["fits"] / f"{name}_params.npy", torch.cat([base, line_t, curve_t, light_t]).cpu().numpy())

    # after training (slangpy fixes each entry point's differentiability at its first call)
    results = {}
    for which, ln, cv, lt in (("start", line_s, curve_s, None), ("init", line_s, curve_s, light0),
                              ("trained", line_t, curve_t, light_t)):
        records, n = score(module, base, ln, off, scored["test"], size, ppd, args.mips, curve=cv, light=lt)
        val_records, _ = score(module, base, ln, off, scored["val"], size, ppd, args.mips, curve=cv, light=lt)
        results[which] = {"summary": tp.summarize(records), "records": records, "sources": n,
                          "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                  "records": val_records}}
        s = results[which]["summary"]
        print(f"{which}: val {results[which]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)
    with torch.no_grad():
        core = {}
        for which, ln, cv, lt in (("init", line_s, curve_s, light0), ("trained", line_t, curve_t, light_t)):
            core[which] = float(np.mean([tp.ee_loss(forward(module, m, src, base, ln, off, curve=cv, light=lt),
                                                    ref, src).item() for m, src, ref in data]))
        test_pos = scored["test"][2]
        held = {"init": light_summary(module, base, light0, curve_s, off, test_pos, shape),
                "trained": light_summary(module, base, light_t, curve_t, off, test_pos, shape)}
    print(f"core loss over the training frames: init {core['init']:.4e}, trained {core['trained']:.4e}",
          flush=True)

    current = json.loads((out_dir["eval"] / f"{BUDGET_START}_eval.json").read_text())["results"]["trained"]
    bins = ("centre", "mid", "edge")
    st, it, tr = results["start"], results["init"], results["trained"]
    control = all(abs(it["summary"][b]["flip"] - st["summary"][b]["flip"]) <= BUDGET_CONTROL_TOL for b in bins) \
        and abs(it["val"]["flip"] - st["val"]["flip"]) <= BUDGET_CONTROL_TOL
    start_matches = all(abs(st["summary"][b]["flip"] - current["summary"][b]["flip"]) <= BUDGET_CONTROL_TOL
                        for b in bins)
    oracle = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", BUDGET_ORACLE[0])) / BUDGET_ORACLE[1])
                        .read_text())["fitted"][BUDGET_ORACLE[2]]
    o_e, m_e = oracle["edge"]["a_b_minus_r"], held["trained"]["edge"]["a_b_minus_r"]
    held_check = bool(np.sign(m_e) == np.sign(o_e) and abs(m_e - o_e) <= 0.5 * abs(o_e))
    reading = {"control": bool(control), "start_reproduces_eval": bool(start_matches),
               "held_out_b_minus_r": held_check,
               "val_gain_vs_start": st["val"]["flip"] - tr["val"]["flip"],
               "test_gain_vs_start": {b: st["summary"][b]["flip"] - tr["summary"][b]["flip"] for b in bins},
               "core_loss": core}
    print(f"control (the zero init reproduces the start to {BUDGET_CONTROL_TOL:g}): {control}; the start "
          f"reproduces {BUDGET_START}'s eval: {start_matches}; held-out edge B - R: model {m_e:+.3f}, oracle "
          f"{o_e:+.3f}: {held_check}", flush=True)

    (out_dir["eval"] / f"{name}_eval.json").write_text(json.dumps({
        "environment": environment(module.device), "args": vars(args), "start": BUDGET_START,
        "offsets": off._asdict(), "light_param_count": light0.numel(),
        "layout": "[ray_bright][LineRGBMLP][curve][SplatLightMLP]", "a_high": BUDGET_A_HIGH,
        "seconds": seconds, "curve": curve_log, "held_out": held, "oracle_cg1": oracle,
        "delta_coma": DELTA_COMA, "reading": reading, "results": results,
        "current": {"summary": current["summary"], "val_flip": current["val"]["flip"]}}, indent=2))

    rows = [(f"start ({BUDGET_START})", st["summary"]), ("zero light net (control)", it["summary"]),
            ("**light budget trained**", tr["summary"])]
    hl = ["| factors | bin | a (grey) | alpha | a_B - a_R | share |a| > " + f"{BUDGET_A_HIGH:g}"
          + " | light taken R / G / B (median, max) |", "|---|---|---|---|---|---|---|"]
    for b in bins:
        v = held["trained"][b]
        hl.append(f"| model | {b} | {v['a']:+.3f} | {v['alpha']:+.3f} | {v['a_b_minus_r']:+.3f} | "
                  f"{v['a_high_share']:.1%} | " + " / ".join(f"{x:.3%}" for x in v["taken_median"]) + ", "
                  + " / ".join(f"{x:.3%}" for x in v["taken_max"]) + " |")
        o = oracle[b]
        hl.append(f"| oracle CG1 | {b} | {o['a']:+.3f} | {o['alpha']:+.3f} | {o['a_b_minus_r']:+.3f} | | |")
    report = (f"# Phase 2, ray splats: the splat light budget, stage 2 ({args.run})\n\n{tp.table(rows)}\n\n"
              f"Validation frame mean FLIP: start {st['val']['flip']:.5f}, zero init {it['val']['flip']:.5f}, "
              f"**trained {tr['val']['flip']:.5f}** (gain {reading['val_gain_vs_start']:+.5f}; delta_coma "
              f"{DELTA_COMA:g}). Control (the zero init reproduces the start to {BUDGET_CONTROL_TOL:g}): "
              f"**{control}**; the start reproduces {BUDGET_START}'s eval: **{start_matches}**. No glow: the rule "
              f"is read at stage 4, after the glow refit (stage 3).\n\n"
              f"Core loss (the 0.02-weighted encircled-energy term, unweighted, mean over the training frames): "
              f"init {core['init']:.4e}, trained {core['trained']:.4e}.\n\n"
              "## Light factors at the held-out test sources\n\n"
              "Medians over (source, ray): ln gain a (channel mean), tilt alpha, a_B - a_R; the share of "
              f"(source, ray, channel) with |a| > {BUDGET_A_HIGH:g}; the light taken from the source pixel as a "
              "share of the source's splat light. The oracle's CG1 is fitted inside the current best (with "
              "its glow).\n\n" + "\n".join(hl) + "\n\n"
              f"Held-out check (edge a_B - a_R: the oracle's sign, within 50 % of its median): **{held_check}**.\n\n"
              f"Design and predictions: decision log 2026-12-07 (a splat light budget design row). ray_bright "
              f"frozen; from {BUDGET_START}, SplatLightMLP (BrightMLP's hidden layer, zero outputs), LineRGBMLP "
              f"and the curve trained together, {args.steps} steps, lr {args.lr:g}, seed {args.seed}, "
              f"{seconds:.0f} s.\n")
    (out_dir["report"] / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


# ------------------------------------------------------------------------------------ views
BASE_VIEWS =("blend", "blend_rgb", "tent_rgb", "wide_rgb", "spike_mix", "spike_mix_rgb", "cross",
              "bright")   # ray_bright's frozen maps, copied from its views (the splat changes none)


def save_views(module, base, line, off, frame, mips, base_views, path, curve=None, along=None):
    """views.py's crops of a splat model (train_points.save_views's keys): the output around the
    view sources, and ray_bright's frozen maps copied from its views (base_views); no per-path
    splits. along: {name: (2, 64)} along-ray weights for views.py's 11_splat_along, or None."""
    img, ref, positions = frame
    h, w = img.shape[:2]
    m, src, _ = tp.prepare(module, img, ref, mips=mips)
    with torch.no_grad():
        out = forward(module, m, src, base, line, off, curve=curve).cpu().numpy()
    pos = tp.view_sources(positions, w, h)
    with np.load(base_views) as z:
        assert np.array_equal(z["pos"], np.array(pos)), "ray_bright's views saw other sources"
        frozen = {k: z[k] for k in BASE_VIEWS}
    extra = {f"along_{k}": np.asarray(v, np.float32) for k, v in (along or {}).items()}
    np.savez_compressed(path, pos=np.array(pos), h=[tp.field_height(x, y, w, h) for x, y in pos],
                        out=np.stack([tp.view_crop(out, x, y) for x, y in pos]).astype(np.float32),
                        **frozen, **extra)


def views_run(module, args, off, scored, out_dir):
    """--views: views.py's crops (eval/<run>_views.npz) of the splat runs, from their saved weights:
    the stepped splat (train_splat{SPLAT_TAG}), the S2 curve at the start of the curve run
    (train_splat_curve{SPLAT_TAG}_init) and the trained curve (train_splat_curve{SPLAT_TAG}), which
    also carries the along-ray weights for 11_splat_along. Then: views.py --study ray_splat."""
    base_views = Path(run_dir(tp.EXPERIMENT, args.run, "eval", BASE[0])) / f"{BASE[1]}_views.npz"
    stepped = torch.from_numpy(np.load(out_dir["fits"] / f"train_splat{SPLAT_TAG}_params.npy")).cuda()
    trained = torch.from_numpy(np.load(out_dir["fits"] / f"train_splat_curve{SPLAT_TAG}_params.npy")).cuda()
    base = stepped[:off.line].contiguous()
    assert torch.equal(trained[:off.line], base), "the curve run's base isn't the splat run's"
    n_line = line_mlp(module).param_count
    smooth = trained[off.line + n_line:].contiguous()
    assert smooth.numel() == 2 * 2, f"{smooth.numel()} curve parameters, expected 4"
    start = json.loads((out_dir["eval"] / f"train_splat_curve{SPLAT_TAG}_eval.json").read_text())
    smooth0 = torch.tensor(start["smooth0"], dtype=torch.float32).cuda()
    along = json.loads((out_dir["eval"] / "train_splat_along_eval.json").read_text())
    w_f = trained_along(base.cpu().numpy(), off.profile)
    lo, hi = ALONG_FIT
    lens = np.asarray(along["lens_profile"], np.float64)   # scaled to the far light the splat keeps
    lens = lens * (w_f[:, lo:hi + 1].sum(1) / lens[:, lo:hi + 1].sum(1))[:, None]
    with torch.no_grad():
        tables = {"stepped": w_f, "lens": lens,
                  "s2": curve_table(module, base, off.profile, smooth0).cpu().numpy(),
                  "trained": curve_table(module, base, off.profile, smooth).cpu().numpy()}
    line_stepped = stepped[off.line:].contiguous()
    line_trained = trained[off.line:off.line + n_line].contiguous()
    for name, line, curve, extra in ((f"train_splat{SPLAT_TAG}", line_stepped, None, None),
                                     (f"train_splat_curve{SPLAT_TAG}_init", line_stepped, smooth0, None),
                                     (f"train_splat_curve{SPLAT_TAG}", line_trained, smooth, tables)):
        path = out_dir["eval"] / f"{name}_views.npz"
        save_views(module, base, line, off, scored["test"], args.mips, base_views, path, curve, extra)
        print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--oracle", action="store_true",
                    help="step 4: score with the lens's own fitted lines, no training")
    ap.add_argument("--along", action="store_true",
                    help="the along-ray profile oracle (decision log 2026-12-04): the trained model "
                         "with smooth splat profiles, no training")
    ap.add_argument("--views", action="store_true",
                    help="views.py's crops of the splat runs from their saved weights, no training "
                         "(then: views.py --study ray_splat)")
    ap.add_argument("--curve", action="store_true",
                    help="the smooth along-ray curve trained with LineMLP (decision log 2026-12-04); "
                         "--steps 0 scores the start (the S2 control)")
    ap.add_argument("--prefit-lines", action="store_true",
                    help="LineMLP pre-fitted to the lens's lines on the training PSFs, then fine-tuned "
                         "with the curve (decision log 2026-12-05, LineMLP pre-fit row)")
    ap.add_argument("--line-hidden", type=int, default=8,
                    help="--prefit-lines: LineMLP's hidden width, 8 (LineMLP) or 32 (LineMLPWide; "
                         "decision log 2026-12-06)")
    ap.add_argument("--line-rgb", action="store_true",
                    help="--prefit-lines: a line per colour channel (LineRGBMLP) copied from the "
                         "32-wide run, pre-fitted to rgb_targets.py's lines (decision log 2026-12-06, "
                         "splat line per colour channel row)")
    ap.add_argument("--splat-budget", action="store_true",
                    help="the splat light budget, stage 2 (decision log 2026-12-07): SplatLightMLP, "
                         "LineRGBMLP and the curve trained from " + BUDGET_START)
    ap.add_argument("--steps", type=int, default=BASE_ARGS["steps"])
    ap.add_argument("--lr", type=float, default=BASE_ARGS["lr"])
    ap.add_argument("--seed", type=int, default=BASE_ARGS["seed"])
    args = ap.parse_args()
    args.loss, args.ee_weight, args.mips = BASE_ARGS["loss"], BASE_ARGS["ee_weight"], BASE_ARGS["mips"]
    tag = "_oracle" if args.oracle else f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "")

    split, bank, shape = tp.load_bank(args.run)
    _, _, gap = tp.strongest_baselines(args.run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")

    base_study, base_tag = BASE
    base_dir = Path(run_dir(tp.EXPERIMENT, args.run, "fits", base_study))
    base = torch.from_numpy(np.load(base_dir / f"{base_tag}_params.npy")).cuda()
    base_eval = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", base_study))
                            / f"{base_tag}_eval.json").read_text())
    assert all(base_eval["args"][k] == v for k, v in BASE_ARGS.items()), "BASE_ARGS aren't the base run's"
    n_levels = tp.level_count(tp.prepare(module, np.zeros(shape, np.float32), mips=args.mips)[0])
    off = offsets(module, n_levels)
    assert base.numel() == off.line, f"{base.numel()} base parameters, expected {off.line} (ray_bright)"
    line0 = line_init(gen, module).cuda()

    frames = tp.train_frames(bank, *split["train_grid"])
    frames.pop(split["val_frame"])
    scored = tp.eval_frames(args.run, split, bank, shape)
    out_dir = {stage: Path(run_dir(tp.EXPERIMENT, args.run, stage, STUDY))
               for stage in ("eval", "fits", "report")}
    results, curve, seconds, line = {}, [], 0.0, line0

    if args.along:
        along_oracle(module, args, split, bank, off, scored, size, ppd, out_dir)
        return
    if args.views:
        views_run(module, args, off, scored, out_dir)
        return
    if args.splat_budget:
        budget_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng)
        return
    if args.prefit_lines and args.line_rgb:
        rgb_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng)
        return
    if args.prefit_lines:
        prefit_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng)
        return
    if args.curve:
        curve_run(module, args, bank, shape, frames, off, scored, size, ppd, out_dir, rng)
        return
    if args.oracle:
        oracle = test_oracle(args.run, scored["test"][2])
        records, n = score(module, base, line0, off, scored["test"], size, ppd, args.mips, oracle)
        results["oracle"] = {"summary": tp.summarize(records), "records": records, "sources": n}
    else:
        data = [tp.prepare(module, *tp.render(bank, sel, shape), mips=args.mips) for sel in frames]
        val_img, val_ref, _ = scored["val"]
        val_data = [tp.prepare(module, val_img, val_ref, mips=args.mips)]
        line, _, curve, seconds, _ = train(module, data, val_data, base, line0, off, args, rng)
        for name, p in (("init", line0), ("trained", line)):
            records, n = score(module, base, p, off, scored["test"], size, ppd, args.mips)
            val_records, _ = score(module, base, p, off, scored["val"], size, ppd, args.mips)
            results[name] = {"summary": tp.summarize(records), "records": records, "sources": n,
                             "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                     "records": val_records}}
        np.save(out_dir["fits"] / f"train_splat{tag}_params.npy",
                torch.cat([base, line]).cpu().numpy())

    base_res = base_eval["results"]["trained"]
    (out_dir["eval"] / f"train_splat{tag}_eval.json").write_text(json.dumps({
        "environment": environment(device), "args": vars(args), "base": BASE, "offsets": off._asdict(),
        "sigma0": SIGMA0, "line_param_count": line_mlp(module).param_count,
        "oracle_r": ORACLE_R if args.oracle else None, "seconds": seconds, "curve": curve,
        "base_summary": base_res["summary"], "base_val_flip": base_res["val"]["flip"],
        "results": results}, indent=2))

    rows = [("ray_bright (base, frozen)", base_res["summary"])]
    rows += [(("**Oracle lines (lens's own fits)**" if name == "oracle" else
               "LineMLP at init (thin straight line)" if name == "init" else "**LineMLP trained**"),
              r["summary"]) for name, r in results.items()]
    val = "" if args.oracle else (
        f"Validation frame mean FLIP: base {base_res['val']['flip']:.4f}, LineMLP at init "
        f"{results['init']['val']['flip']:.4f}, **trained {results['trained']['val']['flip']:.4f}**.\n\n")
    report = (f"# Phase 2, ray splats ({'oracle lines' if args.oracle else 'LineMLP trained'}, "
              f"{args.run})\n\n{tp.table(rows)}\n\n"
              f"Test point grid, medians over the 35 windows ({size} px); "
              f"{next(iter(results.values()))['sources']} splat sources detected in the test frame. "
              + val +
              "Design and predictions: decision log 2026-11-30 (option 3). ray_bright's weights are "
              "frozen; " + ("lines are the lens's own xs_line fits (green, 9 <= r < 63)."
                            if args.oracle else
                            f"LineMLP trained alone, {args.steps} steps, lr {args.lr:g}, seed "
                            f"{args.seed}, {seconds:.0f} s.") + "\n")
    (out_dir["report"] / f"train_splat{tag}.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
