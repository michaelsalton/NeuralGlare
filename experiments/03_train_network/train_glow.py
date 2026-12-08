"""Phase 2: the field-aligned radial glow (decision log 2026-12-04, the radial glow design row).

The off-axis coma glow between the rays, which ray_bright misses at the frame's edge, as a cone
trace (glare.slang glow section): each receiver gathers 16 taps along its radial line, outward and
inward, from a 6-tap binomial blur chain of the input at the level whose width is d tan(theta),
times the Jacobian r_j / r. GlowMLP(H) gives theta, the outward share b_out and the glow's share
per channel, a 4th softmax entry beside SpikeMLP's three, so light is kept.

    uv run python experiments/03_train_network/train_glow.py --run default [--steps N]
    uv run python experiments/03_train_network/train_glow.py --views-only
        views.py's crops (eval/train_glow<tag>_views.npz) from a finished run's saved weights; a
        training run writes them too. Then: views.py --study radial_glow

ray_bright is frozen (as train_splat.py): only GlowMLP (61) and the 32 profile logits train, with
ray_bright's objective (abs log loss + 0.02 core loss), lr, steps, seed, mips and validation frame.
The frozen model's parts (its full-resolution output and both ray families) and the glow's chain
are computed once per frame, so a step runs only the glow and the composite.

Init: profile logits exp(-d / 16 px) per sub-family (as spikes_full); GlowMLP pre-fitted
(PREFIT_STEPS Adam steps from a zero output layer) so the glow's share at each test source matches
the shortfall oracle's added light (glow_oracle_shortfall_r63_log_eval.json added_share.S3_log),
theta its log fit's theta where the oracle found a glow (H >= THETA_PREFIT_H), and
b_out / b_in = OUT_OVER_IN (the glow-shape row). These targets come from the test sources, as the
design row fixes: they set the init only, never the training objective.

    uv run python experiments/03_train_network/train_glow.py --run default --on-splat
        The glow retrained on top of the splat model (decision log 2026-12-05, glow on the splat
        model row): the current best (SPLAT_BASE: ray_bright + splats with the smooth curve) frozen,
        its splat family sums precomputed per frame with its other parts, and glare.slang
        glow_composite_splat adding them with the glow-aware mix weights. The glow starts from
        GLOW_START's trained weights (no pre-fit), so "init" is the two models simply combined.
        Control: the glow's share at 0 reproduces SPLAT_BASE's eval. Also scores the 12 HDRI crops
        (whole frame and the window around the light), as core_oracle.py.

Outputs in outputs/03_train_network/<run>/radial_glow/{eval,fits,report}/. The weights file is
ray_bright's buffer with the glow's appended ([...][BrightMLP][GlowMLP][glow profile logits]);
with --on-splat, [ray_bright][LineMLP][curve][GlowMLP][glow profile logits].
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import slangpy as spy
import torch

from neuralglare.eval import metrics as M
from neuralglare.io import read_hdr
from neuralglare.paths import REFS, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp
import train_splat as ts
from train_levels import (  # on sys.path via train_points
    LevelMLP,
    environment,
    init_params,
    line_mlp,
)
from train_splat import BASE, BASE_ARGS, offsets

STUDY = "radial_glow"
ORACLE = ("glow_oracle", "glow_oracle_shortfall_r63_log_eval.json", "S3_log")
PROFILE_DECAY = 16.0        # init profile exp(-d / 16 px), as spikes_full's rays
PREFIT_STEPS = 500
PREFIT_LR = 1e-2
THETA_PREFIT_H = 0.6        # theta is fitted where the oracle found a glow (it switches on at
                            # H ~ 0.6, the glow-shape row); below, the log fit's theta is arbitrary
THETA_SCALE_DEG = 10.0      # theta's pre-fit residual in units of 10 degrees
OUT_OVER_IN = 1.4           # b_out / b_in at init (the glow-shape row: outward 1.1-1.9x inward)
DELTA_COMA = 2.18e-4        # the decision's margin (decision log 2026-11-17)
SPLAT_BASE = ("ray_splat", "train_splat_curve_lr0.001")   # --on-splat: the frozen model
GLOW_START = ("radial_glow", "train_glow_lr0.001")        # --on-splat: the glow it starts from
CONTROL_TOL = 1e-5          # --on-splat: the glow's share at 0 reproduces SPLAT_BASE's eval
HDRI_EPS = 1e-3             # the gap study's eps for the HDRI crops (core_oracle.py)
VIEW_GLOW_H = (0.5, 0.67, 0.8, 0.88)   # views.py 9_glow: the test sources nearest these H, where
                                       # the glow switches on (the standard views' H = 0, 0.5,
                                       # 0.88 sit mostly where it is off)
LEVEL_VIEWS = ("blend", "blend_rgb", "tent_rgb", "wide_rgb")   # the frozen levels' maps, copied
                                                               # from ray_bright's views


class GlowLayout(NamedTuple):
    levels: int
    taps: int
    profile_count: int
    mix: int
    net: LevelMLP

    @property
    def param_count(self):
        return self.net.param_count + self.profile_count


def glow_layout(module):
    """The glow's shapes (glare.slang), as train_levels reads the others'."""
    v, n = module.glow_sizes(), module.glow_mlp_sizes()
    net = LevelMLP(int(n.x), int(n.y), int(n.z), int(n.w))
    assert net.param_count == (net.inputs * net.hidden + net.hidden) + (
        net.hidden * net.outputs + net.outputs), f"PARAM_COUNT isn't mlp.slang's layout: {net}"
    return GlowLayout(int(v.x), int(v.y), int(v.z), int(v.w), net)


def tap_distances(layout):
    """glare.slang GLOW_DIST: 8 (63 / 8)^(j / 15) px."""
    return np.geomspace(8.0, 63.0, layout.taps)


def glow_init(gen, module):
    """[GlowMLP][profile logits]: GlowMLP's output layer 0 (the pre-fit sets it), the profile
    logits -d_j / PROFILE_DECAY for both sub-families."""
    lay = glow_layout(module)
    w = init_params(gen, lay.net)
    w[lay.net.inputs * lay.net.hidden + lay.net.hidden:] = 0            # W2 and b2
    z = torch.tensor(np.tile(-tap_distances(lay) / PROFILE_DECAY, 2), dtype=w.dtype)
    return torch.cat([w, z])


# --------------------------------------------------------------------------- the forward pass
class Frame(NamedTuple):
    """A frame's frozen parts: the full-resolution level's output, both families'
    (sum e^{z_k} S'_k, Z) (H, W, 4), the glow chain's levels 1..6 (k times the light), the input,
    the reference, and (--on-splat) the splat family sums (H, W, 3), else None."""
    base: torch.Tensor
    even: torch.Tensor
    odd: torch.Tensor
    chain: list
    src: torch.Tensor
    ref: torch.Tensor | None
    splat_even: torch.Tensor | None = None
    splat_odd: torch.Tensor | None = None


def glow_chain(module, src, k=tp.RAY_PRE_EXPOSURE, levels=None):
    """The glow's blur chain of src: levels 1..GLOW_LEVELS, each stored as the rays are (RAY_STORE),
    k times the light."""
    levels = levels or glow_layout(module).levels
    out, a = [], src
    for lvl in range(levels):
        h, w = a.shape[:2]
        a = tp.stored(module.glow_down_h_pass(texel=spy.grid((h, (w + 1) // 2)), src=a,
                                              scale=k if lvl == 0 else 1.0), tp.RAY_STORE)
        a = tp.stored(module.glow_down_v_pass(texel=spy.grid(((h + 1) // 2, (w + 1) // 2)), src=a),
                      tp.RAY_STORE)
        out.append(a)
    return out


def frozen_parts(module, mips, src, ref, base, off, splat=None):
    """ray_bright's parts of a frame, and the glow's chain. splat: (LineMLP, curve) or (LineMLP,
    curve, SplatLightMLP), the splat model's (train_splat.forward): the rays streaked from
    (1 - s) src, and the splat family sums (with the light budget, decision log 2026-12-07)."""
    h, w = src.shape[:2]
    with torch.no_grad():
        streak_src, se, so = None, None, None
        if splat is not None:
            sources, streak_src = ts.detect(module, src)
            lines, gains = ts.source_terms(module, sources, base, splat[0], off, src.shape)
            al = None if len(splat) < 3 else ts.source_light(module, sources, splat[2], src.shape)
            se, so = ts.splat_families(module, sources, lines, gains, base, off.profile, src.shape,
                                       curve=splat[1], light=al)
        b, rays = tp.glare(module, mips, src, base, "input", streak_src=streak_src, parts=True)
        fam = [module.stack_family_pass(texel=spy.grid((h, w)), out_size=spy.int2(w, h), rays=rays,
                                        params=base, offset=off.spike, family=f) for f in (0, 1)]
        del rays
        chain = glow_chain(module, src)
    return Frame(b, fam[0], fam[1], chain, src, ref, se, so)


def glow_image(module, frame, glow):
    """The half-resolution glow (glare.slang glow_gather), stored as the rays are."""
    h, w = frame.src.shape[:2]
    c = frame.chain
    g = module.glow_gather_pass(texel=spy.grid(((h + 1) // 2, (w + 1) // 2)), l1=c[0], l2=c[1],
                                l3=c[2], l4=c[3], l5=c[4], l6=c[5], full=spy.int2(w, h),
                                params=glow, offset=0)
    return tp.stored(g, tp.RAY_STORE)


def forward(module, frame, base, glow, off):
    """ray_bright with the glow: glare.slang glow_composite on the frame's parts, or
    glow_composite_splat when the frame has splat sums (--on-splat)."""
    h, w = frame.src.shape[:2]
    if frame.splat_even is not None:
        return module.glow_composite_splat_pass(
            texel=spy.grid((h, w)), out_size=spy.int2(w, h), base=frame.base, even=frame.even,
            odd=frame.odd, glow=glow_image(module, frame, glow), splat_even=frame.splat_even,
            splat_odd=frame.splat_odd, params=base, offset=off.spike, glow_params=glow,
            glow_offset=0, scale=tp.ray_scale(tp.RAY_PRE_EXPOSURE, False, True))
    return module.glow_composite_pass(texel=spy.grid((h, w)), out_size=spy.int2(w, h),
                                      base=frame.base, even=frame.even, odd=frame.odd,
                                      glow=glow_image(module, frame, glow), params=base,
                                      offset=off.spike, glow_params=glow, glow_offset=0,
                                      scale=tp.ray_scale(tp.RAY_PRE_EXPOSURE, False, True))


# --------------------------------------------------------------------------- the pre-fit
def oracle_targets(run, positions, shape):
    """Per test source: (x, y, H, added share, theta in degrees) from the shortfall oracle's log
    fit, in the test frame's source order."""
    study, name, kernel = ORACLE
    ev = json.loads((Path(run_dir(tp.EXPERIMENT, run, "eval", study)) / name).read_text())
    recs = ev["results"]["G0"]["records"]
    assert [(r["x"], r["y"]) for r in recs] == [tuple(int(v) for v in p) for p in positions], \
        "the oracle's sources aren't the test frame's"
    share = ev["added_share"][kernel]
    theta = ev["theta_log_deg"]
    return [(r["x"], r["y"], r["H"], s, t["theta"]) for r, s, t in zip(recs, share, theta)]


def glow_view(module, base, glow, off, targets, shape):
    """Per target source: the glow's share per channel, theta and b_out / b_in at its position."""
    h, w = shape[:2]
    t = np.array(targets, dtype=np.float64)
    uv = torch.tensor((t[:, :2] + 0.5) / [w, h], dtype=torch.float32, device="cuda")
    H = torch.tensor(t[:, 2], dtype=torch.float32, device="cuda")
    with torch.no_grad():
        share = torch.stack([module.glow_mix_pass(uv=uv, H=H, params=base, offset=off.spike,
                                                  glow_params=glow, glow_offset=0, channel=c)[:, 3]
                             for c in range(tp.CHANNELS)], 1)
        shape_ = module.glow_shape_pass(H=H, params=glow, offset=0)
    return share, shape_[:, 0], shape_[:, 1] / (1 - shape_[:, 1])


def prefit(module, base, glow0, off, targets, shape):
    """GlowMLP fitted to the oracle (module docstring): log share per channel, theta where
    H >= THETA_PREFIT_H, log(b_out / b_in). The profile logits don't change."""
    lay = glow_layout(module)
    h, w = shape[:2]
    t = np.array(targets, dtype=np.float64)
    uv = torch.tensor((t[:, :2] + 0.5) / [w, h], dtype=torch.float32, device="cuda")
    H = torch.tensor(t[:, 2], dtype=torch.float32, device="cuda")
    log_share = torch.tensor(np.log(t[:, 3]), dtype=torch.float32, device="cuda")
    theta = torch.tensor(t[:, 4], dtype=torch.float32, device="cuda")
    edge = H >= THETA_PREFIT_H
    net = glow0[:lay.net.param_count].clone()
    rest = glow0[lay.net.param_count:]
    share_bias = slice(lay.net.param_count - lay.net.outputs, lay.net.param_count - lay.net.outputs
                       + tp.CHANNELS)
    # Start from the closed form: with the output layer 0 the glow's logit z is its bias, and its
    # share e^z / (S + e^z) ~ e^z / S, S the spike logits' sum of exponentials at the source
    # (1 / share - 1 at z = 0). The bias per channel is the mean of log(target S). The glow buffer
    # requires grad here: slangpy decides from glow_mix_pass's first call whether it differentiates.
    assert torch.all(net[share_bias] == 0), "the closed form starts from a zero output layer"
    start = torch.cat([net, rest]).requires_grad_(True)
    s0 = torch.stack([module.glow_mix_pass(uv=uv, H=H, params=base, offset=off.spike,
                                           glow_params=start, glow_offset=0, channel=c)[:, 3]
                      for c in range(tp.CHANNELS)], 1).detach()
    net[share_bias] = (log_share[:, None] + torch.log(1 / s0 - 1)).mean(0)
    net.requires_grad_(True)
    optimizer = torch.optim.Adam([net], lr=PREFIT_LR)
    for step in range(PREFIT_STEPS + 1):
        glow = torch.cat([net, rest])
        share = torch.stack([module.glow_mix_pass(uv=uv, H=H, params=base, offset=off.spike,
                                                  glow_params=glow, glow_offset=0, channel=c)[:, 3]
                             for c in range(tp.CHANNELS)], 1)
        sh = module.glow_shape_pass(H=H, params=glow, offset=0)
        l_share = ((torch.log(share) - log_share[:, None]) ** 2).mean()
        l_theta = (((sh[edge, 0] - theta[edge]) / THETA_SCALE_DEG) ** 2).mean()
        l_beta = ((torch.log(sh[:, 1] / (1 - sh[:, 1])) - np.log(OUT_OVER_IN)) ** 2).mean()
        loss = l_share + l_theta + l_beta
        if step % 100 == 0:
            print(f"pre-fit {step:4d}: share {l_share.item():.4f}  theta {l_theta.item():.4f}  "
                  f"beta {l_beta.item():.4f}", flush=True)
        if step == PREFIT_STEPS:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return torch.cat([net.detach(), rest]), {"share": l_share.item(), "theta": l_theta.item(),
                                             "beta": l_beta.item()}


# --------------------------------------------------------------------------- training
def train(module, data, val_data, base, glow0, off, args, rng):
    """Adam on the glow's buffer, one random training frame per step, ray_bright's objective."""
    glow = glow0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([glow], lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(args.steps, 1))

    def frames_loss(frames):
        with torch.no_grad():
            return float(np.mean([tp.objective(forward(module, f, base, glow, off), f.ref, f.src,
                                               args).item() for f in frames]))

    curve, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        f = data[rng.integers(len(data))]
        optimizer.zero_grad()
        out = forward(module, f, base, glow, off)
        assert out.grad_fn is not None, "slangpy dropped autograd"
        loss = tp.objective(out, f.ref, f.src, args)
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
            print(f"step {step:5d}: train loss {full:.4e}  val loss {val:.4e}  (this frame "
                  f"{loss.item():.4e}, {time.perf_counter() - t0:.0f}s)", flush=True)
    return glow.detach(), curve, time.perf_counter() - t0


def score(module, base, glow, off, frame, size, ppd):
    with torch.no_grad():
        out = forward(module, frame, base, glow, off).cpu().numpy()
    return tp.window_records(out, frame.ref.cpu().numpy(), frame.positions, size, ppd)


def glow_off(module, glow):
    """The glow's buffer with its share at 0 exactly (share logits -1e30, independent of H): the
    composite is then ray_bright's bit for bit (test_glow.py)."""
    net = glow_layout(module).net
    g = glow.clone()
    w2 = net.inputs * net.hidden + net.hidden
    for c in range(tp.CHANNELS):
        g[w2 + c * net.hidden:w2 + (c + 1) * net.hidden] = 0
        g[net.param_count - net.outputs + c] = -1e30
    return g


def glow_term(module, frame, base, glow, off):
    """The glow's own light in the frame, w_glow * scale * g: glare.slang glow_composite with the
    other parts at 0 (each family (0, 0, 0, 1), so its term is 0 / 1)."""
    h, w = frame.src.shape[:2]
    zero = torch.zeros(h, w, 4, device="cuda")
    zero[..., 3] = 1.0
    return module.glow_composite_pass(texel=spy.grid((h, w)), out_size=spy.int2(w, h),
                                      base=torch.zeros_like(frame.src), even=zero, odd=zero,
                                      glow=glow_image(module, frame, glow), params=base,
                                      offset=off.spike, glow_params=glow, glow_offset=0,
                                      scale=tp.ray_scale(tp.RAY_PRE_EXPOSURE, False, True))


def nearest_sources(positions, targets, w, h):
    hs = np.array([tp.field_height(x, y, w, h) for x, y in positions])
    return [positions[int(np.argmin(np.abs(hs - t)))] for t in targets]


def save_views(module, base, glow, off, frame, base_views, path):
    """What views.py draws (train_points.save_views's keys for the frozen levels and the output),
    plus for 9_glow, around the sources nearest VIEW_GLOW_H: the reference, ray_bright (the glow's
    share 0), the output and the glow's own light. The frozen levels' maps come from ray_bright's
    views (base_views); there are no per-path splits."""
    h, w = frame.src.shape[:2]
    with torch.no_grad():
        frames = {"out": forward(module, frame, base, glow, off),
                  "base": forward(module, frame, base, glow_off(module, glow), off),
                  "term": glow_term(module, frame, base, glow, off)}
        frames = {k: v.cpu().numpy() for k, v in frames.items()}
    ref = frame.ref.cpu().numpy()
    pos = tp.view_sources(frame.positions, w, h)
    gpos = nearest_sources(frame.positions, VIEW_GLOW_H, w, h)

    def crops(img, ps):
        return np.stack([tp.view_crop(img, x, y) for x, y in ps]).astype(np.float32)

    with np.load(base_views) as z:
        assert np.array_equal(z["pos"], np.array(pos)), "ray_bright's views saw other sources"
        levels = {k: z[k] for k in LEVEL_VIEWS}
    np.savez_compressed(path, pos=np.array(pos), h=[tp.field_height(x, y, w, h) for x, y in pos],
                        out=crops(frames["out"], pos), glow_pos=np.array(gpos),
                        glow_h=[tp.field_height(x, y, w, h) for x, y in gpos],
                        glow_ref=crops(ref, gpos), glow_base=crops(frames["base"], gpos),
                        glow_out=crops(frames["out"], gpos), glow_term=crops(frames["term"], gpos),
                        **levels)


class Scored(NamedTuple):
    """A scored frame's parts (Frame's fields) and its source positions."""
    base: torch.Tensor
    even: torch.Tensor
    odd: torch.Tensor
    chain: list
    src: torch.Tensor
    ref: torch.Tensor
    splat_even: torch.Tensor | None
    splat_odd: torch.Tensor | None
    positions: list


def hdri_scores(module, base, glows, off, splat, run, size, ppd, mips):
    """The 12 HDRI crops (data/inputs/manifest.json), per named glow buffer: whole-frame mean FLIP
    and the mean over the window around the light (the gap study's size), as core_oracle.py."""
    manifest = json.loads((ROOT / "data" / "inputs" / "manifest.json").read_text())["images"]
    out = {name: {} for name in glows}
    for crop, e in manifest.items():
        if e["type"] != "hdri_crop":
            continue
        img = read_hdr(str(ROOT / "data" / "inputs" / f"{crop}.exr"))[..., :3].astype(np.float32)
        ref = read_hdr(str(ROOT / REFS[run] / f"{crop}_ref.exr"))[..., :3].astype(np.float32)
        m_, src, _ = tp.prepare(module, img, mips=mips)
        frame = frozen_parts(module, m_, src, None, base, off, splat)
        x, y = e["light_px"]
        hh, ww = img.shape[:2]
        for name, g in glows.items():
            with torch.no_grad():
                res = forward(module, frame, base, g, off).cpu().numpy()
            fmap, _ = M.flip_map(res, ref, ppd, floor=M.flip_floor(HDRI_EPS))
            out[name][crop] = {"H": tp.field_height(x, y, ww, hh), "frame": float(fmap.mean()),
                               "window": float(M.window(fmap, x, y, size).mean())}
        del frame
    return out


def on_splat_run(module, args, tag, split, bank, shape, scored, size, ppd, off, out_dir, rng):
    """--on-splat (module docstring). Writes train_glow_onsplat<tag>{_eval.json, _params.npy, .md,
    _views.npz}; with --splat-base X (a ray_splat run other than SPLAT_BASE's, e.g. the
    LineMLP pre-fit's, decision log 2026-12-05), train_glow_on_X<tag>.*. --glow-start STUDY/TAG: the
    run whose glow (its file's last glow-sized part) it starts from, instead of GLOW_START."""
    splat_base = (SPLAT_BASE[0], args.splat_base or SPLAT_BASE[1])
    name = (f"train_glow_onsplat{tag}" if splat_base == SPLAT_BASE
            else f"train_glow_on_{splat_base[1]}{tag}")
    fits = lambda study: Path(run_dir(tp.EXPERIMENT, args.run, "fits", study))
    evals = lambda study: Path(run_dir(tp.EXPERIMENT, args.run, "eval", study))
    full = torch.from_numpy(np.load(fits(splat_base[0]) / f"{splat_base[1]}_params.npy")).cuda()
    ray_bright = torch.from_numpy(np.load(fits(BASE[0]) / f"{BASE[1]}_params.npy")).cuda()
    # a splat light budget model (train_splat.py --splat-budget) ends with SplatLightMLP
    budget = full.numel() - off.line - ts.N_CURVE not in ts.line_sizes(module)
    n_light = ts.light_mlp(module).param_count if budget else 0
    base, line, curve, light = ts.split_splat(module, full, off, n_light)
    assert torch.equal(base, ray_bright), "the splat model's base isn't ray_bright's"
    splat = (line, curve, light) if budget else (line, curve)
    glow_start = tuple(args.glow_start.split("/")) if args.glow_start else GLOW_START
    started = torch.from_numpy(np.load(fits(glow_start[0]) / f"{glow_start[1]}_params.npy")).cuda()
    assert torch.equal(started[:off.line], ray_bright), "the glow run's base isn't ray_bright's"
    glow0 = started[started.numel() - glow_layout(module).param_count:].contiguous()
    splat_eval = json.loads((evals(splat_base[0]) / f"{splat_base[1]}_eval.json").read_text())
    splat_res = splat_eval["results"]["trained"]
    glow_eval = json.loads((evals(glow_start[0]) / f"{glow_start[1]}_eval.json").read_text())
    base_views = evals(SPLAT_BASE[0]) / f"{SPLAT_BASE[1]}_views.npz"   # ray_bright's level maps only

    def parts(img, ref, positions=None):
        mips, src, ref_t = tp.prepare(module, img, ref, mips=args.mips)
        f = frozen_parts(module, mips, src, ref_t, base, off, splat)
        return f if positions is None else Scored(*f, positions)

    frames = tp.train_frames(bank, *split["train_grid"])
    frames.pop(split["val_frame"])
    t0 = time.perf_counter()
    data = [parts(*tp.render(bank, sel, shape)) for sel in frames]
    val_scored = parts(*scored["val"])
    print(f"{len(data)} training frames and the validation frame prepared in "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    glow, curve, seconds = train(module, data, [val_scored], base, glow0, off, args, rng)
    del data
    test_scored = parts(*scored["test"])

    glows = {"splat": glow_off(module, glow0), "init": glow0, "trained": glow}
    results = {}
    for which, p in glows.items():
        records = score(module, base, p, off, test_scored, size, ppd)
        val_records = score(module, base, p, off, val_scored, size, ppd)
        results[which] = {"summary": tp.summarize(records), "records": records,
                          "val": {"flip": float(np.mean([r["flip"] for r in val_records])),
                                  "records": val_records}}
        s = results[which]["summary"]
        print(f"{which}: val {results[which]['val']['flip']:.5f}  test {s['centre']['flip']:.4f} / "
              f"{s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}", flush=True)
    np.save(out_dir["fits"] / f"{name}_params.npy", torch.cat([full, glow]).cpu().numpy())
    save_views(module, base, glow, off, test_scored, base_views, out_dir["eval"] / f"{name}_views.npz")
    del test_scored, val_scored
    hdri = hdri_scores(module, base, glows, off, splat, args.run, size, ppd, args.mips)
    for which in glows:
        results[which]["hdri"] = hdri[which]
        results[which]["hdri_frame_mean"] = float(np.mean([v["frame"] for v in hdri[which].values()]))
        results[which]["hdri_window_mean"] = float(np.mean([v["window"] for v in hdri[which].values()]))
        print(f"{which}: HDRI frame {results[which]['hdri_frame_mean']:.5f}  window "
              f"{results[which]['hdri_window_mean']:.5f}", flush=True)

    off_res = results["splat"]
    control = (abs(off_res["val"]["flip"] - splat_res["val"]["flip"]) <= CONTROL_TOL
               and all(abs(off_res["summary"][b]["flip"] - splat_res["summary"][b]["flip"])
                       <= CONTROL_TOL for b in ("centre", "mid", "edge")))
    tr = results["trained"]
    val_gain = off_res["val"]["flip"] - tr["val"]["flip"]
    hdri_change = tr["hdri_frame_mean"] - off_res["hdri_frame_mean"]
    decision = {"control": control, "val_gain": val_gain, "delta_coma": DELTA_COMA,
                "test_edge_gain": off_res["summary"]["edge"]["flip"] - tr["summary"]["edge"]["flip"],
                "hdri_frame_change": hdri_change,
                "kept": bool(control and val_gain >= DELTA_COMA and hdri_change <= DELTA_COMA)}
    (out_dir["eval"] / f"{name}_eval.json").write_text(json.dumps({
        "environment": environment(module.device), "args": vars(args), "splat_base": splat_base,
        "glow_start": glow_start, "offsets": off._asdict(), "glow_offset": full.numel(),
        "glow_param_count": glow_layout(module).param_count, "seconds": seconds, "curve": curve,
        "splat_base_summary": splat_res["summary"], "splat_base_val_flip": splat_res["val"]["flip"],
        "glow_start_summary": glow_eval["results"]["trained"]["summary"],
        "decision": decision, "results": results}, indent=2))

    rows = [("splat model (glow share 0)", off_res["summary"]),
            ("glow start (" + glow_start[1] + ")", glow_eval["results"]["trained"]["summary"]),
            ("splat + glow as trained (init)", results["init"]["summary"]),
            ("**splat + glow retrained**", tr["summary"])]
    hd = ["| crop | H | frame: splat / init / trained | window: splat / init / trained |",
          "|---|---|---|---|"]
    for crop, a in off_res["hdri"].items():
        b, c = results["init"]["hdri"][crop], tr["hdri"][crop]
        hd.append(f"| {crop} | {a['H']:.2f} | {a['frame']:.4f} / {b['frame']:.4f} / {c['frame']:.4f} | "
                  f"{a['window']:.4f} / {b['window']:.4f} / {c['window']:.4f} |")
    hd.append(f"| **mean** | | **{off_res['hdri_frame_mean']:.5f} / {results['init']['hdri_frame_mean']:.5f}"
              f" / {tr['hdri_frame_mean']:.5f}** | {off_res['hdri_window_mean']:.5f} / "
              f"{results['init']['hdri_window_mean']:.5f} / {tr['hdri_window_mean']:.5f} |")
    report = (f"# Phase 2, radial glow on the splat model ({args.run})\n\n{tp.table(rows)}\n\n"
              f"Test point grid, medians over the 35 windows ({size} px). Validation frame mean FLIP: "
              f"splat model {off_res['val']['flip']:.5f}, init {results['init']['val']['flip']:.5f}, "
              f"**trained {tr['val']['flip']:.5f}** (gain {val_gain:+.5f}). Control (the glow's share "
              f"at 0 reproduces {splat_base[1]} to {CONTROL_TOL}): **{control}**.\n\n"
              f"## HDRI crops (FLIP, eps {HDRI_EPS:g})\n\n" + "\n".join(hd) + "\n\n"
              f"HDRI whole-frame change {hdri_change:+.5f}. Reading: {json.dumps(decision)}.\n\n"
              "Design and predictions: decision log 2026-12-05 (glow on the splat model row). "
              f"{splat_base[1]} frozen; the glow from {glow_start[1]}, {args.steps} steps, lr "
              f"{args.lr:g}, seed {args.seed}, {seconds:.0f} s.\n")
    (out_dir["report"] / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--steps", type=int, default=BASE_ARGS["steps"])
    ap.add_argument("--lr", type=float, default=BASE_ARGS["lr"])
    ap.add_argument("--seed", type=int, default=BASE_ARGS["seed"])
    ap.add_argument("--on-splat", action="store_true",
                    help="retrain the glow on top of the splat model (SPLAT_BASE), from GLOW_START")
    ap.add_argument("--splat-base", default=None,
                    help="--on-splat: the ray_splat run to freeze instead of SPLAT_BASE's")
    ap.add_argument("--glow-start", default=None,
                    help="--on-splat: STUDY/TAG of the run whose glow it starts from (default GLOW_START)")
    ap.add_argument("--views-only", action="store_true",
                    help="write views.py's crops from this run's saved weights, no training")
    args = ap.parse_args()
    args.loss, args.ee_weight, args.mips = BASE_ARGS["loss"], BASE_ARGS["ee_weight"], BASE_ARGS["mips"]
    tag = (f"_lr{args.lr:g}" + (f"_seed{args.seed}" if args.seed else "")
           + (f"_steps{args.steps}" if args.steps != BASE_ARGS["steps"] else ""))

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
    base = torch.from_numpy(np.load(Path(run_dir(tp.EXPERIMENT, args.run, "fits", base_study))
                                    / f"{base_tag}_params.npy")).cuda()
    base_eval = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", base_study))
                            / f"{base_tag}_eval.json").read_text())
    assert all(base_eval["args"][k] == v for k, v in BASE_ARGS.items()), "BASE_ARGS aren't the base run's"
    n_levels = tp.level_count(tp.prepare(module, np.zeros(shape, np.float32), mips=args.mips)[0])
    off = offsets(module, n_levels)
    assert base.numel() == off.line, f"{base.numel()} base parameters, expected {off.line} (ray_bright)"
    lay = glow_layout(module)
    out_dir = {stage: Path(run_dir(tp.EXPERIMENT, args.run, stage, STUDY))
               for stage in ("eval", "fits", "report")}
    base_views = (Path(run_dir(tp.EXPERIMENT, args.run, "eval", base_study))
                  / f"{base_tag}_views.npz")
    views_path = out_dir["eval"] / f"train_glow{tag}_views.npz"

    scored = tp.eval_frames(args.run, split, bank, shape)
    if args.on_splat:
        on_splat_run(module, args, tag, split, bank, shape, scored, size, ppd, off, out_dir, rng)
        return
    if args.views_only:
        saved = torch.from_numpy(np.load(out_dir["fits"] / f"train_glow{tag}_params.npy")).cuda()
        assert torch.equal(saved[:off.line], base), "the saved run's base isn't ray_bright's"
        mips, src, ref = tp.prepare(module, *scored["test"][:2], mips=args.mips)
        test = Scored(*frozen_parts(module, mips, src, ref, base, off), scored["test"][2])
        save_views(module, base, saved[off.line:], off, test, base_views, views_path)
        print(f"wrote {views_path}")
        return
    targets = oracle_targets(args.run, scored["test"][2], shape)
    glow0, prefit_loss = prefit(module, base, glow_init(gen, module).cuda(), off, targets, shape)

    def parts(img, ref, positions=None):
        mips, src, ref_t = tp.prepare(module, img, ref, mips=args.mips)
        f = frozen_parts(module, mips, src, ref_t, base, off)
        return f if positions is None else Scored(*f, positions)

    frames = tp.train_frames(bank, *split["train_grid"])
    frames.pop(split["val_frame"])
    t0 = time.perf_counter()
    data = [parts(*tp.render(bank, sel, shape)) for sel in frames]
    val_scored = parts(*scored["val"])
    print(f"{len(data)} training frames and the validation frame prepared in "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    glow, curve, seconds = train(module, data, [val_scored], base, glow0, off, args, rng)
    del data
    test_scored = parts(*scored["test"])

    results = {}
    for name, p in (("init", glow0), ("trained", glow)):
        records = score(module, base, p, off, test_scored, size, ppd)
        val_records = score(module, base, p, off, val_scored, size, ppd)
        share, theta, ratio = glow_view(module, base, p, off, targets, shape)
        results[name] = {
            "summary": tp.summarize(records), "records": records,
            "val": {"flip": float(np.mean([r["flip"] for r in val_records])), "records": val_records},
            "per_source": [{"H": t[2], "share": s.tolist(), "theta_deg": float(th),
                            "out_over_in": float(r)}
                           for t, s, th, r in zip(targets, share.cpu().numpy(), theta.cpu().numpy(),
                                                  ratio.cpu().numpy())]}
    np.save(out_dir["fits"] / f"train_glow{tag}_params.npy", torch.cat([base, glow]).cpu().numpy())
    save_views(module, base, glow, off, test_scored, base_views, views_path)

    base_res = base_eval["results"]["trained"]
    base_val = base_res["val"]["flip"]
    trained_val = results["trained"]["val"]["flip"]
    oracle_edge = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", ORACLE[0]))
                              / ORACLE[1]).read_text())["edge_gain"][ORACLE[2]]
    edge_gain = base_res["summary"]["edge"]["flip"] - results["trained"]["summary"]["edge"]["flip"]
    decision = {"val_gain": base_val - trained_val, "delta_coma": DELTA_COMA,
                "val_gain_ok": base_val - trained_val >= DELTA_COMA,
                "test_edge_gain": edge_gain, "oracle_edge_gain": oracle_edge,
                "timing": "not measured (engine step)"}
    (out_dir["eval"] / f"train_glow{tag}_eval.json").write_text(json.dumps({
        "environment": environment(device), "args": vars(args), "base": BASE, "offsets": off._asdict(),
        "glow_offset": off.line, "glow_param_count": lay.param_count,
        "prefit": {"steps": PREFIT_STEPS, "lr": PREFIT_LR, "theta_h": THETA_PREFIT_H,
                   "out_over_in": OUT_OVER_IN, "oracle": ORACLE, "final_loss": prefit_loss},
        "seconds": seconds, "curve": curve, "base_summary": base_res["summary"],
        "base_val_flip": base_val, "decision": decision, "results": results}, indent=2))

    rows = [("ray_bright (base, frozen)", base_res["summary"]),
            ("glow at init (pre-fitted)", results["init"]["summary"]),
            ("**glow trained**", results["trained"]["summary"])]
    report = (f"# Phase 2, radial glow ({args.run})\n\n{tp.table(rows)}\n\n"
              f"Test point grid, medians over the 35 windows ({size} px). Validation frame mean FLIP: "
              f"base {base_val:.5f}, glow at init {results['init']['val']['flip']:.5f}, **trained "
              f"{trained_val:.5f}** (gain {base_val - trained_val:+.5f}; the rule needs >= "
              f"{DELTA_COMA:g}: {'met' if decision['val_gain_ok'] else 'not met'}). Test edge gain "
              f"{edge_gain:+.4f} against the oracle's bound {oracle_edge:+.4f}. The engine timing "
              "(<= 0.3 ms at 1080p) is still to measure.\n\n"
              "Design and predictions: decision log 2026-12-04 (radial glow design row). "
              f"ray_bright frozen; the glow ({lay.param_count} parameters) trained alone, "
              f"{args.steps} steps, lr {args.lr:g}, seed {args.seed}, {seconds:.0f} s. GlowMLP "
              f"pre-fitted to the shortfall oracle ({PREFIT_STEPS} steps; final losses share "
              f"{prefit_loss['share']:.3f}, theta {prefit_loss['theta']:.3f}, beta "
              f"{prefit_loss['beta']:.3f}).\n")
    (out_dir["report"] / f"train_glow{tag}.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
