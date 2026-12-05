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


def splat_families(module, sources, lines, gains, params, profile, shape, table=None, curve=None):
    """The (even, odd) splat family sums (H, W, 3): every source's every ray, splat_line evaluated
    elementwise over a window around the source (one copy of the ray's line parameters per element,
    so gradients don't contend), weighted by the ray's gain and the source's light, and added into
    the frame by torch. params: the profile logits' buffer (read without gradient). table: the
    along-ray weights in place of the profile logits' (splat_line_table: 64 per family), or None.
    curve: the smooth curve's (b, g) per family (curve_table), trained: each element gets its own
    copies of the two weights it joins (splat_line_w), gathered here at splat_d0."""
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
    for k in range(lines.shape[1]):
        lp = lines[:, k, None, None, :].expand(-1, off.shape[1], off.shape[2], -1).contiguous()
        if pad is not None:
            d0 = module.splat_d0_pass(off=off, ray=k).long()
            wt = torch.stack([pad[k % 2][(d0 + j).clamp(0, pad.shape[1] - 1)] for j in (1, 2)], -1)
            ow = torch.cat([off, wt], -1).contiguous()         # one tensor: fits the push constants
            v = module.splat_line_w_pass(ow=ow, ray=k, lp=lp)
        elif table is None:
            v = module.splat_line_pass(off=off, ray=k, lp=lp, params=params, profile=profile)  # (S, B, B)
        else:
            v = module.splat_line_table_pass(off=off, ray=k, lp=lp, table=table)
        val = (v * gains[:, k, None, None])[..., None] * sources[:, None, None, 2:5]
        fams[k % 2] = fams[k % 2].index_add(0, index, val[inside])
    return [f.reshape(h, w, 3) for f in fams]


def source_terms(module, sources, base, line, off, shape, oracle=None):
    """Each source's field vector, line parameters (S, RAYS, 4) and gains e^{z_k} / Z (S, RAYS).
    Lines from LineMLP (`line`, its own buffer), or from `oracle`: {(x, y): (RAYS, 4)}."""
    h, w = shape[:2]
    rays = spike_layout(module).rays
    v = module.source_field(pixel=sources[:, :2].contiguous(), size=spy.int2(w, h))
    if oracle is None:
        lines = torch.stack([module.line_params_pass(v=v, params=line, offset=0, ray=k)
                             for k in range(rays)], 1)
    else:
        lines = torch.tensor(np.stack([oracle[(int(x), int(y))] for x, y in
                                       sources[:, :2].cpu().numpy()]),
                             dtype=torch.float32, device=sources.device)
    with torch.no_grad():
        gains = torch.stack([module.ray_gain(v=v, params=base.detach(), offset=off.bright, ray=k)
                             for k in range(rays)], 1) / (rays / 2)
    return lines, gains


def forward(module, mips, src, base, line, off, oracle=None, table=None, curve=None, core=None):
    """ray_bright (base) with the splats: the streak from (1 - s) src, the splat families added.
    table / curve: the splat's along-ray weights (splat_families), or None for the streak's.
    core: CoreMLP's parameters (train_points.level), or None."""
    sources, streak_src = detect(module, src)
    lines, gains = source_terms(module, sources, base, line, off, src.shape, oracle)
    splat = splat_families(module, sources, lines, gains, base.detach(), off.profile, src.shape, table,
                           curve)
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
def train(module, data, val_data, base, line0, off, args, rng, smooth0=None):
    """Adam on LineMLP alone (and the smooth along-ray curve's (b, g) if smooth0 is given), one
    random training frame per step, ray_bright's objective. base carries gradient too (slangpy
    0.43.1's Vulkan backward needs the ray stack's DiffTensors to have gradient buffers, as
    train_points), but only LineMLP (and the curve) is updated. Returns (line, smooth, curve, s)."""
    base = base.clone().requires_grad_(True)
    line = line0.clone().cuda().requires_grad_(True)
    smooth = None if smooth0 is None else smooth0.clone().cuda().requires_grad_(True)
    optimizer = torch.optim.Adam([line] + ([smooth] if smooth is not None else []), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)

    def frames_loss(frames):
        with torch.no_grad():
            return float(np.mean([tp.objective(forward(module, mips, src, base, line, off, curve=smooth),
                                               ref, src, args).item() for mips, src, ref in frames]))

    curve, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        mips, src, ref = data[rng.integers(len(data))]
        optimizer.zero_grad()
        out = forward(module, mips, src, base, line, off, curve=smooth)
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
            time.perf_counter() - t0)


def score(module, base, line, off, frame, size, ppd, mips, oracle=None, table=None, curve=None,
          core=None):
    img, ref, positions = frame
    mips_, src, _ = tp.prepare(module, img, mips=mips)
    with torch.no_grad():
        out = forward(module, mips_, src, base, line, off, oracle, table, curve, core).cpu().numpy()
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
        line, smooth, curve, seconds = train(module, data, val_data, base, line0, off, args, rng, smooth0)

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


# ------------------------------------------------------------------------------------ views
BASE_VIEWS = ("blend", "blend_rgb", "tent_rgb", "wide_rgb", "spike_mix", "spike_mix_rgb", "cross",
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
        line, _, curve, seconds = train(module, data, val_data, base, line0, off, args, rng)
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
