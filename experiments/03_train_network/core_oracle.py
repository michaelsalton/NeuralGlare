"""Core width oracle (decision log 2026-12-05): does a core whose width follows the field height
lower the error on real images?

The full-resolution level draws a source's core with three of its taps: the pass-through (own
mip, a delta), the own-mip 3x3 tent and the own-mip 5x5 binomial (glare.slang upsample). The
trained level puts most of the core on the binomial everywhere on screen (G: 0.73 at the
centre, 0.80 at the edge), while the lens's core is sharp at the centre, widest near H = 0.55
and narrower again at the edge. This oracle, with everything but that level frozen:

1. fits, per training source and channel, the best split of the three taps' current total
   weight between delta, tent and binomial: the split whose 5x5 core around the source is
   closest to the reference's in |log| (train_points.EPS), on top of everything else the model
   draws there (rays, mip, offset taps: the model's output minus its current core part);
2. smooths those splits into a function of H (a polynomial of degree MIX_DEGREE per channel and
   tap, clipped to >= 0 and renormalised);
3. fits the full-resolution level's network, from its trained weights, to the six tap weights
   with the three core taps set to that split at every screen position and the other three
   unchanged (Adam, FIT_STEPS steps on a UV_GRID grid);
4. scores the model with the refitted level: the point grid (validation and test, as every
   run) and the 12 HDRI crops (whole-frame mean FLIP, and the window around the light).

With --core-mlp, step 3 instead fits CoreMLP(H), the factorised core (glare.slang weights_core:
LevelMLP keeps the core's total, CoreMLP splits it), with the level frozen; the fit must reach
its targets (max |w - target| <= FIT_TOL).

    uv run python experiments/03_train_network/core_oracle.py --run default

Writes outputs/03_train_network/<run>/core_width/{eval,fits,report}/core_oracle*.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import slangpy as spy
import torch

from neuralglare.eval import metrics as M
from neuralglare.io import luminance, read_hdr
from neuralglare.paths import REFS, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp  # puts 02_slang_plumbing on sys.path
import train_splat as ts
from train_levels import core_mlp, environment, init_params, level_mlp, line_mlp

STUDY = "core_width"
START = ("ray_splat", "train_splat_curve_lr0.001")   # the current best (decision log 2026-12-05)
CORE_R = 2                  # the core window: (2 CORE_R + 1)^2 px around a source, the binomial's
TAPS = 6                    # upsample()'s taps: own mip, +o, -o, level below, tent, binomial
CORE_TAPS = (0, 4, 5)       # delta (own mip), tent, binomial
MIX_STEP = 0.01             # grid step of the per-source split search over the simplex
MIX_DEGREE = 3              # the split's polynomial in H
UV_GRID = (54, 96)          # rows, cols of the screen grid the level is fitted on
FIT_STEPS = 3000
FIT_LR = 3e-3
FIT_SEED = 0
KINK_SLOPE = 4.0           # --core-mlp: CoreMLP's hidden weights at init (core_init)
FIT_TOL = 0.05              # --core-mlp: the fit must reach its targets (max |w - target|)
CONTROL_TOL = 1e-5          # the unmodified start reproduces its own eval
DELTA_COMA = ts.DELTA_COMA
HDRI_EPS = 1e-3             # the gap study's eps for the HDRI crops (evaluate_gap.py --eps)


def kernels():
    """delta, tent, binomial as (2 CORE_R + 1)^2 kernels (glare.slang: sample_tent's 3x3 tent,
    sample_binomial5's 5x5 binomial), centred."""
    n = 2 * CORE_R + 1
    delta = np.zeros((n, n))
    delta[CORE_R, CORE_R] = 1
    t, b = np.array([1, 2, 1]) / 4, np.array([1, 4, 6, 4, 1]) / 16
    tent = np.zeros((n, n))
    tent[CORE_R - 1:CORE_R + 2, CORE_R - 1:CORE_R + 2] = np.outer(t, t)
    return np.stack([delta, tent, np.outer(b, b)])          # (3, n, n), CORE_TAPS order


def simplex(step=MIX_STEP):
    """Every (delta, tent, binomial) split on a grid of `step`, (N, 3)."""
    k = round(1 / step)
    return np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)]) / k


def level_weights(module, level, uv):
    """The level's six tap weights at uv (N, 2), (3 channels, N, TAPS), differentiable in level."""
    w = []
    for c in range(3):
        first = module.filter_weights(uv=uv, size=spy.int2(1, 1), params=level, channel=c)
        own = [module.tap_weight(uv=uv, params=level, channel=c, tap=t) for t in (4, 5)]
        w.append(torch.cat([first, own[0][:, None], own[1][:, None]], 1))
    return torch.stack(w)


def core_weights(module, level, core, uv, size):
    """The level's six tap weights with CoreMLP's offsets (glare.slang weights_core) at uv,
    (3 channels, N, TAPS), differentiable in core; size: the frame's (w, h), for H."""
    return torch.stack([torch.stack([module.core_tap_weight(uv=uv, size=spy.int2(*size), level=level,
                                                            core=core, channel=c, tap=t)
                                     for t in range(TAPS)], -1) for c in range(3)])


def core_init(gen, module):
    """CoreMLP at an even core split (output layer 0, glare.slang), its hidden units' kinks
    spread over H in [0, 1]: unit i = leaky_relu(s (H - (i + 1/2) / hidden)), s = +-KINK_SLOPE
    alternating. (init_params' bias 0 puts every kink at H = 0, the edge of H >= 0, and the
    network starts, and stays, affine in H: decision log 2026-12-05, CoreMLP result row.)"""
    net = core_mlp(module)
    w = init_params(gen, net)
    n = net.inputs * net.hidden
    slope = KINK_SLOPE * torch.tensor([(-1.0) ** i for i in range(net.hidden)])
    w[:n] = slope                                       # one input: weight [i][0]
    w[n:n + net.hidden] = -slope * (torch.arange(net.hidden) + 0.5) / net.hidden
    w[n + net.hidden:] = 0
    return w


def core_samples(module, bank, split, shape, params, line, smooth, off, mips, core=None):
    """Per training source (the training frames without the validation frame), what the split
    fit needs: field height, uv, the reference's and the model's core windows, the source's
    light, the pyramid's mix weight w0 and the level's current tap weights at the source.
    core: CoreMLP's parameters (the model's full-resolution level with its offsets), or None."""
    h, w = shape[:2]
    frames = tp.train_frames(bank, *split["train_grid"])
    frames.pop(split["val_frame"])
    level = tp.level_params(module, params, n_levels(module, mips, shape) - 1)
    mix_off = n_levels(module, mips, shape) * level_mlp(module).param_count
    rows = []
    for sel in frames:
        img, ref = tp.render(bank, sel, shape)
        m_, src, _ = tp.prepare(module, img, mips=mips)
        with torch.no_grad():
            out = ts.forward(module, m_, src, params, line, off, curve=smooth,
                             core=core).cpu().numpy()
        for i in sel:
            x, y = (int(v) for v in bank["pos_px"][i])
            if not (CORE_R <= x < w - CORE_R and CORE_R <= y < h - CORE_R):
                continue                                    # core window off the frame
            win = (slice(y - CORE_R, y + CORE_R + 1), slice(x - CORE_R, x + CORE_R + 1))
            rows.append({"H": float(bank["field_height"][i]), "uv": ((x + 0.5) / w, (y + 0.5) / h),
                         "ref": ref[win], "out": out[win], "light": img[y, x]})
    uv = torch.tensor([r["uv"] for r in rows], dtype=torch.float32, device="cuda")
    with torch.no_grad():
        taps = (level_weights(module, level, uv) if core is None else
                core_weights(module, level, core, uv, (w, h))).cpu().numpy()  # (3, N, TAPS)
        w0 = np.stack([module.spike_mix(uv=uv, params=params, offset=mix_off, channel=c)
                       .cpu().numpy()[:, 0] for c in range(3)])              # (3, N)
    for n, r in enumerate(rows):
        r["taps"], r["w0"] = taps[:, n], w0[:, n]
    return rows


def n_levels(module, mips, shape):
    return tp.level_count(tp.prepare(module, np.zeros(shape, np.float32), mips=mips)[0])


def best_splits(rows):
    """Per source and channel, the split of the three core taps' current total weight that brings
    the model's core window closest to the reference's in mean |log| (train_points.EPS): the
    model's output minus its current core part, plus the candidate core. (S, 3 channels, 3) and
    each source's error before and after, (S, 3) x 2."""
    K = kernels()
    grid = simplex()
    splits, before, after = [], [], []
    for r in rows:
        s_row, b_row, a_row = [], [], []
        for c in range(3):
            core_w = r["taps"][c][list(CORE_TAPS)]                 # current delta, tent, binomial
            scale = r["w0"][c] * r["light"][c]
            rest = r["out"][..., c] - scale * np.tensordot(core_w, K, 1)
            cand = rest[None] + scale * core_w.sum() * np.tensordot(grid, K, 1)   # (G, n, n)
            ref = np.log(r["ref"][..., c] + tp.EPS)
            err = np.abs(np.log(np.maximum(cand, 0) + tp.EPS) - ref).mean((1, 2))
            best = int(np.argmin(err))
            s_row.append(grid[best])
            b_row.append(float(np.abs(np.log(np.maximum(r["out"][..., c], 0) + tp.EPS) - ref).mean()))
            a_row.append(float(err[best]))
        splits.append(s_row)
        before.append(b_row)
        after.append(a_row)
    return np.array(splits), np.array(before), np.array(after)


def split_curve(H, splits):
    """The split as a function of H: per channel and tap a polynomial of degree MIX_DEGREE,
    clipped to >= 0 and renormalised. Returns f(h) -> (len(h), 3 channels, 3) and the
    coefficients (3, 3, MIX_DEGREE + 1)."""
    coefs = np.array([[np.polyfit(H, splits[:, c, t], MIX_DEGREE) for t in range(3)]
                      for c in range(3)])

    def f(h):
        h = np.atleast_1d(np.asarray(h, np.float64))
        v = np.clip([[np.polyval(coefs[c, t], h) for t in range(3)] for c in range(3)], 0, None)
        v = np.transpose(v, (2, 0, 1))                                 # (len, channel, tap)
        return v / v.sum(-1, keepdims=True)
    return f, coefs


def fit_level(module, level0, curve, shape, log):
    """The full-resolution level's network fitted, from level0, to the six tap weights over a
    UV_GRID screen grid: the three core taps = their current total split by curve(H(uv)), the
    other three unchanged. Squared error over the grid, channels and taps; Adam, cosine."""
    level, uv_np, H = fit_taps(module, level0, lambda p, uv: level_weights(module, p, uv),
                               level0, curve, shape, log)
    return level, uv_np, H


def fit_core(module, level0, core0, curve, shape, log):
    """CoreMLP fitted, from core0 (zero offsets), to fit_level's targets, the level frozen."""
    size = (shape[1], shape[0])
    core, _, _ = fit_taps(module, level0, lambda q, uv: core_weights(module, level0, q, uv, size),
                          core0, curve, shape, log)
    return core


def fit_taps(module, level0, weights_fn, p0, curve, shape, log):
    """p0 fitted so weights_fn(p, uv) (3, N, TAPS) meets the targets over a UV_GRID screen grid:
    the three core taps = level0's current total split by curve(H(uv)), the other three level0's.
    Squared error over the grid, channels and taps; Adam, cosine. Returns (p, uv, H)."""
    h, w = shape[:2]
    gv, gu = np.meshgrid((np.arange(UV_GRID[0]) + 0.5) / UV_GRID[0],
                         (np.arange(UV_GRID[1]) + 0.5) / UV_GRID[1], indexing="ij")
    uv_np = np.stack([gu.ravel(), gv.ravel()], -1)
    H = np.array([tp.field_height(u * w - 0.5, v * h - 0.5, w, h) for u, v in uv_np])
    uv = torch.tensor(uv_np, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        current = level_weights(module, level0, uv).cpu().numpy()          # (3, N, TAPS)
    target = current.copy()
    core = current[..., list(CORE_TAPS)]
    target[..., list(CORE_TAPS)] = core.sum(-1, keepdims=True) * curve(H).transpose(1, 0, 2)
    assert np.allclose(target.sum(-1), 1, atol=1e-5), "targets aren't a softmax's"
    target = torch.tensor(target, dtype=torch.float32, device="cuda")
    level = p0.clone().requires_grad_(True)
    opt = torch.optim.Adam([level], lr=FIT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FIT_STEPS)
    t0 = time.perf_counter()
    for step in range(FIT_STEPS + 1):
        opt.zero_grad()
        loss = ((weights_fn(level, uv) - target) ** 2).mean()
        if step % 500 == 0 or step == FIT_STEPS:
            err = float((weights_fn(level.detach(), uv) - target).abs().max())
            log.append({"step": step, "loss": float(loss.detach()), "max_abs_err": err})
            print(f"fit step {step:5d}: mse {float(loss.detach()):.3e}  max |w - target| {err:.4f}  "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        if step == FIT_STEPS:
            break
        loss.backward()
        opt.step()
        sched.step()
    return level.detach(), uv_np, H


def hdri_scores(module, params, line, smooth, off, mips, run, core=None):
    """The 12 HDRI crops (data/inputs/manifest.json): whole-frame mean FLIP and the mean over the
    window around the light (the gap study's size), each against <refs>/<crop>_ref.exr."""
    _, _, gap = tp.strongest_baselines(run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    manifest = json.loads((ROOT / "data" / "inputs" / "manifest.json").read_text())["images"]
    out = {}
    for name, e in manifest.items():
        if e["type"] != "hdri_crop":
            continue
        img = read_hdr(str(ROOT / "data" / "inputs" / f"{name}.exr"))[..., :3].astype(np.float32)
        ref = read_hdr(str(ROOT / REFS[run] / f"{name}_ref.exr"))[..., :3].astype(np.float32)
        m_, src, _ = tp.prepare(module, img, mips=mips)
        with torch.no_grad():
            res = ts.forward(module, m_, src, params, line, off, curve=smooth, core=core).cpu().numpy()
        fmap, _ = M.flip_map(res, ref, ppd, floor=M.flip_floor(HDRI_EPS))
        x, y = e["light_px"]
        hh, ww = img.shape[:2]
        out[name] = {"H": tp.field_height(x, y, ww, hh), "frame": float(fmap.mean()),
                     "window": float(M.window(fmap, x, y, size).mean())}
    return out


def point_scores(module, params, line, smooth, off, mips, scored, run, core=None):
    _, _, gap = tp.strongest_baselines(run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    rec, _ = ts.score(module, params, line, off, scored["test"], size, ppd, mips, curve=smooth,
                      core=core)
    val, _ = ts.score(module, params, line, off, scored["val"], size, ppd, mips, curve=smooth,
                      core=core)
    return {"summary": tp.summarize(rec), "records": rec,
            "val": float(np.mean([r["flip"] for r in val]))}


def core_rings(module, params, line, smooth, off, mips, scored, core=None):
    """Ring shares r = 0..3 (luminance, of the whole crop) around each test source: model and
    reference, with H, sorted by H."""
    img, ref, pos = scored["test"]
    h, w = img.shape[:2]
    m_, src, _ = tp.prepare(module, img, mips=mips)
    with torch.no_grad():
        out = ts.forward(module, m_, src, params, line, off, curve=smooth, core=core).cpu().numpy()
    V = tp.VIEW_PX
    yy, xx = np.mgrid[:V, :V] - V // 2
    rad = np.rint(np.hypot(yy, xx)).astype(int)

    def share(a, x, y):
        lum = luminance(tp.view_crop(a, x, y))
        return [float(lum[rad == k].sum() / lum.sum()) for k in range(4)]
    return sorted(({"H": tp.field_height(x, y, w, h), "ref": share(ref, x, y),
                    "model": share(out, x, y)} for x, y in pos), key=lambda r: r["H"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--core-mlp", action="store_true",
                    help="fit CoreMLP (the core offsets from H; decision log 2026-12-05) to the "
                         "targets, the level frozen, instead of refitting the level")
    args = ap.parse_args()
    name = "core_oracle_coremlp" if args.core_mlp else "core_oracle"
    torch.manual_seed(FIT_SEED)
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    split, bank, shape = tp.load_bank(args.run)
    mips = ts.BASE_ARGS["mips"]
    off = ts.offsets(module, n_levels(module, mips, shape))
    start_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, START[0])) for s in ("fits", "eval")}
    saved = torch.from_numpy(np.load(start_dir["fits"] / f"{START[1]}_params.npy")).cuda()
    n_line = line_mlp(module).param_count
    base = saved[:off.line].contiguous()
    line = saved[off.line:off.line + n_line].contiguous()
    smooth = saved[off.line + n_line:].contiguous()
    # slangpy 0.43.1 decides from an entry point's first call whether it is differentiable
    # (train_pyramid.py): the first filter_weights / tap_weight call carries gradient
    k = n_levels(module, mips, shape) - 1               # the full-resolution level, a run's last
    probe = tp.level_params(module, base, k).clone().requires_grad_(True)
    probe_w = level_weights(module, probe, torch.full((1, 2), 0.5, device="cuda"))
    assert probe_w.grad_fn is not None, "slangpy dropped autograd for the tap weights"
    start_eval = json.loads((start_dir["eval"] / f"{START[1]}_eval.json").read_text())
    start_res = start_eval["results"]["trained"]
    scored = tp.eval_frames(args.run, split, bank, shape)
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "fits", "report")}

    # control: the start, scored here, reproduces its own eval
    start_pts = point_scores(module, base, line, smooth, off, mips, scored, args.run)
    control = (abs(start_pts["val"] - start_res["val"]["flip"]) <= CONTROL_TOL
               and all(abs(start_pts["summary"][b]["flip"] - start_res["summary"][b]["flip"])
                       <= CONTROL_TOL for b in ("centre", "mid", "edge")))
    print(f"control (start reproduces {START[1]}): {control}", flush=True)

    # 1-2: per-source splits, smoothed in H
    rows = core_samples(module, bank, split, shape, base, line, smooth, off, mips)
    H = np.array([r["H"] for r in rows])
    splits, before, after = best_splits(rows)
    curve, coefs = split_curve(H, splits)
    level0 = tp.level_params(module, base, k)
    with torch.no_grad():                               # along the screen diagonal: H ~ t
        uv_h = torch.tensor([[0.5 + 0.5 * t, 0.5 + 0.5 * t] for t in (0.0, 0.25, 0.5, 0.55, 0.67,
                                                                     0.8, 0.9)],
                            dtype=torch.float32, device="cuda")
        now = level_weights(module, level0, uv_h).cpu().numpy()[..., list(CORE_TAPS)]
    w, hgt = shape[1], shape[0]
    h_axis = [tp.field_height(float(u) * w - 0.5, float(v) * hgt - 0.5, w, hgt)
              for u, v in uv_h.cpu().numpy()]
    curve_table = {f"{hh:.2f}": {"fitted": curve(hh)[0].tolist(),
                                 "current": (now[:, i] / now[:, i].sum(-1, keepdims=True)).tolist()}
                   for i, hh in enumerate(h_axis)}

    # 3: the level refitted, or CoreMLP fitted with the level frozen (--core-mlp)
    fit_log = []
    core = None
    if args.core_mlp:
        gen = torch.Generator().manual_seed(FIT_SEED)
        core0 = core_init(gen, module).cuda()
        core = fit_core(module, level0, core0, curve, shape, fit_log)
        oracle = base
        np.save(out_dir["fits"] / f"{name}_params.npy",
                torch.cat([oracle, line, smooth, core]).cpu().numpy())
        with torch.no_grad():
            reached = core_weights(module, level0, core, uv_h, (w, hgt)).cpu().numpy()
    else:
        level, _, _ = fit_level(module, level0, curve, shape, fit_log)
        n = level_mlp(module).param_count
        oracle = base.clone()
        oracle[k * n:(k + 1) * n] = level
        np.save(out_dir["fits"] / f"{name}_params.npy", torch.cat([oracle, line, smooth]).cpu().numpy())
        with torch.no_grad():
            reached = level_weights(module, level, uv_h).cpu().numpy()
    reached = reached[..., list(CORE_TAPS)]
    for i, hh in enumerate(h_axis):
        curve_table[f"{hh:.2f}"]["reached"] = (reached[:, i] / reached[:, i].sum(-1, keepdims=True)).tolist()
    fit_reached = fit_log[-1]["max_abs_err"] <= FIT_TOL
    print(f"fit reached its targets (max |w - target| <= {FIT_TOL}): {fit_reached}", flush=True)

    # check: the refitted model's core windows match the split fit's prediction, with the tap
    # weights the level actually reached
    check = core_samples(module, bank, split, shape, oracle, line, smooth, off, mips, core)
    K = kernels()
    dev = []
    for r0, r1 in zip(rows, check):
        for c in range(3):
            s0 = r0["w0"][c] * r0["light"][c]
            pred = (r0["out"][..., c] - s0 * np.tensordot(r0["taps"][c][list(CORE_TAPS)], K, 1)
                    + s0 * np.tensordot(r1["taps"][c][list(CORE_TAPS)], K, 1))
            dev.append(float(np.abs(r1["out"][..., c] - pred).max() / (s0 + 1e-30)))
    decomposition_dev = max(dev)
    print(f"decomposition check: max |rendered - predicted| / light = {decomposition_dev:.2e}",
          flush=True)

    # 4: scores
    results = {}
    for which, p, q in (("start", base, None), ("oracle", oracle, core)):
        pts = start_pts if which == "start" else point_scores(module, p, line, smooth, off, mips,
                                                              scored, args.run, core=q)
        hdri = hdri_scores(module, p, line, smooth, off, mips, args.run, core=q)
        results[which] = {"points": pts, "hdri": hdri,
                          "hdri_frame_mean": float(np.mean([v["frame"] for v in hdri.values()])),
                          "hdri_window_mean": float(np.mean([v["window"] for v in hdri.values()])),
                          "rings": core_rings(module, p, line, smooth, off, mips, scored, core=q)}
        s = pts["summary"]
        print(f"{which}: val {pts['val']:.5f}  test {s['centre']['flip']:.4f} / {s['mid']['flip']:.4f}"
              f" / {s['edge']['flip']:.4f}  HDRI frame {results[which]['hdri_frame_mean']:.5f} "
              f"window {results[which]['hdri_window_mean']:.5f}", flush=True)

    st, orc = results["start"], results["oracle"]
    hdri_gain = st["hdri_frame_mean"] - orc["hdri_frame_mean"]
    val_change = orc["points"]["val"] - st["points"]["val"]
    controls = control and (fit_reached or not args.core_mlp)
    reading = {"control": control, "fit_reached": fit_reached,
               "decomposition_dev": decomposition_dev,
               "hdri_frame_gain": hdri_gain, "hdri_frame_gain_delta_coma": hdri_gain / DELTA_COMA,
               "val_change": val_change,
               "build_core_fix": bool(controls and hdri_gain > DELTA_COMA and val_change <= DELTA_COMA)}
    (out_dir["eval"] / f"{name}_eval.json").write_text(json.dumps({
        "environment": environment(device), "args": vars(args), "start": START,
        "constants": {"CORE_R": CORE_R, "MIX_STEP": MIX_STEP, "MIX_DEGREE": MIX_DEGREE,
                      "UV_GRID": UV_GRID, "FIT_STEPS": FIT_STEPS, "FIT_LR": FIT_LR,
                      "FIT_SEED": FIT_SEED, "FIT_TOL": FIT_TOL, "KINK_SLOPE": KINK_SLOPE, "HDRI_EPS": HDRI_EPS},
        "sources": len(rows), "split_coefs": coefs.tolist(), "curve_table": curve_table,
        "per_source": [{"H": r["H"], "split": s.tolist(), "core_err_before": b.tolist(),
                        "core_err_after": a.tolist()} for r, s, b, a in zip(rows, splits, before, after)],
        "fit_log": fit_log, "delta_coma": DELTA_COMA, "reading": reading, "results": results},
        indent=2))

    lines = ["| crop | H | frame: start -> oracle | window: start -> oracle |", "|---|---|---|---|"]
    for crop in st["hdri"]:
        a, b = st["hdri"][crop], orc["hdri"][crop]
        lines.append(f"| {crop} | {a['H']:.2f} | {a['frame']:.4f} -> {b['frame']:.4f} | "
                     f"{a['window']:.4f} -> {b['window']:.4f} |")
    lines.append(f"| **mean** | | **{st['hdri_frame_mean']:.5f} -> {orc['hdri_frame_mean']:.5f}** | "
                 f"{st['hdri_window_mean']:.5f} -> {orc['hdri_window_mean']:.5f} |")
    split_lines = ["| H | channel | target (delta, tent, binomial) | reached | trained level now |",
                   "|---|---|---|---|---|"]
    for hh, v in curve_table.items():
        for c in range(3):
            split_lines.append(f"| {hh} | {'RGB'[c]} | {np.round(v['fitted'][c], 2).tolist()} | "
                               f"{np.round(v['reached'][c], 2).tolist()} | "
                               f"{np.round(v['current'][c], 2).tolist()} |")
    what = "factorised CoreMLP(H) fitted, the level frozen" if args.core_mlp else "the full-resolution level refitted"
    report = (f"# Phase 2: core width oracle, {what} ({args.run})\n\n"
              f"Start: `{START[1]}` (study {START[0]}). Control (the start reproduces its eval to "
              f"{CONTROL_TOL}): **{control}**. Decomposition check (rendered core vs the split fit's "
              f"prediction, max / light): {decomposition_dev:.2e}. Fit reached its targets (max "
              f"|w - target| {fit_log[-1]['max_abs_err']:.3f} <= {FIT_TOL}): **{fit_reached}**."
              + "\n\n"
              "## Point grid\n\n"
              + tp.table([("start", st["points"]["summary"]), ("**core oracle**", orc["points"]["summary"])])
              + f"\n\nValidation frame mean FLIP: start {st['points']['val']:.5f}, oracle "
              f"{orc['points']['val']:.5f} (change {val_change:+.5f}).\n\n"
              f"## HDRI crops (FLIP, eps {HDRI_EPS})\n\n" + "\n".join(lines) + "\n\n"
              f"Whole-frame gain {hdri_gain:+.5f} ({hdri_gain / DELTA_COMA:+.1f} delta_coma). "
              f"Reading: {json.dumps(reading)}.\n\n"
              f"## The core split (share of the three core taps' weight)\n\n" + "\n".join(split_lines)
              + f"\n\nFitted on {len(rows)} training sources (training frames without the validation "
              f"frame); split polynomial degree {MIX_DEGREE} in H. Design and predictions: decision "
              f"log 2026-12-05 ({'factorised core' if args.core_mlp else 'core width oracle'} row).\n")
    (out_dir["report"] / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
