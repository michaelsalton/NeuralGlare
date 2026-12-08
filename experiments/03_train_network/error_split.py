"""Error split of the current best model (decision log 2026-12-05, error split row): which region
of an edge source's PSF holds the error?

The test frame's output with the exact reference pasted into one region of every test source's
PSF (the bank's K x K support around each source), re-scored with the gap study's windows: the
FLIP drop per H bin is what a perfect fix of that region alone would gain. As the 2026-11-26
scratch split of ray_bright, with the ray band split by radius and the gaps between the rays
split the same way. Regions, about each source's centre pixel (ceiling.coma_masks: the core, and
the band within RAY_HALF_WIDTH_PX of the 14 nominal ray lines):

    core          the round core (r <= 5.25 px)
    annulus       outside the core, r < 9 px
    rays_near     ray band, 9 <= r < 32 px      gaps_near     between the rays, 9 <= r < 32 px
    rays_mid      ray band, 32 <= r < 63 px     gaps_mid      between the rays, 32 <= r < 63 px
    rays_corner   ray band, r >= 63 px          gaps_corner   between the rays, r >= 63 px
                  (the K x K square's corners: the reference PSF ends there)
    outside       the window outside the K x K support: the reference is 0 there, so pasting
                  it removes the model's light

plus the unions rays (all ray band), gaps (all between the rays), the ray band at
ROBUST_HALF_WIDTH_PX as a robustness check of the band's width, and everything pasted (a check of
the pasting: every window's FLIP ~0). Post hoc, after the first run: the model's rays with their
light restored per (ray, radial segment), grey or per channel (restore_rays): brightness vs shape.

    uv run python experiments/03_train_network/error_split.py --run default

Writes outputs/03_train_network/<run>/error_split/{eval,report}/error_split.*
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import slangpy as spy
import torch

from neuralglare.io import luminance
from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl
import train_glow as tg
import train_points as tp  # puts 02_slang_plumbing on sys.path
import train_splat as ts
from current_best import CURRENT_BEST
from train_levels import environment

STUDY = "error_split"
MODEL = CURRENT_BEST[:2]       # (study, run): the current best, current_best.py's single pointer
RADII = (cl.ANNULUS_PX, 32.0, 63.0)                      # near / mid / corner split of rays and gaps
DELTA_COMA = 2.18e-4


def regions(K, half_width):
    """{name: K x K bool} about the centre pixel (module docstring)."""
    m = cl.coma_masks(K, half_width)
    c = K // 2
    y, x = np.mgrid[:K, :K]
    r = np.hypot(x - c, y - c)
    near, mid, corner = ((r >= RADII[0]) & (r < RADII[1]), (r >= RADII[1]) & (r < RADII[2]),
                         r >= RADII[2])
    out = {"core": m["core"], "annulus": ~m["core"] & (r < RADII[0])}
    for name, band in (("near", near), ("mid", mid), ("corner", corner)):
        out[f"rays_{name}"] = m["rays"] & band
        out[f"gaps_{name}"] = m["glow"] & band
    out["rays"] = m["rays"] & (r >= RADII[0])
    out["gaps"] = m["glow"] & (r >= RADII[0])
    return out


def paste(out, ref, positions, mask, K):
    """out with ref inside mask (K x K, centred on each source; clipped at the frame's edge)."""
    res = out.copy()
    h, w = out.shape[:2]
    c = K // 2
    for x, y in positions:
        x0, y0 = int(x) - c, int(y) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        sub = mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        res[fy0:fy1, fx0:fx1][sub] = ref[fy0:fy1, fx0:fx1][sub]
    return res


def restore_rays(out, ref, positions, K, per_channel):
    """Post hoc (decision log 2026-12-05, error split result row): the model's own rays, each
    (ray, radial segment near / mid / corner) scaled so its light in the ray band is the
    reference's: per channel, or one grey scale (the luminance ratio) for all three. What is left
    of the rays' gain after this is their shape across the ray (and, grey, their colour)."""
    m = cl.coma_masks(K, cl.RAY_HALF_WIDTH_PX)
    c = K // 2
    y, x = np.mgrid[:K, :K]
    seg = np.digitize(np.hypot(x - c, y - c), RADII) - 1          # -1 inside 9 px, then 0, 1, 2
    rays = m["rays"] & (seg >= 0)
    groups = m["ray"] * len(RADII) + seg
    res = out.copy()
    h, w = out.shape[:2]
    for px, py in positions:
        x0, y0 = int(px) - c, int(py) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        o, r = res[fy0:fy1, fx0:fx1], ref[fy0:fy1, fx0:fx1]
        band, g = rays[sl], groups[sl]
        if per_channel:
            o[...] = cl.restore_ray_light(o, r, band, g)
            continue
        for k in np.unique(g[band]):
            sel = band & (g == k)
            have, want = luminance(o[sel]).sum(), luminance(r[sel]).sum()
            if have > 0:
                o[sel] *= want / have
    return res


def outside(out, ref, positions, K, size):
    """out with ref (0 by construction) in each window outside the sources' K x K supports."""
    h, w = out.shape[:2]
    keep = np.zeros((h, w), bool)
    c, s = K // 2, size // 2
    for x, y in positions:
        keep[max(int(y) - s, 0):int(y) + s, max(int(x) - s, 0):int(x) + s] = True
    for x, y in positions:
        keep[max(int(y) - c, 0):int(y) + c + 1, max(int(x) - c, 0):int(x) + c + 1] = False
    res = out.copy()
    res[keep] = ref[keep]
    return res


def model_output(module, run, img, ref):
    """MODEL's output on a frame: the splat model's parts and the retrained glow (train_glow.py
    --on-splat), its weights file split as [ray_bright][LineMLP][curve][GlowMLP][glow profile],
    or with the splat light budget (decision log 2026-12-07) [ray_bright][LineRGBMLP][curve]
    [SplatLightMLP][glow], told apart by size."""
    full = torch.from_numpy(np.load(Path(run_dir(tp.EXPERIMENT, run, "fits", MODEL[0]))
                                    / f"{MODEL[1]}_params.npy")).cuda()
    n_levels = tp.level_count(tp.prepare(module, np.zeros(img.shape, np.float32), mips=1)[0])
    off = ts.offsets(module, n_levels)
    n_glow = tg.glow_layout(module).param_count
    budget = full.numel() - off.line - ts.N_CURVE - n_glow not in ts.line_sizes(module)
    n_light = ts.light_mlp(module).param_count if budget else 0
    base, line, curve, tail = ts.split_splat(module, full, off, n_light + n_glow)
    light, glow = tail[:n_light].contiguous(), tail[n_light:].contiguous()
    splat = (line, curve, light) if budget else (line, curve)
    mips, src, ref_t = tp.prepare(module, img, ref, mips=1)
    frame = tg.frozen_parts(module, mips, src, ref_t, base, off, splat)
    with torch.no_grad():
        return tg.forward(module, frame, base, glow, off).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    split, bank, shape = tp.load_bank(args.run)
    K = bank["psf"].shape[1]
    _, _, gap = tp.strongest_baselines(args.run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    img, ref, pos = tp.eval_frames(args.run, split, bank, shape)["test"]
    ref = ref.astype(np.float32)
    out = model_output(module, args.run, img, ref)

    model_eval = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", MODEL[0]))
                             / f"{MODEL[1]}_eval.json").read_text())
    saved = model_eval["results"]["trained"]["summary"]
    base = tp.summarize(tp.window_records(out, ref, pos, size, ppd))
    control = all(abs(base[b]["flip"] - saved[b]["flip"]) <= 1e-5 for b in ("centre", "mid", "edge"))
    print(f"control (the model reproduces its eval): {control}", flush=True)

    variants = {name: paste(out, ref, pos, m, K)
                for name, m in regions(K, cl.RAY_HALF_WIDTH_PX).items()}
    wide = regions(K, cl.ROBUST_HALF_WIDTH_PX)
    variants["rays (3 px band)"] = paste(out, ref, pos, wide["rays"], K)
    variants["outside"] = outside(out, ref, pos, K, size)
    variants["rays: grey light restored"] = restore_rays(out, ref, pos, K, per_channel=False)
    variants["rays: RGB light restored"] = restore_rays(out, ref, pos, K, per_channel=True)
    everything = paste(variants["outside"], ref, pos, np.ones((K, K), bool), K)
    floor = max(r["flip"] for r in tp.window_records(everything, ref, pos, size, ppd))
    print(f"everything pasted (check, ~0): max window FLIP {floor:.2e}", flush=True)
    results = {"model": base}
    for name, v in variants.items():
        results[name] = tp.summarize(tp.window_records(v, ref, pos, size, ppd))
        s = results[name]
        print(f"{name:>26s}: {s['centre']['flip']:.4f} / {s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}",
              flush=True)
    gains = {n: {b: base[b]["flip"] - r[b]["flip"] for b in ("centre", "mid", "edge")}
             for n, r in results.items() if n != "model"}
    unions = ("rays", "gaps", "rays (3 px band)", "rays: grey light restored", "rays: RGB light restored")
    pieces = [n for n in gains if n not in unions]
    ranking = sorted(pieces, key=lambda n: -gains[n]["edge"])

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / "error_split_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": MODEL, "K": K, "window_px": size,
        "radii_px": RADII, "ray_half_width_px": cl.RAY_HALF_WIDTH_PX, "control": control,
        "everything_max_flip": floor, "results": results, "gains": gains, "edge_ranking": ranking}, indent=2))
    lines = ["| region pasted | FLIP centre | FLIP mid | FLIP edge | gain centre | gain mid | gain edge |",
             "|---|---|---|---|---|---|---|",
             (f"| (none: the model) | {base['centre']['flip']:.4f} | {base['mid']['flip']:.4f} | "
              f"{base['edge']['flip']:.4f} | | | |")]
    for n in ranking + list(unions):
        r, g = results[n], gains[n]
        lines.append(f"| {n} | {r['centre']['flip']:.4f} | {r['mid']['flip']:.4f} | "
                     f"{r['edge']['flip']:.4f} | {g['centre']:+.4f} | {g['mid']:+.4f} | {g['edge']:+.4f} |")
    report = (f"# Error split of {MODEL[1]} ({args.run})\n\n"
              f"The test point grid with the exact reference pasted into one region of every source's "
              f"{K} x {K} PSF support (medians over the 35 windows, {size} px). Pieces ranked by the "
              f"edge bin's gain; then the unions and the robustness band. Control (the model "
              f"reproduces its eval to 1e-5): **{control}**; everything pasted: max window FLIP "
              f"{floor:.1e}.\n\n" + "\n".join(lines) + "\n\n"
              "Design and predictions: decision log 2026-12-05 (error split row).\n")
    (out_dir["report"] / "error_split.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
