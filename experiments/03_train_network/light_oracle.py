"""Ray light oracle (decision log 2026-12-07, ray light oracle design row): how much of the rays'
remaining error a smooth light factor per ray can take, inside the current best.

The current best's output (error_split.model_output, model current_best.CURRENT_BEST) is scaled in
each test source's ray band (ceiling.coma_masks at RAY_HALF_WIDTH_PX) at R_MIN <= r < R_MAX px by
a factor f(ray k, r, channel), the rest of the frame untouched, and re-scored on the test point
grid. Each family is fitted per (source, ray) by least squares on ln(ref / model) of the band's
light in 1 px bins of r (bins with light in both), per channel, or on luminance for the grey
families (one factor for R, G, B). The fits read the test PSFs' exact reference: ceilings.

    G0  f = e^a                       one grey gain per ray (BrightMLP's own reach: a diagnostic)
    G1  f = e^a (r / R0)^alpha        grey gain and a tilt along the ray
    C0  f_c = e^a_c                   a gain per channel
    C1  f_c = e^a_c (r / R0)^alpha_c  a gain and a tilt per channel
    NP2 per (ray, segment R_MIN-32 / 32-R_MAX) per channel, the band's light restored (the scratch
        measurement's ceiling, which it must reproduce to NP2_TOL)
    NP4 per (ray, 4 px bin of r) per channel, restored

    uv run python experiments/03_train_network/light_oracle.py --run default

Writes outputs/03_train_network/<run>/ray_light/{eval,report}/light_oracle.*
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import slangpy as spy

from neuralglare.io import luminance
from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl
import error_split as es
import train_points as tp  # puts 02_slang_plumbing on sys.path
from train_levels import environment

STUDY = "ray_light"
R_MIN, R_MAX = cl.ANNULUS_PX, 63.0     # the splat's reach inside the PSF (error_split.RADII)
R0 = 16.0                              # px: the tilt's pivot, as the splat's D0
SEGMENTS = (R_MIN, 32.0, R_MAX)        # NP2: error_split's near / mid segments
NP4_STEP = 4.0
FAMILIES = ("G0", "G1", "C0", "C1")
# Post hoc (decision log 2026-12-07, ray light oracle result row), not part of the gate or the
# choice: CG1 f_c = e^a_c (r / R0)^alpha, a gain per channel and one grey tilt, fitted jointly;
# G0n, G0's gains rescaled per source so the rays' band keeps its luminance (what BrightMLP's
# softmax over the rays can do: move light between rays, not add it)
POST_HOC = ("CG1", "G0n")
# Stage 0 of the splat light network (decision log 2026-12-07, a light network for the splats
# design row): CG1 under the build's constraints. Per ray the tilt is normalised (the ray's band
# luminance over R_MIN..R_MAX kept), then per source, family and channel the gains are rescaled so
# the family's band light per channel is kept (a softmax over the family's rays per channel).
BRIGHT = "CG1n"
BRIGHT_GATE = 0.0022                   # CG1n's edge gain (10 delta_coma)
# Stage 0 of the splat light budget (decision log 2026-12-07, a splat light budget design row):
# CG1 as fitted (it may add light), the light it adds per source and channel subtracted from the
# source's own output pixel, so every source keeps its light
BUDGET = "CG1c"
BUDGET_GATE = 0.0022                   # CG1c's edge gain (10 delta_coma)
NP2_SCRATCH = {"centre": 0.0009, "mid": 0.0041, "edge": 0.0052}   # the design row's measurement
NP2_TOL = 1e-4
CONTROL_TOL = 1e-5
GATE = 0.0022                          # edge gain of the best smooth family (10 delta_coma)
CHOICE_MARGIN = 0.0005
BINS = ("centre", "mid", "edge")


def geometry(K):
    """About the centre pixel of a K x K support: the band (rays within reach), each pixel's ray,
    its radius, its 1 px r bin, and the NP2 / NP4 group labels (ray x segment)."""
    m = cl.coma_masks(K, cl.RAY_HALF_WIDTH_PX)
    c = K // 2
    y, x = np.mgrid[:K, :K]
    r = np.hypot(x - c, y - c)
    band = m["rays"] & (r >= R_MIN) & (r < R_MAX)
    np2 = np.digitize(r, SEGMENTS) - 1
    np4 = np.floor((r - R_MIN) / NP4_STEP).astype(int)
    n4 = int(np.ceil((R_MAX - R_MIN) / NP4_STEP))
    return {"band": band, "ray": m["ray"], "r": r, "rbin": np.floor(r).astype(int),
            "np2": m["ray"] * (len(SEGMENTS) - 1) + np2, "np4": m["ray"] * n4 + np4}


def fit(y, x, tilt):
    """Least squares of y (ln ratio per r bin) on (1, x) or on 1: (a, alpha)."""
    if not tilt or len(y) < 2:
        return float(np.mean(y)) if len(y) else 0.0, 0.0
    (a, alpha), *_ = np.linalg.lstsq(np.stack([np.ones_like(x), x], 1), y, rcond=None)
    return float(a), float(alpha)


def ray_factors(o, e, sel, rbin, family):
    """A family's fitted parameters for one ray: (a, alpha) per channel, (3, 2); the grey
    families' channels share them."""
    bins = rbin[sel]
    edges = np.unique(bins)
    x = np.log((edges + 0.5) / R0)
    have = np.stack([np.bincount(bins, o[sel][:, c])[edges] for c in range(3)], 1)   # (n bins, 3)
    want = np.stack([np.bincount(bins, e[sel][:, c])[edges] for c in range(3)], 1)
    tilt = family in ("G1", "C1")
    if family in ("CG1", "CG1n", "CG1c"):   # one tilt shared by the channels, a gain each
        rows, ys = [], []
        for c in range(3):
            ok = (have[:, c] > 0) & (want[:, c] > 0)
            onehot = np.zeros((ok.sum(), 3))
            onehot[:, c] = 1
            rows.append(np.concatenate([onehot, x[ok, None]], 1))
            ys.append(np.log(want[ok, c] / have[ok, c]))
        A, y = np.concatenate(rows), np.concatenate(ys)
        if len(y) < 4:
            return np.zeros((3, 2))
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        return np.stack([sol[:3], np.full(3, sol[3])], 1)
    if family in ("G0", "G0n", "G1"):
        lh, lw = luminance(have), luminance(want)
        ok = (lh > 0) & (lw > 0)
        return np.repeat([fit(np.log(lw[ok] / lh[ok]), x[ok], tilt)], 3, 0)
    out = []
    for c in range(3):
        ok = (have[:, c] > 0) & (want[:, c] > 0)
        out.append(fit(np.log(want[ok, c] / have[ok, c]), x[ok], tilt))
    return np.array(out)


def apply(out, ref, positions, K, geo, family):
    """out with each test source's ray band scaled by `family` (module docstring), and the fitted
    parameters per (source, ray): {(x, y): (RAYS, 3, 2)} (empty for NP2 / NP4), and for BUDGET
    the light taken from each source's pixel as a share of it per channel: {(x, y): (3,)}."""
    res = out.copy()
    h, w = out.shape[:2]
    c = K // 2
    params, taken = {}, {}
    for px, py in positions:
        x0, y0 = int(px) - c, int(py) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        o, e = res[fy0:fy1, fx0:fx1], ref[fy0:fy1, fx0:fx1]
        band = geo["band"][sl]
        if family in ("NP2", "NP4"):
            o[...] = cl.restore_ray_light(o, e, band, geo[family.lower()][sl])
            continue
        assert x0 <= int(px) < x0 + K and fx0 <= int(px) < fx1 and fy0 <= int(py) < fy1
        ray, r, rbin = geo["ray"][sl], geo["r"][sl], geo["rbin"][sl]
        p = np.zeros((cl.SPIKES, 3, 2))
        sels = [band & (ray == k) for k in range(cl.SPIKES)]
        for k, sel in enumerate(sels):
            if sel.any():
                p[k] = ray_factors(o, e, sel, rbin, family)
        if family == "G0n":                 # the band keeps its luminance: gains only move light
            have = np.array([luminance(o[s].sum(0)[None])[0] for s in sels])
            p[:, :, 0] -= np.log((np.exp(p[:, 0, 0]) * have).sum() / have.sum())
        if family == BRIGHT:
            for k, sel in enumerate(sels):  # the tilt keeps the ray's band luminance
                lum = luminance(o[sel])
                if sel.any() and lum.sum() > 0:
                    p[k, :, 0] -= np.log((lum * (r[sel] / R0) ** p[k, 0, 1]).sum() / lum.sum())
            for fam in (0, 1):              # each family keeps its band light per channel
                ks = [k for k in range(fam, cl.SPIKES, 2) if sels[k].any()]
                have = np.array([o[sels[k]].sum(0) for k in ks])                        # (rays, 3)
                new = np.array([(o[sels[k]] * np.exp(p[k][:, 0][None] + p[k][:, 1][None]
                                                     * np.log(r[sels[k]] / R0)[:, None])).sum(0)
                                for k in ks])
                scale = np.divide(new.sum(0), have.sum(0), out=np.ones(3), where=have.sum(0) > 0)
                for k in ks:
                    p[k, :, 0] -= np.log(scale)
        before = sum(o[sel].sum(0) for sel in sels if sel.any())
        for k, sel in enumerate(sels):
            if sel.any():
                lr = np.log(r[sel] / R0)[:, None]
                o[sel] = o[sel] * np.exp(p[k][:, 0][None] + p[k][:, 1][None] * lr)
        if family == BUDGET:                # the light added, taken from the source's own pixel
            added = sum(o[sel].sum(0) for sel in sels if sel.any()) - before
            pixel = res[int(py), int(px)].copy()
            res[int(py), int(px)] = pixel - added
            taken[(int(px), int(py))] = added / pixel
        params[(int(px), int(py))] = p
    return res, params, taken


def param_summary(params, positions, shape):
    """Per H bin, medians over (source, ray): the grey gain a and tilt alpha (channel mean), and
    the colour: a_B - a_R and alpha_B - alpha_R."""
    h, w = shape[:2]
    out = {}
    for name, lo, hi in tp.BINS:
        sel = [params[(int(x), int(y))] for x, y in positions
               if lo <= tp.field_height(x, y, w, h) < hi and (int(x), int(y)) in params]
        if not sel:
            continue
        p = np.concatenate(sel)                                        # (sources x RAYS, 3, 2)
        out[name] = {"a": float(np.median(p[:, :, 0].mean(1))), "alpha": float(np.median(p[:, :, 1].mean(1))),
                     "a_b_minus_r": float(np.median(p[:, 2, 0] - p[:, 0, 0])),
                     "alpha_b_minus_r": float(np.median(p[:, 2, 1] - p[:, 0, 1]))}
    return out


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
    out = es.model_output(module, args.run, img, ref)
    geo = geometry(K)

    model_eval = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                             / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    base = tp.summarize(tp.window_records(out, ref, pos, size, ppd))
    control = all(abs(base[b]["flip"] - model_eval[b]["flip"]) <= CONTROL_TOL for b in BINS)
    print(f"control (f = 1 reproduces the model's eval): {control}", flush=True)

    results, gains, fitted = {"model": base}, {}, {}
    taken = {}
    for family in ("NP2", "NP4", *FAMILIES, *POST_HOC, BRIGHT, BUDGET):
        scaled, params, taken_ = apply(out, ref, pos, K, geo, family)
        taken |= taken_
        results[family] = tp.summarize(tp.window_records(scaled, ref, pos, size, ppd))
        gains[family] = {b: base[b]["flip"] - results[family][b]["flip"] for b in BINS}
        if params:
            fitted[family] = param_summary(params, pos, shape)
        print(f"{family}: gain " + " / ".join(f"{gains[family][b]:+.4f}" for b in BINS), flush=True)

    np2_check = all(abs(gains["NP2"][b] - NP2_SCRATCH[b]) <= NP2_TOL for b in BINS)
    best = max(FAMILIES, key=lambda f: gains[f]["edge"])
    gate = gains[best]["edge"] >= GATE
    close = [f for f in FAMILIES if gains[best]["edge"] - gains[f]["edge"] <= CHOICE_MARGIN]
    # FAMILIES runs from the smallest to the largest; ties within the margin: the larger mid gain
    smallest = min(close, key=FAMILIES.index)
    tied = [f for f in close if FAMILIES.index(f) == FAMILIES.index(smallest)]
    choice = max(tied, key=lambda f: gains[f]["mid"])
    if "G0" in close:
        meaning = "G0 within the margin: BrightMLP's training or capacity, not its outputs"
    else:
        meaning = {"G1": "a grey tilt along the ray (BrightMLP + a tilt output)",
                   "C0": "a gain per channel (BrightMLP 3 outputs, softmax over the rays per channel)",
                   "C1": "a gain and a tilt per channel"}[choice]
    reading = {"control": control, "np2_reproduces_scratch": np2_check, "best_smooth": best,
               "gate": {"min_edge_gain": GATE, "edge_gain": gains[best]["edge"], "passed": bool(gate)},
               "within_margin": close, "choice": choice, "meaning": meaning,
               "colour_part_edge": gains["C1"]["edge"] - gains["G1"]["edge"],
               "post_hoc": {"cg1_minus_c1": {b: gains["CG1"][b] - gains["C1"][b] for b in BINS},
                            "g0_needs_more_ray_light": {b: gains["G0"][b] - gains["G0n"][b] for b in BINS}},
               "bright_stage0": {"family": BRIGHT, "min_edge_gain": BRIGHT_GATE,
                                 "edge_gain": gains[BRIGHT]["edge"],
                                 "passed": bool(gains[BRIGHT]["edge"] >= BRIGHT_GATE),
                                 "cg1_minus_cg1n": {b: gains["CG1"][b] - gains[BRIGHT][b] for b in BINS}}}
    shares = np.array(list(taken.values()))                              # (sources, 3)
    reading["budget_stage0"] = {
        "family": BUDGET, "min_edge_gain": BUDGET_GATE, "edge_gain": gains[BUDGET]["edge"],
        "passed": bool(gains[BUDGET]["edge"] >= BUDGET_GATE),
        "cg1_minus_cg1c": {b: gains["CG1"][b] - gains[BUDGET][b] for b in BINS},
        "pixel_share_taken": {"median": np.median(shares, 0).tolist(), "max": shares.max(0).tolist(),
                              "min": shares.min(0).tolist()}}

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / "light_oracle_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size,
        "ray_half_width_px": cl.RAY_HALF_WIDTH_PX, "r_range_px": [R_MIN, R_MAX], "r0_px": R0,
        "segments_px": SEGMENTS, "np4_step_px": NP4_STEP, "reading": reading, "results": results,
        "gains": gains, "fitted": fitted}, indent=2))

    lines = ["| factor | FLIP centre | FLIP mid | FLIP edge | gain centre | gain mid | gain edge |",
             "|---|---|---|---|---|---|---|",
             (f"| (none: the model) | {base['centre']['flip']:.4f} | {base['mid']['flip']:.4f} | "
              f"{base['edge']['flip']:.4f} | | | |")]
    for f in (*FAMILIES, "NP2", "NP4"):
        r_, g = results[f], gains[f]
        lines.append(f"| {f} | {r_['centre']['flip']:.4f} | {r_['mid']['flip']:.4f} | {r_['edge']['flip']:.4f} | "
                     f"{g['centre']:+.4f} | {g['mid']:+.4f} | {g['edge']:+.4f} |")
    hoc = reading["post_hoc"]
    post = [lines[0], lines[1]] + [
        f"| {f} | {results[f]['centre']['flip']:.4f} | {results[f]['mid']['flip']:.4f} | "
        f"{results[f]['edge']['flip']:.4f} | " + " | ".join(f"{gains[f][b]:+.4f}" for b in BINS) + " |"
        for f in POST_HOC]
    post_text = ("## Post hoc (not part of the gate or the choice)\n\n"
                 "CG1: a gain per channel and one grey tilt, fitted jointly. G0n: G0's gains rescaled per "
                 "source so the rays' band keeps its luminance (what BrightMLP's softmax can do).\n\n"
                 + "\n".join(post) + "\n\n"
                 "CG1 - C1 (centre / mid / edge): " + " / ".join(f"{hoc['cg1_minus_c1'][b]:+.4f}" for b in BINS)
                 + ". G0 - G0n, the part of G0 that needs more light in the rays: "
                 + " / ".join(f"{hoc['g0_needs_more_ray_light'][b]:+.4f}" for b in BINS) + ".\n\n")
    st0 = reading["bright_stage0"]
    post_text += ("## Splat light network, stage 0\n\n"
                  f"{BRIGHT}: CG1 under the build's constraints (the tilt keeps each ray's band luminance; "
                  "each family keeps its band light per channel). Design: decision log 2026-12-07 (a light "
                  "network for the splats design row).\n\n" + "\n".join([lines[0], lines[1]]) + "\n"
                  f"| {BRIGHT} | " + " | ".join(f"{results[BRIGHT][b]['flip']:.4f}" for b in BINS) + " | "
                  + " | ".join(f"{gains[BRIGHT][b]:+.4f}" for b in BINS) + " |\n\n"
                  "CG1 - CG1n (what the constraints cost): "
                  + " / ".join(f"{st0['cg1_minus_cg1n'][b]:+.4f}" for b in BINS)
                  + f". **Gate** ({BRIGHT} >= {BRIGHT_GATE:g} at the edge): {st0['edge_gain']:+.4f}, "
                  f"**{'passed' if st0['passed'] else 'FAILED'}**.\n\n")
    bud = reading["budget_stage0"]
    share = bud["pixel_share_taken"]
    post_text += ("## Splat light budget, stage 0\n\n"
                  f"{BUDGET}: CG1 as fitted, the light it adds per source and channel subtracted from the "
                  "source's own output pixel (every source keeps its light). Design: decision log 2026-12-07 "
                  "(a splat light budget design row).\n\n" + "\n".join([lines[0], lines[1]]) + "\n"
                  f"| {BUDGET} | " + " | ".join(f"{results[BUDGET][b]['flip']:.4f}" for b in BINS) + " | "
                  + " | ".join(f"{gains[BUDGET][b]:+.4f}" for b in BINS) + " |\n\n"
                  "CG1 - CG1c (what paying at the source pixel costs): "
                  + " / ".join(f"{bud['cg1_minus_cg1c'][b]:+.4f}" for b in BINS)
                  + ". Light taken as a share of the source pixel's, R / G / B: median "
                  + " / ".join(f"{v:.3%}" for v in share["median"]) + ", max "
                  + " / ".join(f"{v:.3%}" for v in share["max"]) + ", min "
                  + " / ".join(f"{v:.3%}" for v in share["min"])
                  + f". **Gate** ({BUDGET} >= {BUDGET_GATE:g} at the edge): {bud['edge_gain']:+.4f}, "
                  f"**{'passed' if bud['passed'] else 'FAILED'}**.\n\n")
    plines = ["| family | bin | a (grey) | alpha (grey) | a_B - a_R | alpha_B - alpha_R |",
              "|---|---|---|---|---|---|"]
    for f, per in fitted.items():
        for b, v in per.items():
            plines.append(f"| {f} | {b} | {v['a']:+.3f} | {v['alpha']:+.3f} | {v['a_b_minus_r']:+.3f} | "
                          f"{v['alpha_b_minus_r']:+.3f} |")
    report = (f"# Ray light oracle inside {es.MODEL[1]} ({args.run})\n\n"
              f"The test point grid with each source's ray band (+-{cl.RAY_HALF_WIDTH_PX:g} px, "
              f"{R_MIN:g} <= r < {R_MAX:g} px) scaled by a fitted light factor per ray (medians over the "
              f"35 windows, {size} px). Control (f = 1 reproduces the model's eval to {CONTROL_TOL:g}): "
              f"**{control}**; NP2 reproduces the scratch measurement to {NP2_TOL:g}: **{np2_check}**.\n\n"
              + "\n".join(lines) + "\n\n"
              f"**Gate** (best smooth family >= {GATE:g} at the edge): {best} {gains[best]['edge']:+.4f}, "
              f"**{'passed' if gate else 'FAILED'}**. Within {CHOICE_MARGIN:g} of it: {', '.join(close)}; "
              f"**choice: {choice}** ({meaning}). Colour part at the edge (C1 - G1): "
              f"{reading['colour_part_edge']:+.4f}.\n\n" + post_text +
              "## Fitted factors\n\nMedians over (source, ray) per H bin: ln gain a and tilt alpha "
              f"(f = e^a (r / {R0:g})^alpha; > 0: the model too dark), channel means, and blue minus red.\n\n"
              + "\n".join(plines) + "\n\n"
              "Design and predictions: decision log 2026-12-07 (ray light oracle design row).\n")
    (out_dir["report"] / "light_oracle.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
