"""Ray cross-section oracle inside the current model (decision log 2026-12-05, cross-section
oracle row): which cross-ray profile family gets the current best's rays close to the lens?

The error split (error_split.py) put most of the current best's remaining error in its rays, and
mostly in their shape, not their light. Here each profile family is fitted to the exact test PSFs
as ceiling.py's ray cross-section oracle does (5x oversampled bank; every fine cell at
r >= ANNULUS_PX belongs to its nearest ray's wedge; per wedge the profile across the ray is the
family, every parameter a + b ln(r / 16 px), fitted by soft-L1 on the log error; each 1 px radius
bin keeps its exact light), and the fitted wedges (r >= 9 px inside the K x K support: rays and the
gaps between them) are pasted into the current best's output at every test source; the rest of
the frame is the model's. Scored with the gap study's windows on the test point grid.

Families (ceiling.py's, plus three new ones):
    xs_exact            the exact profile averaged per 1 px of radius and 0.2 px across: the floor
                        of any family of this form
    xs_line             one cell-integrated Gaussian line per (ray, channel): the splat's own form
    xs_line_grey        one Gaussian line per ray, shared by the three channels (light per
                        channel kept): does the engine need a width per channel?
    xs_box              a flat-topped line: a box of half-width a blurred by a Gaussian
    xs_line_skirt       two Gaussians, each with its own offset and width
    xs_line_eskirt      a Gaussian line plus exponential (Laplace) wings
    xs_line_cskirt      a Gaussian line plus Lorentzian wings (tails ~ 1 / d^2)
    xs_line_cskirt_bg   ... plus a flat glow
and two references: the model itself, and the exact wedges pasted (the region's floor).

    uv run python experiments/03_train_network/xs_oracle.py --run default

Writes outputs/03_train_network/<run>/xs_in_model/{eval,report}/xs_oracle.*

Ray wings (decision log 2026-12-06, ray wings FLIP oracle row): the bounded skirts of
skirt_targets.py, each sharing the line's offset, defined here (one definition for both scripts):
    xs_line_skirt_cap   a Gaussian line plus a Gaussian skirt no wider than SIGMA_CAP_PX
    xs_line_cskirt8     a Gaussian line plus a Lorentzian skirt cut to |d| < CUT_PX, renormalised
Any family + "_grey" is fitted with one shape for the three channels. --families picks the
families, --band also scores each fit pasted into the ±3 px ray band only (the model's output, its
glow included, kept between the rays), --tag names the outputs (xs_oracle_<tag>.*):

    uv run python experiments/03_train_network/xs_oracle.py --tag wings --band --families
        xs_exact xs_line_grey xs_line_skirt_grey xs_line_skirt_cap_grey xs_line_cskirt8_grey
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from neuralglare.paths import psf_bank_path, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
sys.path.insert(0, str(ROOT / "experiments" / "01_gap_study"))
import ceiling as cl  # puts 02_slang_plumbing on sys.path
import error_split as es
import train_points as tp
from exact_pointgrid import splat

STUDY = "xs_in_model"
VARIANTS = ("xs_exact", "xs_line", "xs_line_grey", "xs_box", "xs_line_skirt", "xs_line_eskirt",
            "xs_line_cskirt", "xs_line_cskirt_bg")
CLASSES = VARIANTS[1:]                  # the parametric families (xs_exact is the floor)
DELTA_COMA = 2.18e-4
BIG_GAIN = 10 * DELTA_COMA              # the rule's threshold (0.0022)
# (init, lower, upper), each parameter as [value at XS_R0_PX, slope per e-fold of r], as ceiling.py
XS_BOX = ([0.0, 0.0, np.log(0.3), 0.0, np.log(0.3), 0.0],        # offset, ln sigma, ln half-width a
          [-2, -2, np.log(0.05), -2, np.log(0.02), -2], [2, 2, np.log(4.0), 2, np.log(4.0), 2])
XS_ESKIRT = ([np.log(0.05), 0.0, 0.0, 0.0, np.log(1.0), 0.0],    # ln weight, offset, ln scale b
             [-12, -4, -3, -3, np.log(0.1), -2], [2, 4, 3, 3, np.log(20.0), 2])
CUT_PX = 8.0                            # glare.slang SPLAT_HALF_WIDTH: xs_line_cskirt8's cut
SIGMA_CAP_PX = 1.3                      # xs_line_skirt_cap's bound (6 sigma ~ the 8 px cut)
# The shared-offset skirts after ceiling.XS_LINE (decision log 2026-12-06, bounded skirts row):
# (init, lower, upper) of [ln W at XS_R0_PX, slope, z at XS_R0_PX, slope]; z = ln gamma
# (cskirt8) or logit(sigma_s / SIGMA_CAP_PX) (skirt_cap)
SHARED_SKIRT = {
    "xs_line_cskirt8": ([np.log(0.1), 0.0, np.log(0.7), 0.0], [-12, -4, -3, -3], [2, 4, 3, 3]),
    "xs_line_skirt_cap": ([np.log(0.1), 0.0, 0.5, 0.0], [-12, -4, -6, -3], [2, 4, 6, 3]),
}
WINGS = ("xs_exact", "xs_line_grey", "xs_line_skirt_grey", "xs_line_skirt_cap_grey",
         "xs_line_cskirt8_grey")
GREY = "_grey"                          # a family's suffix: one shape for the three channels
TAG_ROWS = {"wings": "ray wings FLIP oracle row",                  # a tagged run's design row
            "channels": "per-channel line widths, FLIP oracle row",
            "channel_split": "per-channel lines split: width vs offset row"}
# Per-channel lines split (decision log 2026-12-06): one offset shared by R, G, B, a width per
# channel, fitted over the three channels together (fit_shared's per-channel shape)
CWIDTH = "xs_line_cwidth"
# Per-channel offsets (decision log 2026-12-06, per-channel offsets row): an offset per channel,
# one shared width, fitted over the three channels together; "_wide": the offset parameters (mu at
# XS_R0_PX and its slope) bounded at +-OFFSET_WIDE instead of ceiling.XS_LINE's +-2
COFFSET = "xs_line_coffset"
JOINT = (CWIDTH, COFFSET)               # one parameter vector, a shape per channel
WIDE = "_wide"
OFFSET_WIDE = 4.0
CHANNEL_OFFSET = (COFFSET, "xs_line_wide_grey", "xs_line_coffset_wide")
TAG_ROWS["channel_offset"] = "per-channel offsets, measured directly, and the offset bound row"


def cell_laplace(d, mu, b, s):
    """A unit-area Laplace density exp(-|d - mu| / b) / 2b integrated over a 1/s px cell."""
    h = 0.5 / s

    def cdf(u):
        return np.where(u < 0, 0.5 * np.exp(np.minimum(u, 0) / b), 1 - 0.5 * np.exp(-np.maximum(u, 0) / b))
    return cdf(d + h - mu) - cdf(d - h - mu)


def cell_box(d, mu, sigma, a, s):
    """A unit-area box of half-width a blurred by a Gaussian (sigma), integrated over a 1/s px
    cell. G is the antiderivative of Phi(u / sigma). Far in the tails the four terms cancel to
    round-off, which can go below 0: clipped (the log loss needs a non-negative profile)."""
    h = 0.5 / s

    def G(u):
        z = u / sigma
        return u * ndtr(z) + sigma * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    v = (G(d + h - mu + a) - G(d - h - mu + a) - G(d + h - mu - a) + G(d - h - mu - a)) / (2 * a)
    return np.maximum(v, 0.0)


def family(variant):
    """A family's base: without "_grey" (one shape for R, G, B) and "_wide" (wider offset bound)."""
    return variant.removesuffix(GREY).removesuffix(WIDE)


def bounds(variant):
    """(init, lower, upper) of a family's parameters (a "_grey" family's are its base's; a
    "_wide" family's offset parameters bounded at +-OFFSET_WIDE)."""
    b = base_bounds(family(variant))
    if WIDE in variant:
        n = 6 if family(variant) == COFFSET else 2      # the offset parameters come first
        b[1][:n], b[2][:n] = -OFFSET_WIDE, OFFSET_WIDE
    return b


def base_bounds(v):
    """(init, lower, upper) of a base family's parameters, new arrays."""
    if v == CWIDTH:                         # XS_LINE's offset, then its width once per channel
        return tuple(np.asarray(cl.XS_LINE[i][:2] + cl.XS_LINE[i][2:] * 3, float) for i in range(3))
    if v == COFFSET:                        # XS_LINE's offset once per channel, then its width
        return tuple(np.asarray(cl.XS_LINE[i][:2] * 3 + cl.XS_LINE[i][2:], float) for i in range(3))
    if v in cl.XS_VARIANTS:
        return cl.xs_bounds(v)
    if v in SHARED_SKIRT:
        return tuple(np.concatenate([np.asarray(cl.XS_LINE[i], float),
                                     np.asarray(SHARED_SKIRT[v][i], float)]) for i in range(3))
    parts = [XS_BOX] if v == "xs_box" else [cl.XS_LINE, XS_ESKIRT]
    return tuple(np.concatenate([np.asarray(p[i], float) for p in parts]) for i in range(3))


def skirt_width(p, x, variant):
    """A shared-offset skirt's width at x = ln(r / XS_R0_PX): sigma_s (skirt_cap) or gamma."""
    z = p[..., 6] + p[..., 7] * x
    if variant.removesuffix(GREY) == "xs_line_skirt_cap":
        return SIGMA_CAP_PX / (1 + np.exp(-z))
    return np.exp(z)


def profile(p, d, x, variant, s):
    """The family's unnormalised cross-section (ceiling.cross_profile for its own families). A
    shared-offset skirt is unit area (inside the cut for cskirt8), so W / (1 + W) is its share of
    the ray's light."""
    v = family(variant)
    if v in cl.XS_VARIANTS:
        return cl.cross_profile(p, d, x, v, s)

    def lin(i):
        return p[i] + p[i + 1] * x
    if v == "xs_box":
        return cell_box(d, lin(0), np.exp(lin(2)), np.exp(lin(4)), s)
    if v in SHARED_SKIRT:
        mu = lin(0)
        line = cl.cell_gauss(d, mu, np.exp(lin(2)), s)
        W = np.exp(lin(4))
        width = skirt_width(p, x, v)
        if v == "xs_line_skirt_cap":
            return line + W * cl.cell_gauss(d, mu, width, s)
        inside = (np.arctan((CUT_PX - mu) / width) + np.arctan((CUT_PX + mu) / width)) / np.pi
        return line + W * np.where(np.abs(d) < CUT_PX, cl.cell_cauchy(d, mu, width, s), 0.0) / inside
    return (cl.cell_gauss(d, lin(0), np.exp(lin(2)), s)
            + np.exp(lin(4)) * cell_laplace(d, lin(6), np.exp(lin(8)), s))


def fit_shared(ts_, d, r, variant, s):
    """ceiling.fit_cross with one parameter vector shared by the channels in ts_ (each keeps its
    own light per 1 px radius bin): one channel is fit_cross exactly."""
    eps = cl.XS_FIT_EPS / s ** 2
    _, inv = np.unique(np.floor(r).astype(int), return_inverse=True)
    lights = [np.bincount(inv, weights=t) for t in ts_]

    def recon(shape, light):
        z = np.bincount(inv, weights=shape)
        return light[inv] * shape / np.where(z > 0, z, 1.0)[inv]

    x = np.log(r / cl.XS_R0_PX)
    p0, lo, hi = bounds(variant)

    def shapes(p):
        """One shape per channel: the family's, the same for all, or a JOINT family's own."""
        v = family(variant)
        if v in JOINT:
            assert len(ts_) == 3, f"{v} is fitted over the three channels together"
        if v == CWIDTH:
            return [cl.cell_gauss(d, p[0] + p[1] * x, np.exp(p[2 + 2 * c] + p[3 + 2 * c] * x), s)
                    for c in range(3)]
        if v == COFFSET:
            return [cl.cell_gauss(d, p[2 * c] + p[2 * c + 1] * x, np.exp(p[6] + p[7] * x), s)
                    for c in range(3)]
        return [profile(p, d, x, variant, s)] * len(ts_)

    def residual(p):
        return np.concatenate([np.log(recon(shape, li) + eps) - np.log(t + eps)
                               for shape, t, li in zip(shapes(p), ts_, lights)])
    fit = least_squares(residual, p0, bounds=(lo, hi), loss="soft_l1", f_scale=0.1)
    return [recon(shape, li) for shape, li in zip(shapes(fit.x), lights)], fit.x


def wedge_kernel(job):
    """(fine PSF, variant) -> (pixel kernel, {ray: [params per fit]}): ceiling.separable_rays with
    this script's families; the far wedges rebuilt, the rest exact. One job per PSF."""
    fine, variant = job
    fine = fine.astype(np.float64)
    s = cl.OVERSAMPLE
    geo = cl.xs_geometry(fine.shape[0] // s, s)
    out, params = np.zeros(fine.shape), {}
    for k in range(cl.SPIKES):
        sel = geo["far"] & (geo["ray"] == k)
        d, r = geo["d"][sel], geo["r"][sel]
        if variant == "xs_exact":
            for ch in range(3):
                out[..., ch][sel], _ = cl.fit_cross(fine[..., ch][sel], d, r, variant, s)
            continue
        joint = variant.endswith(GREY) or family(variant) in JOINT
        groups = [[0, 1, 2]] if joint else [[0], [1], [2]]
        params[k] = []
        for chs in groups:
            recon, p = fit_shared([fine[..., ch][sel] for ch in chs], d, r, variant, s)
            for ch, v in zip(chs, recon):
                out[..., ch][sel] = v
            params[k].append(p.tolist())
    return cl.bin_fine(np.where(geo["far"][..., None], out, fine), s), params


def far_mask(K):
    """The pixels pasted: r >= ANNULUS_PX about the centre pixel, inside the K x K support."""
    c = K // 2
    y, x = np.mgrid[:K, :K]
    return np.hypot(x - c, y - c) >= cl.ANNULUS_PX


def line_widths(params, records):
    """Medians per H bin of the first line's sigma at r = 16 px and its slope per e-fold of r."""
    rows = {b: [] for b in cl.BINS}
    for rec, fits in zip(records, params):
        b = "centre" if rec["H"] < 1 / 3 else "mid" if rec["H"] < 2 / 3 else "edge"
        rows[b] += [p for ps in fits.values() for p in ps]
    return {b: {"sigma_px": float(np.median([np.exp(p[2]) for p in ps])),
                "sigma_slope": float(np.median([p[3] for p in ps]))} for b, ps in rows.items()}


def skirt_summary(variant, params, records):
    """Medians per H bin of a skirt family's share w and width at r = XS_R0_PX
    (skirt_targets.at_r: the free skirt's two Gaussians ordered by width)."""
    import skirt_targets as st  # lazy: skirt_targets imports this module
    arr = np.array([[fits[k][0] for k in range(cl.SPIKES)] for fits in params])  # (src, RAYS, P)
    H = np.array([rec["H"] for rec in records])
    c = st.at_r(arr, cl.XS_R0_PX, variant.removesuffix(GREY))
    out = {}
    for b, lo, hi in (("centre", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("edge", 2 / 3, 1.01)):
        sel = (H >= lo) & (H < hi)
        out[b] = {"w": float(np.median(c["w"][sel])), "width_px": float(np.median(c["sigma_s"][sel])),
                  "core_sigma_px": float(np.median(c["sigma"][sel]))}
    return out


def wings_report(args, results, skirts, environment_, K, size):
    """The ray wings FLIP oracle (decision log 2026-12-06): gains over the grey line per paste,
    the share of the free skirt's gain the capped one keeps, and the row's rule (band, edge)."""
    bins = cl.BINS
    base, free, cap = "xs_line_grey", "xs_line_skirt_grey", "xs_line_skirt_cap_grey"
    pastes = ["wedge"] + (["band"] if args.band else [])

    def name(v, paste):
        return v if paste == "wedge" else f"{v} band"

    def flip(n, b):
        return results[n][b]["flip"]
    control = all(abs(flip("identity wedges", b) - flip("exact wedges", b)) <= 1e-3 for b in bins)
    classes = [v for v in args.families if v != "xs_exact"]
    gains = {p: {v: {b: flip(name(base, p), b) - flip(name(v, p), b) for b in bins}
                 for v in classes} for p in pastes}
    reading = {"control": control, "base": base, "gains_over_base": gains}
    if free in classes and cap in classes:
        reading["cap_kept"] = {p: {b: gains[p][cap][b] / gains[p][free][b]
                                   if gains[p][free][b] > 0 else None for b in bins}
                               for p in pastes}
        p = pastes[-1]                                      # the rule reads the band paste
        g, kept = gains[p][cap]["edge"], reading["cap_kept"][p]["edge"]
        reading["rule_paste"] = p
        reading["rule"] = ("no wing" if g < BIG_GAIN else
                           "build the capped skirt" if kept is not None and kept >= 0.7 else
                           "haze matters: decide a haze component first")
    elif "xs_line" in classes and COFFSET in classes:       # channel_offset row
        reading["offset_share"] = {p: {b: gains[p][COFFSET][b] / gains[p]["xs_line"][b]
                                       if gains[p]["xs_line"][b] > 0 else None for b in bins}
                                   for p in pastes}
        p = pastes[-1]
        g, share = gains[p][COFFSET]["edge"], reading["offset_share"][p]["edge"]
        reading["rule_paste"] = p
        reading["rule"] = ("per-channel offsets, shared width (4 -> 8 outputs)"
                           if g >= BIG_GAIN and share is not None and share >= 0.7 else
                           "per-channel offsets and widths (4 -> 12 outputs)")
        wide_base, wide = "xs_line_wide_grey", "xs_line_coffset_wide"
        if wide_base in classes and wide in classes:
            reading["wide_gain"] = {q: {b: flip(name(wide_base, q), b) - flip(name(wide, q), b)
                                        for b in bins} for q in pastes}
            reading["wide_minus_bounded"] = {q: {b: reading["wide_gain"][q][b] - gains[q][COFFSET][b]
                                                 for b in bins} for q in pastes}
            reading["bound_rule"] = ("widen the pre-fit targets' offset bound"
                                     if reading["wide_minus_bounded"][p]["edge"] >= BIG_GAIN / 2
                                     else "the +-2 offset bound stays")
    elif "xs_line" in classes and CWIDTH in classes:        # width vs offset (channel_split row)
        reading["width_share"] = {p: {b: gains[p][CWIDTH][b] / gains[p]["xs_line"][b]
                                      if gains[p]["xs_line"][b] > 0 else None for b in bins}
                                  for p in pastes}
        p = pastes[-1]
        g, share = gains[p][CWIDTH]["edge"], reading["width_share"][p]["edge"]
        reading["rule_paste"] = p
        reading["rule"] = ("the offset carries it: per-channel offsets, shared width" if g < BIG_GAIN
                           else "per-channel widths, shared offset" if share is not None
                           and share >= 0.7 else "per-channel widths and offsets")
    elif "xs_line" in classes:                              # per-channel widths (channels row)
        p = pastes[-1]
        reading["rule_paste"] = p
        reading["rule"] = ("design per-channel widths" if gains[p]["xs_line"]["edge"] >= BIG_GAIN
                           else "no per-channel widths; next focus the gaps")
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    stem = f"xs_oracle_{args.tag}"
    (out_dir["eval"] / f"{stem}_eval.json").write_text(json.dumps({
        "environment": environment_, "model": es.MODEL, "K": K, "window_px": size,
        "oversample": cl.OVERSAMPLE, "families": args.families, "band": args.band,
        "band_half_width_px": cl.ROBUST_HALF_WIDTH_PX, "results": results, "skirts": skirts,
        "reading": reading}, indent=2))
    lines = [f"# Cross-section FLIP oracle '{args.tag}' inside {es.MODEL[1]} ({args.run})\n",
             (f"Each family fitted to the exact test PSFs' wedges (r >= {cl.ANNULUS_PX:g} px, "
              f"{cl.OVERSAMPLE}x oversampled; *_grey*: one shape for R, G, B, otherwise one per "
              "channel). *wedge*: pasted over every pixel at r >= "
              f"{cl.ANNULUS_PX:g} px (the model's glow overwritten there); *band*: pasted only "
              f"within +-{cl.ROBUST_HALF_WIDTH_PX:g} px of the rays, the model's output (its glow) "
              f"kept between them. Median FLIP over the 35 windows ({size} px). Control (identity "
              f"= exact wedges to 1e-3): **{control}**.\n"),
             f"| | paste | FLIP centre | FLIP mid | FLIP edge | gain over {base} c | m | e |",
             "|---|---|---|---|---|---|---|---|"]
    for n in ("model", "exact wedges", "identity wedges"):
        lines.append(f"| {n} | | " + " | ".join(f"{flip(n, b):.4f}" for b in bins) + " | | | |")
    for p in pastes:
        for v in args.families:
            g = gains[p].get(v)
            lines.append(f"| {v} | {p} | " + " | ".join(f"{flip(name(v, p), b):.4f}" for b in bins)
                         + " | " + (" | ".join(f"{g[b]:+.4f}" for b in bins) if g else " | ")
                         + " |")
    if "offset_share" in reading:
        lines += ["", f"Share of xs_line's gain the offset alone ({COFFSET}) keeps (centre / mid / "
                  "edge): " + "; ".join(f"{p} " + " / ".join("n/a" if k is None else f"{k:.0%}"
                                                              for k in reading["offset_share"][p].values())
                                         for p in pastes) + "."]
    if "wide_gain" in reading:
        lines += ["", ("Offset bound +-4 (xs_line_coffset_wide over xs_line_wide_grey; centre / mid "
                       "/ edge): " + "; ".join(
                           f"{p} {' / '.join(f'{v:+.4f}' for v in reading['wide_gain'][p].values())}"
                           f" (minus bounded: "
                           f"{' / '.join(f'{v:+.4f}' for v in reading['wide_minus_bounded'][p].values())})"
                           for p in pastes) + "."),
                  "", (f"**Bound rule** ({reading['rule_paste']} paste, edge; 5 delta_coma): "
                       f"**{reading['bound_rule']}**.")]
    if "width_share" in reading:
        lines += ["", f"Share of xs_line's gain the width alone ({CWIDTH}) keeps (centre / mid / "
                  "edge): " + "; ".join(f"{p} " + " / ".join("n/a" if k is None else f"{k:.0%}"
                                                              for k in reading["width_share"][p].values())
                                         for p in pastes) + "."]
    if "cap_kept" in reading:
        lines += ["", "Share of the free skirt's gain the capped skirt keeps (centre / mid / edge): "
                  + "; ".join(f"{p} " + " / ".join("n/a" if k is None else f"{k:.0%}"
                                                     for k in reading["cap_kept"][p].values())
                              for p in pastes) + "."]
    if "rule" in reading:
        lines += ["", (f"**Rule** ({reading['rule_paste']} paste, edge; {BIG_GAIN:.4f} = 10 "
                       f"delta_coma): **{reading['rule']}**.")]
    if skirts:
        lines += ["", "Fitted skirts at r = 16 px (medians, centre / mid / edge): "
                  + "; ".join(f"{v} w " + " / ".join(f"{s[b]['w']:.3f}" for b in bins)
                              + ", width " + " / ".join(f"{s[b]['width_px']:.2f}" for b in bins)
                              + " px, core sigma " + " / ".join(f"{s[b]['core_sigma_px']:.3f}" for b in bins)
                              for v, s in skirts.items()) + "."]
    lines += ["", f"Design and predictions: decision log 2026-12-06 ({TAG_ROWS.get(args.tag, args.tag)})."]
    report = "\n".join(lines) + "\n"
    (out_dir["report"] / f"{stem}.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--families", nargs="+", default=list(VARIANTS),
                    choices=sorted(set(VARIANTS) | set(WINGS) | {CWIDTH} | set(CHANNEL_OFFSET)),
                    help="the families to fit (default: the 2026-12-05 oracle's)")
    ap.add_argument("--band", action="store_true",
                    help="also paste each fit into the +-3 px ray band only, the model kept between")
    ap.add_argument("--tag", default="",
                    help="writes xs_oracle_<tag>.* (required unless the default families)")
    args = ap.parse_args()
    default = args.families == list(VARIANTS) and not args.band and not args.tag
    assert default or args.tag, "--families / --band need --tag (the 2026-12-05 outputs stay)"
    assert default or "xs_line_grey" in args.families, "a tagged run's base is xs_line_grey"
    import slangpy as spy  # the pool's workers need neither
    from train_levels import environment

    split, bank, shape = tp.load_bank(args.run)
    K = bank["psf"].shape[1]
    _, _, gap = tp.strongest_baselines(args.run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    img, ref, pos = tp.eval_frames(args.run, split, bank, shape)["test"]
    ref = ref.astype(np.float32)
    points = [(int(x), int(y), img[int(y), int(x)].astype(np.float64)) for x, y in pos]
    fine_path = ROOT / psf_bank_path(args.run, cl.OVERSAMPLE)
    assert fine_path.exists(), f"{fine_path} missing: run psf_bank.py --oversample {cl.OVERSAMPLE} --only test"
    with np.load(fine_path) as z:
        fine_test = z["split"] == "test"
        assert [tuple(int(v) for v in p) for p in z["pos_px"][fine_test]] == [
            tuple(int(v) for v in p) for p in pos], "the oversampled bank's test sources differ"
        fines = z["psf"][fine_test]

    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    out = es.model_output(module, args.run, img, ref)
    mask = far_mask(K)
    band = cl.coma_masks(K, cl.ROBUST_HALF_WIDTH_PX)["rays"] & mask

    results, widths, skirts = {}, {}, {}

    def score(name, frame):
        results[name] = tp.summarize(tp.window_records(frame, ref, pos, size, ppd))
        s = results[name]
        print(f"{name:>18s}: {s['centre']['flip']:.4f} / {s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}",
              flush=True)

    score("model", out)
    score("exact wedges", es.paste(out, ref, pos, mask, K))
    identity, _ = splat(img.shape, points, [cl.bin_fine(f.astype(np.float64), cl.OVERSAMPLE) for f in fines])
    score("identity wedges", es.paste(out, identity, pos, mask, K))
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        for variant in args.families:
            done = list(pool.map(wedge_kernel, [(f, variant) for f in fines]))
            frame, _ = splat(img.shape, points, [k for k, _ in done])
            score(variant, es.paste(out, frame, pos, mask, K))
            if args.band:
                score(f"{variant} band", es.paste(out, frame, pos, band, K))
            records = tp.window_records(out, ref, pos, size, ppd)
            if variant in ("xs_line", "xs_line_grey"):
                widths[variant] = line_widths([p for _, p in done], records)
            if args.tag and "skirt" in variant:
                skirts[variant] = skirt_summary(variant, [p for _, p in done], records)
            print(f"   ({time.perf_counter() - t0:.0f} s)", flush=True)

    if args.tag:
        wings_report(args, results, skirts, environment(device), K, size)
        return

    def flip(n, b):
        return results[n][b]["flip"]
    bins = cl.BINS
    control = all(abs(flip("identity wedges", b) - flip("exact wedges", b)) <= 1e-3 for b in bins)
    best = min(CLASSES, key=lambda v: flip(v, "centre") + flip(v, "edge"))
    reading = {
        "control": control,
        "fit_gap": {b: flip("model", b) - flip("xs_line", b) for b in bins},
        "best": best,
        "best_over_line": {b: flip("xs_line", b) - flip(best, b) for b in bins},
        "best_over_floor": {b: flip(best, b) - flip("xs_exact", b) for b in bins},
        "grey_cost": {b: flip("xs_line_grey", b) - flip("xs_line", b) for b in bins},
        "gains_over_line": {v: {b: flip("xs_line", b) - flip(v, b) for b in bins} for v in CLASSES},
    }
    reading["build_family"] = bool(control and reading["best_over_line"]["edge"] >= BIG_GAIN)
    reading["fix_parameters"] = bool(control and reading["fit_gap"]["edge"] >= BIG_GAIN)

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / "xs_oracle_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size,
        "oversample": cl.OVERSAMPLE, "results": results, "line_widths": widths, "reading": reading},
        indent=2))
    order = ["model", "exact wedges", "xs_exact"] + sorted(CLASSES, key=lambda v: flip(v, "edge"))
    rows = "\n".join(f"| {'**' + n + '**' if n == best else n} | "
                     + " | ".join(f"{flip(n, b):.4f}" for b in bins)
                     + (" | " + " | ".join(f"{flip('xs_line', b) - flip(n, b):+.4f}" for b in bins)
                        if n in CLASSES else " | | | ") + " |" for n in order)
    report = (f"# Ray cross-section oracle inside {es.MODEL[1]} ({args.run})\n\n"
              f"Each family fitted to the exact test PSFs' wedges (r >= {cl.ANNULUS_PX:g} px, "
              f"{cl.OVERSAMPLE}x oversampled) and pasted into the model's output there; median FLIP "
              f"over the 35 windows ({size} px). Control (the oversampled bank binned = the exact "
              f"reference, to 1e-3): **{control}**.\n\n"
              "| | FLIP centre | FLIP mid | FLIP edge | gain over xs_line c | m | e |\n"
              "|---|---|---|---|---|---|---|\n" + rows + "\n\n"
              "Line sigma at 16 px (medians per bin, centre / mid / edge): "
              + "; ".join(f"{v} " + " / ".join(f"{w[b]['sigma_px']:.3f}" for b in bins)
                          for v, w in widths.items())
              + f".\n\nReading: {json.dumps(reading)}\n\n"
              "Design and predictions: decision log 2026-12-05 (cross-section oracle row).\n")
    (out_dir["report"] / "xs_oracle.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
