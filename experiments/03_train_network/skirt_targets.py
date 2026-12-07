"""Ray wings, stage 0 (decision log 2026-12-06, ray wings design row): the lens's line + skirt
fitted to every training PSF's rays, grey, on the pixels (s = 1, as line_oracle.pixel_lines, the
--prefit-lines targets). Reports the skirt's weight, offset and width against r and H, the fit's
|log| error against the single line (xs_line_grey), and per family:

    xs_line_skirt       (default) line + Gaussian skirt with its own offset (ceiling.cross_profile).
                        The two components are ordered by width at each r; how often the fit's
                        order swaps along a ray. Gate: the median skirt width at r <= GATE_R_MAX
                        must be <= GATE_SIGMA_PX (6 sigma inside the splat's 8 px cut).
    xs_line_cskirt8     line + Lorentzian skirt sharing the line's offset, cut to |d| < CUT_PX (the
                        splat's SPLAT_HALF_WIDTH) and renormalised inside the cut, so the skirt's
                        light stays in the line's quad. Reports the share an uncut Lorentzian would
                        put past the cut.
    xs_line_skirt_cap   line + Gaussian skirt sharing the line's offset, its width bounded,
                        sigma_s = SIGMA_CAP_PX sigmoid(z): how much of the skirt's gain a Gaussian
                        keeps when it can't widen into the gaps. Reports the share at the cap.

Both bounded families follow the stage 0 result row (2026-12-06): the Gaussian skirt fitted
freely widens with r (4.5 px at 48 px) and its own offset is not needed (<= 0.07 px). Training
PSFs only; the test PSFs stay unseen until stage 4.

    uv run python experiments/03_train_network/skirt_targets.py --run default
    uv run python experiments/03_train_network/skirt_targets.py --family xs_line_cskirt8
    uv run python experiments/03_train_network/skirt_targets.py --family xs_line_skirt_cap

Writes outputs/03_train_network/<run>/ray_splat/{eval,report}/skirt_targets[_<family>].*
(no suffix for the default family)
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import scipy

from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
sys.path.insert(0, str(ROOT / "experiments" / "01_gap_study"))
import ceiling as cl  # puts 02_slang_plumbing on sys.path
import train_points as tp
import xs_oracle as xo
from evaluate_gap import BINS

STUDY = "ray_splat"
FAMILIES = {
    "xs_line_skirt": "line + Gaussian skirt, own offset",
    "xs_line_cskirt8": "line + Lorentzian skirt, shared offset, cut at |d| < 8 px and renormalised",
    "xs_line_skirt_cap": "line + Gaussian skirt, shared offset, width < 1.3 px",
}
DEFAULT = "xs_line_skirt"
SINGLE = "xs_line_grey"                     # the splat's form today, for the error comparison
R_REPORT = (9.0, 16.0, 32.0, 48.0, 63.0)    # px along the ray
GATE_R_MAX = 48.0
GATE_SIGMA_PX = 1.3                         # 6 x 1.3 ~ 8 px: glare.slang SPLAT_HALF_WIDTH
AT_CAP = 0.95                               # a fit within 5 % of the cap counts as at the cap
# The families themselves (bounds, profiles, CUT_PX, SIGMA_CAP_PX) live in xs_oracle.py, which
# the ray wings FLIP oracle fits too: one definition for both
assert xo.SIGMA_CAP_PX == GATE_SIGMA_PX, "the capped skirt's bound is the gate's width"


def fit_psf(psf, family):
    """A pixel PSF (K, K, 3) -> per ray its family's parameters and the mean |log| error of
    SINGLE's and the family's fits (RAYS, 2), grey, s = 1. A process-pool job."""
    psf = psf.astype(np.float64)
    geo = cl.xs_geometry(psf.shape[0], 1)
    eps = cl.XS_FIT_EPS
    params, err = [], []
    for k in range(cl.SPIKES):
        sel = geo["far"] & (geo["ray"] == k)
        ts_ = [psf[..., c][sel] for c in range(3)]
        e = []
        for fam in (SINGLE, family):
            recon, p = xo.fit_shared(ts_, geo["d"][sel], geo["r"][sel], fam, 1)
            e.append(np.mean([np.abs(np.log(rc + eps) - np.log(t + eps)).mean()
                              for rc, t in zip(recon, ts_)]))
        params.append(p)
        err.append(e)
    return np.stack(params), np.array(err)


def at_r(p, r, family):
    """A family's parameters (..., P) -> core and skirt at radius r. xs_line_skirt: its two
    Gaussians ordered by width (the narrower is the core; the fit doesn't order them), `order`
    where the fit had them the other way. Shared-offset families: the skirt is the second term,
    `order` where it is narrower than the core. w is the skirt's share of the ray's light."""
    x = np.log(r / cl.XS_R0_PX)

    def lin(i):
        return p[..., i] + p[..., i + 1] * x
    mu, sigma, W = lin(0), np.exp(lin(2)), np.exp(lin(4))
    w = W / (1 + W)
    if family in xo.SHARED_SKIRT:
        width = xo.skirt_width(p, x, family)
        return {"w": w, "sigma": sigma, "sigma_s": width, "mu": mu, "mu_s": mu,
                "order": width < sigma}
    mu2, s2 = lin(6), np.exp(lin(8))
    swap = s2 < sigma
    return {"w": np.where(swap, 1 - w, w), "sigma": np.minimum(sigma, s2),
            "sigma_s": np.maximum(sigma, s2), "mu": np.where(swap, mu2, mu),
            "mu_s": np.where(swap, mu, mu2), "order": swap}


def summarise(params, err, H, family):
    """Medians per H bin (evaluate_gap.BINS) and r; the order flips along each ray; the errors;
    the family's own check (cskirt8: an uncut Lorentzian's share past the cut; cap: the share of
    widths at the cap)."""
    out = {}
    for name, lo, hi in [("all", 0.0, 1.01), *BINS]:
        sel = (H >= lo) & (H < hi)
        p, e = params[sel], err[sel]
        rows = {}
        for r in R_REPORT:
            c = at_r(p, r, family)
            row = {"w": float(np.median(c["w"])), "sigma": float(np.median(c["sigma"])),
                   "sigma_s": float(np.median(c["sigma_s"])),
                   "sigma_s_p95": float(np.percentile(c["sigma_s"], 95)),
                   "mu_s_minus_mu": float(np.median(c["mu_s"] - c["mu"])),
                   "order": float(c["order"].mean())}
            if family == "xs_line_cskirt8":
                row["past_cut_uncut"] = float(np.median(
                    1 - 2 / np.pi * np.arctan(xo.CUT_PX / c["sigma_s"])))
            if family == "xs_line_skirt_cap":
                row["at_cap"] = float((c["sigma_s"] > AT_CAP * xo.SIGMA_CAP_PX).mean())
            rows[f"{r:g}"] = row
        order = np.stack([at_r(p, r, family)["order"] for r in R_REPORT])   # (R, sources, rays)
        out[name] = {"sources": int(sel.sum()), "by_r": rows,
                     "order_flips_along_ray": float((order.any(0) & ~order.all(0)).mean()),
                     "err_single": float(np.median(e[..., 0])),
                     "err_skirt": float(np.median(e[..., 1]))}
    return out


def report(family, n, summary, gate, run):
    """The markdown report's lines."""
    width = "gamma" if family == "xs_line_cskirt8" else "sigma"
    order = ("fit's order swapped" if family == DEFAULT else "skirt narrower than core")
    extra = {"xs_line_cskirt8": " | uncut share past 8 px", "xs_line_skirt_cap": " | at cap"}
    head = extra.get(family, "")
    lines = [f"# Ray wings, stage 0: {FAMILIES[family]} on {n} training PSFs ({run})\n",
             (f"Family `{family}`. Grey fits on the pixels (s = 1), r >= {cl.ANNULUS_PX:g} px. "
              "w: the skirt's share of the ray's light.\n"),
             (f"| bin | r (px) | w | core sigma | skirt {width} (median / p95) | mu_s - mu | "
              f"{order}{head} |"),
             "|---|---|---|---|---|---|---|" + ("---|" if head else "")]
    for name, s in summary.items():
        for r, v in s["by_r"].items():
            tail = ""
            if "past_cut_uncut" in v:
                tail = f" | {v['past_cut_uncut']:.1%}"
            elif "at_cap" in v:
                tail = f" | {v['at_cap']:.0%}"
            lines.append(f"| {name} | {r} | {v['w']:.3f} | {v['sigma']:.3f} | "
                         f"{v['sigma_s']:.3f} / {v['sigma_s_p95']:.3f} | "
                         f"{v['mu_s_minus_mu']:+.3f} | {v['order']:.0%}{tail} |")
    lines += ["", (f"| bin | sources | {order}: flips along a ray | mean abs log error: line / "
                   "line + skirt |"), "|---|---|---|---|"]
    lines += [f"| {n_} | {s['sources']} | {s['order_flips_along_ray']:.0%} | "
              f"{s['err_single']:.3f} / {s['err_skirt']:.3f} |" for n_, s in summary.items()]
    if gate is not None:
        lines += ["", (f"**Gate** (median skirt sigma at r <= {GATE_R_MAX:g} px <= "
                       f"{GATE_SIGMA_PX} px): {gate['median_sigma_s']:.3f} px, "
                       f"**{'passed' if gate['passed'] else 'FAILED'}**.")]
    lines += ["", ("Design and predictions: decision log 2026-12-06 (ray wings design row; "
                   "bounded families: the stage 0 result row).")]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--family", choices=sorted(FAMILIES), default=DEFAULT)
    args = ap.parse_args()
    _, bank, _ = tp.load_bank(args.run)
    train = bank["split"] == "train"
    H = bank["field_height"][train]
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(partial(fit_psf, family=args.family), bank["psf"][train]))
    params = np.stack([r[0] for r in res])                  # (sources, RAYS, P)
    err = np.stack([r[1] for r in res])                     # (sources, RAYS, 2)
    print(f"fitted {len(params)} training PSFs, {args.family} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)

    summary = summarise(params, err, H, args.family)
    gate = None
    if args.family == DEFAULT:                              # the bounded families can't fail it
        gate_r = [f"{r:g}" for r in R_REPORT if r <= GATE_R_MAX]
        sigma = max(summary["all"]["by_r"][r]["sigma_s"] for r in gate_r)
        gate = {"r_max": GATE_R_MAX, "sigma_max": GATE_SIGMA_PX, "median_sigma_s": sigma,
                "passed": bool(sigma <= GATE_SIGMA_PX)}

    suffix = "" if args.family == DEFAULT else f"_{args.family}"
    out = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    np.savez(out["eval"] / f"skirt_targets{suffix}.npz", params=params, err=err, field_height=H,
             pos_px=bank["pos_px"][train])
    record = {"environment": {"numpy": np.__version__, "scipy": scipy.__version__,
                              "python": platform.python_version()},
              "family": args.family, "description": FAMILIES[args.family],
              "layout": ("ceiling.cross_profile: line (mu, ln sigma), skirt (ln W, mu_s, "
                         "ln sigma_s), each [at 16 px, slope]" if args.family == DEFAULT else
                         "line (mu, ln sigma), skirt (ln W, z), each [at 16 px, slope]; z = ln "
                         "gamma (cskirt8) or logit(sigma_s / SIGMA_CAP_PX) (cap)"),
              "cut_px": xo.CUT_PX, "sigma_cap_px": xo.SIGMA_CAP_PX, "summary": summary, "gate": gate}
    (out["eval"] / f"skirt_targets{suffix}_eval.json").write_text(json.dumps(record, indent=2))
    lines = report(args.family, len(params), summary, gate, args.run)
    (out["report"] / f"skirt_targets{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
