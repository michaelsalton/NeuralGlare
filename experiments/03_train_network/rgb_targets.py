"""A splat line per colour channel, stage 0 (decision log 2026-12-06, splat line per colour channel
design row): the lens's line fitted per channel to every training PSF's rays on the pixels (s = 1,
as line_oracle.pixel_lines does for the grey line, the --prefit-lines targets), against the grey
line. Reports the channels' spread (offset B - R, width ratio B / R at R_REPORT px, per H bin),
the mean |log| error of grey vs per-channel lines, and the gate: on the edge training PSFs the
per-channel lines must lower the error by >= GATE_DROP against grey (pixel fits must resolve the
lateral colour the 5x oracle saw). Saves the per-channel lines in the splat's form
(line_oracle.splat_form: (a, b, a', b') per channel) as stage 2's pre-fit targets. Training PSFs
only; the test PSFs stay unseen until stage 4.

    uv run python experiments/03_train_network/rgb_targets.py --run default

Writes outputs/03_train_network/<run>/ray_splat/{eval,report}/rgb_targets.*
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
sys.path.insert(0, str(ROOT / "experiments" / "01_gap_study"))
import ceiling as cl  # puts 02_slang_plumbing on sys.path
import line_oracle as lo
import train_points as tp
import xs_oracle as xo
from evaluate_gap import BINS

STUDY = "ray_splat"
GREY, PER_CHANNEL = "xs_line_grey", "xs_line"
R_REPORT = (16.0, 48.0)                     # px along the ray
GATE_BIN = "edge"
GATE_DROP = 0.10                            # per-channel error >= 10 % below grey


def fit_psf(psf):
    """A pixel PSF (K, K, 3) -> per ray the grey line (RAYS, 4), the per-channel lines
    (RAYS, 3, 4), both as ceiling.cross_profile's (mu, slope, ln sigma, slope) at XS_R0_PX, and
    the mean |log| error of each (RAYS, 2), s = 1. A process-pool job."""
    psf = psf.astype(np.float64)
    geo = cl.xs_geometry(psf.shape[0], 1)
    eps = cl.XS_FIT_EPS
    grey, rgb, err = [], [], []
    for k in range(cl.SPIKES):
        sel = geo["far"] & (geo["ray"] == k)
        d, r = geo["d"][sel], geo["r"][sel]
        ts_ = [psf[..., c][sel] for c in range(3)]
        recon, p = xo.fit_shared(ts_, d, r, GREY, 1)
        e_grey = np.mean([np.abs(np.log(a + eps) - np.log(t + eps)).mean() for a, t in zip(recon, ts_)])
        lines, e = [], []
        for t in ts_:
            (a,), q = xo.fit_shared([t], d, r, PER_CHANNEL, 1)
            lines.append(q)
            e.append(np.abs(np.log(a + eps) - np.log(t + eps)).mean())
        grey.append(p)
        rgb.append(lines)
        err.append([e_grey, np.mean(e)])
    return np.array(grey), np.array(rgb), np.array(err)


def at_r(p, r):
    """(..., 4) line parameters -> (mu, sigma) at radius r."""
    x = np.log(r / cl.XS_R0_PX)
    return p[..., 0] + p[..., 1] * x, np.exp(p[..., 2] + p[..., 3] * x)


def summarise(grey, rgb, err, H):
    """Per H bin: the channels' spread at R_REPORT, G against grey, and the errors."""
    out = {}
    for name, lo_, hi in [("all", 0.0, 1.01), *BINS]:
        sel = (H >= lo_) & (H < hi)
        rows = {}
        for r in R_REPORT:
            mu, sigma = at_r(rgb[sel], r)                       # (src, RAYS, 3)
            mu_g, sigma_g = at_r(grey[sel], r)                  # (src, RAYS)
            rows[f"{r:g}"] = {
                "offset_b_minus_r": float(np.median(mu[..., 2] - mu[..., 0])),
                "abs_offset_b_minus_r": float(np.median(np.abs(mu[..., 2] - mu[..., 0]))),
                "width_b_over_r": float(np.median(sigma[..., 2] / sigma[..., 0])),
                "sigma_rgb": [float(np.median(sigma[..., c])) for c in range(3)],
                "sigma_grey": float(np.median(sigma_g)),
                "abs_offset_g_minus_grey": float(np.median(np.abs(mu[..., 1] - mu_g)))}
        e = err[sel]
        out[name] = {"sources": int(sel.sum()), "by_r": rows,
                     "err_grey": float(np.median(e[..., 0])),
                     "err_rgb": float(np.median(e[..., 1])),
                     "drop": float(1 - np.median(e[..., 1]) / np.median(e[..., 0]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    _, bank, _ = tp.load_bank(args.run)
    train = bank["split"] == "train"
    H = bank["field_height"][train]
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(fit_psf, bank["psf"][train]))
    grey = np.stack([r[0] for r in res])                    # (sources, RAYS, 4)
    rgb = np.stack([r[1] for r in res])                     # (sources, RAYS, 3, 4)
    err = np.stack([r[2] for r in res])                     # (sources, RAYS, 2)
    print(f"fitted {len(grey)} training PSFs ({time.perf_counter() - t0:.0f} s)", flush=True)
    targets = np.stack([[[lo.splat_form(rgb[i, k, c]) for c in range(3)]
                         for k in range(cl.SPIKES)] for i in range(len(rgb))])   # (src, RAYS, 3, 4)
    targets_grey = np.stack([[lo.splat_form(grey[i, k]) for k in range(cl.SPIKES)]
                             for i in range(len(grey))])                         # (src, RAYS, 4)

    summary = summarise(grey, rgb, err, H)
    drop = summary[GATE_BIN]["drop"]
    gate = {"bin": GATE_BIN, "min_drop": GATE_DROP, "drop": drop, "passed": bool(drop >= GATE_DROP)}

    out = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    np.savez(out["eval"] / "rgb_targets.npz", targets=targets, targets_grey=targets_grey,
             params_rgb=rgb, params_grey=grey, err=err, field_height=H,
             pos_px=bank["pos_px"][train])
    record = {"environment": {"numpy": np.__version__, "scipy": scipy.__version__,
                              "python": platform.python_version()},
              "layout": ("params: ceiling.cross_profile (mu, slope, ln sigma, slope) at 16 px; "
                         "targets: line_oracle.splat_form (a, b, a', b') per channel R, G, B"),
              "summary": summary, "gate": gate}
    (out["eval"] / "rgb_targets_eval.json").write_text(json.dumps(record, indent=2))

    lines = [f"# Splat line per colour channel, stage 0: {len(grey)} training PSFs ({args.run})\n",
             (f"Lines fitted on the pixels (s = 1), r >= {cl.ANNULUS_PX:g} px: one grey line per ray "
              f"({GREY}) and one per channel ({PER_CHANNEL}). Medians over sources and rays.\n"),
             ("| bin | r (px) | offset B - R | abs(B - R) | width B / R | sigma R / G / B | "
              "sigma grey | abs(G - grey) offset |"),
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        for r, v in s["by_r"].items():
            lines.append(f"| {name} | {r} | {v['offset_b_minus_r']:+.3f} | "
                         f"{v['abs_offset_b_minus_r']:.3f} | {v['width_b_over_r']:.3f} | "
                         + " / ".join(f"{x:.3f}" for x in v["sigma_rgb"])
                         + f" | {v['sigma_grey']:.3f} | {v['abs_offset_g_minus_grey']:.3f} |")
    lines += ["", "| bin | sources | mean abs log error: grey / per channel | drop |",
              "|---|---|---|---|"]
    lines += [f"| {n} | {s['sources']} | {s['err_grey']:.4f} / {s['err_rgb']:.4f} | "
              f"{s['drop']:.1%} |" for n, s in summary.items()]
    lines += ["", (f"**Gate** (per-channel error >= {GATE_DROP:.0%} below grey, {GATE_BIN} bin): "
                   f"{drop:.1%}, **{'passed' if gate['passed'] else 'FAILED'}**."), "",
              "Design and predictions: decision log 2026-12-06 (splat line per colour channel row)."]
    (out["report"] / "rgb_targets.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
