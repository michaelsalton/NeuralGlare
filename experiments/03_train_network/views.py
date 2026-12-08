"""Figures of one Phase 2 study: how its runs look next to the exact lens, around point sources
at the centre, mid-field and the corner of the frame.

Every model comes from the crops train_points.py saves with each run (eval/*_views.npz: output
around the VIEW_H sources and each level's blend map, both from the Slang model), so no figure
re-runs an architecture that slang/ no longer holds. The reference and Phase 0's strongest
tuned baselines (FFT with the centre PSF, fitted pyramid bloom; train_points.strongest_baselines)
are rendered here on the same point-grid frame.

    uv run python experiments/03_train_network/views.py --study radial_input
    uv run python experiments/03_train_network/views.py --study efficiency

Writes outputs/03_train_network/<run>/<study>/report/views/:
    1_look.png            tonemapped, as a viewer would see it
    2_log_luminance.png   7 decades of luminance: core, halo, spikes
    3_error_ratio.png     log10((out + eps) / (ref + eps)), as the loss sees it
    4_radial_profile.png  mean luminance in rings around the source
    5_loss_curves.png     training and validation loss per run
    6_blend_maps.png      each level's learned blend t over the screen
    7_light_per_path.png  the output split by the image its light enters from (input, mips)
    9_glow.png            radial glow runs (train_glow.py): around sources where the glow is on,
                          the reference, the frozen base, the output, the glow's own light and
                          where the glow brought the output closer to the reference
    10_glow_vs_H.png      the glow's learned share, theta and outward / inward per test source
    11_splat_along.png    ray splat runs (train_splat.py --views): the splat's along-ray weight
                          W(d) per ray family, stepped, S2, trained and the lens's own profile
    12_core_split_vs_H.png the full-resolution level's core shoulder against field height:
                          tent / (tent + binomial) per channel, from figure 8's maps binned by H,
                          with the lens-best split of the core width oracle (decision log
                          2026-12-06, core split measurement row)

Efficiency studies (EFFICIENCY; docs/todo/26-11-23_Efficiency-Improvment.md) compare one trained
model's engine variants, not architectures: their runs share weights, so figures 5-8 would
repeat one model and aren't drawn. They add Unity's own output as a column (the parity run's
points_test frame, unity_parity.py export --points, then Run Parity: what the GPU renders, with
hardware filtering) and draw
    3b_change_vs_unoptimised.png  each variant against the study's first run, on a scale that
                                  resolves it
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from neuralglare.eval import metrics as m
from neuralglare.io import display, luminance, read_hdr
from neuralglare.paths import REFS, RUNS, psf_path, run_dir
from neuralglare.reference.convolve import PSFSet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "01_gap_study"))
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
from evaluate_gap import load_baselines
from train_points import EPS, EXPERIMENT, VIEW_PX, view_crop

# Per study, the runs it compares: (study folder, run tag, label). The first is the reference
# point of the study (the current best when it ran); add an entry for every new ablation. A tag
# is appended to "train_points" unless it names its script's files itself ("train_glow...").
STUDY_RUNS = {
    "radial_input": [
        ("baseline", "_lerp_abs_fitted_lr0.0001", "Step 1 baseline: MLP(uv)"),
        ("radial_input", "_lerp_h_abs_fitted_lr0.0001", "Radial input: MLP(H)"),
    ],
    "coma": [
        ("baseline", "_lerp_abs_fitted_lr0.0001", "Step 1 baseline: MLP(uv)"),
        ("coma", "_offsets_abs_fitted_lr0.0001", "Field-aligned offsets"),
    ],
    "spikes": [
        ("coma", "_offsets_abs_fitted_lr0.0001", "Field-aligned offsets"),
        ("spikes", "_spikes_abs_fitted_lr0.0001", "Spikes"),
    ],
    "spikes_full": [
        ("spikes", "_spikes_abs_fitted_lr0.0001", "Spikes (mip 0)"),
        ("spikes_full", "_spikes_full_abs_fitted_lr0.0001", "Spikes (full resolution)"),
    ],
    "per_channel": [
        ("spikes_full", "_spikes_full_abs_fitted_lr0.0001", "Spikes (full resolution)"),
        ("per_channel", "_per_channel_abs_fitted_lr0.0001", "Per-channel weights"),
    ],
    "mip_levels": [
        ("per_channel", "_per_channel_abs_fitted_lr0.0001", "6 mips (per-channel)"),
        ("mip_levels", "_per_channel_abs_fitted_lr0.0001_mips2", "2 mips"),
        ("mip_levels", "_per_channel_abs_fitted_lr0.0001_mips1", "1 mip"),
        ("mip_levels", "_per_channel_abs_fitted_lr0.0001_mips0", "0 mips"),
    ],
    "tent_upsample": [                  # decision log 2026-11-12: bilinear 2 mips vs the tent
        ("mip_levels", "_per_channel_abs_fitted_lr0.0001_mips2", "2 mips, bilinear"),
        ("tent_upsample", "_per_channel_abs_fitted_lr0.0001_mips2", "2 mips, tent"),
        ("tent_upsample", "_per_channel_abs_fitted_lr0.0001_tlow0.05_mips2", "2 mips, tent, t_low 0.05"),
        ("tent_upsample", "_per_channel_abs_fitted_lr0.0001_mips1", "1 mip, tent"),
        ("tent_upsample", "_per_channel_abs_fitted_lr0.0001_mips0", "0 mips, tent"),
        ("tent_upsample", "_per_channel_abs_fitted_lr0.001_mips1", "1 mip, tent, lr 1e-3"),
    ],
    "shoulder_tap": [                   # decision log 2026-11-13: the fifth tap, own-mip tent
        ("tent_upsample", "_per_channel_abs_fitted_lr0.001_mips1", "4 taps (1 mip, tent, lr 1e-3)"),
        ("shoulder_tap", "_shoulder_abs_fitted_lr0.001_mips1", "5 taps, tent share 0.85"),
        ("shoulder_tap", "_shoulder_abs_fitted_lr0.001_tshare0.01_mips1", "5 taps, tent share 0.01"),
    ],
    "core_loss": [                      # decision log 2026-11-16: the core (encircled-energy) loss
        ("shoulder_tap", "_shoulder_abs_fitted_lr0.001_mips1", "5 taps, log loss (shoulder_tap)"),
        ("core_loss", "_shoulder_abs_fitted_lr0.001_ee0.02_mips1", "5 taps, + 0.02 x core loss"),
        ("core_loss", "_shoulder_abs_fitted_lr0.001_ee0.2_mips1", "5 taps, + 0.2 x core loss"),
    ],
    "wide_core": [                      # decision log 2026-11-16: the sixth tap, own-mip binomial
        ("core_loss", "_shoulder_abs_fitted_lr0.001_ee0.02_mips1", "5 taps, + 0.02 x core loss"),
        ("wide_core", "_wide_abs_fitted_lr0.001_ee0.02_mips1", "6 taps, binomial share 0.15"),
        ("wide_core", "_wide_abs_fitted_lr0.001_wshare0.01_ee0.02_mips1", "6 taps, binomial share 0.01"),
    ],
    "ray_cross": [                      # decision log 2026-11-19: the per-ray cross filter
        ("wide_core", "_wide_abs_fitted_lr0.001_ee0.02_mips1", "6 taps (wide_core)"),
        ("ray_cross", "_cross_abs_fitted_lr0.001_ee0.02_mips1", "+ per-ray cross filter"),
    ],
    "ray_bright": [                     # decision log 2026-11-19: per-ray brightness
        ("ray_cross", "_cross_abs_fitted_lr0.001_ee0.02_mips1", "cross filter (ray_cross)"),
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "+ per-ray brightness"),
    ],
    "radial_glow": [                    # decision log 2026-12-04: the radial glow, ray_bright frozen
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "ray_bright (frozen base)"),
        ("radial_glow", "train_glow_lr0.001", "+ radial glow"),
    ],
    "ray_splat": [                      # decision log 2026-12-04 / 05: analytic ray splats
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "ray_bright (no splats)"),
        ("ray_splat", "train_splat_lr0.001", "+ splats, stepped profile"),
        ("ray_splat", "train_splat_curve_lr0.001_init", "+ splats, S2 curve (untrained)"),
        ("ray_splat", "train_splat_curve_lr0.001", "+ splats, trained curve"),
    ],
    "glow_on_splat": [                  # decision log 2026-12-05: the glow retrained on the splats
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "ray_bright"),
        ("radial_glow", "train_glow_lr0.001", "ray_bright + glow"),
        ("ray_splat", "train_splat_curve_lr0.001", "splats (current best)"),
        ("radial_glow", "train_glow_onsplat_lr0.001", "splats + glow retrained"),
    ],
    "wide_line": [                      # decision log 2026-12-06: LineMLP 32 hidden, pre-fitted
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "ray_bright"),
        ("radial_glow", "train_glow_onsplat_lr0.001", "LineMLP 8 + glow (previous best)"),
        ("radial_glow", "train_glow_on_train_splat_prefit_w32_lr0.001_lr0.001",
         "LineMLP 32 + glow"),
    ],
    "splat_budget": [                   # decision log 2026-12-07: the splat light budget
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1", "ray_bright"),
        ("radial_glow", "train_glow_on_train_splat_prefit_w32_lr0.001_lr0.001", "LineMLP 32 + glow"),
        ("radial_glow", "train_glow_on_train_splat_prefit_w32_rgb_lr0.001_lr0.001",
         "per-colour lines + glow (previous best)"),
        ("radial_glow", "train_glow_on_train_splat_budget_lr0.001_lr0.001",
         "+ splat light budget + glow (current best)"),
    ],
    "efficiency": [                     # 2026-11-24: ray_bright's engine variants, one set of weights
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1",
         "Unoptimised: fp32 rays, four-load bilinear, per-ray passes"),
        ("ray_bright", "_bright_abs_fitted_lr0.001_ee0.02_mips1_rayfp16",
         "Python model of the shipping path: fp16 rays, ray stack"),
    ],
}
# Studies of engine variants of one model (module docstring): the label of Unity's output column.
# It must come from the study's last run's weights (load_unity checks the parity run's weights).
EFFICIENCY = {"efficiency": "Unity output (ships): hardware bilinear, fp16 rays, ray stack"}
PARITY_DIR = ROOT / "outputs" / "02_slang_plumbing" / "unity_parity"   # unity_parity.py PARITY_DIR
CHANGE_SCALE = 1e-2                 # 3b: colour range of the log10 ratio, +-2.3 %
BASELINES = {"fft_centre": "Phase 0: FFT, centre PSF", "pyramid": "Phase 0: pyramid (fitted)"}
EXPOSURE = 0.05                     # 1_look: Reinhard exposure, as the Step 1 views
DECADES = 7                         # 2_log_luminance: range below the reference peak
FLOOR = 1e-6                        # 4_radial_profile: luminance floor of the log axis
HALO = (3, 20)                      # 7_light_per_path: the ring (px) whose gaps between the
                                    # spikes the pyramid's halo shows up in
PATH_TITLES = {"input": "core + rays\n(from the input frame)"}   # 7_light_per_path: a path is
                                    # named by the image it reads; this one holds what the
                                    # pass-through and the spike passes make of it

# Reference palette of the dataviz guide: surface, ink, categorical slots in fixed order
# (blue, orange, aqua, yellow) for the four compared models, diverging blue / grey / orange
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",   # + magenta, green
          "#7a5195", "#8c564b"]   # + purple, brown: tent_upsample plots 8 series (2026-11-13)
DIVERGING = LinearSegmentedColormap.from_list("too_dark_bright", ["#eb6834", "#f0efec", "#2a78d6"])
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
CONSTANT = 1e-3                     # 6_blend_maps: relative range below which a level is flat
OUTSIDE = "#c8c7c1"                 # 3_error_ratio: outside the reference PSF's support

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED,
                     "font.size": 9})


def load_runs(run, study):
    """Per compared run: label, its saved view crops and its eval record."""
    runs = []
    for folder, tag, label in STUDY_RUNS[study]:
        stem = tag if tag.startswith("train_") else f"train_points{tag}"

        def path(stage, suffix, folder=folder, stem=stem):
            return Path(run_dir(EXPERIMENT, run, stage, folder)) / f"{stem}{suffix}"
        runs.append({"label": label, "views": dict(np.load(path("eval", "_views.npz"))),
                     "eval": json.loads(path("eval", "_eval.json").read_text())})
    pos = runs[0]["views"]["pos"]
    assert all(np.array_equal(r["views"]["pos"], pos) for r in runs), "runs saw other sources"
    return runs


def load_unity(tag, pos):
    """Unity's output on the test point grid, cropped like the runs' views: the parity run's
    points_test frame. Checks that it is the point grid views are cropped from, and that Unity ran
    the weights of the study's last run (tag) with the path its layout ships (unity_run.json)."""
    manifest = json.loads((PARITY_DIR / "frames.json").read_text())
    frame = next((f for f in manifest["frames"] if f["name"] == "points_test"), None)
    assert frame, "no points_test frame: unity_parity.py export --points, then Run Parity in Unity"
    weights = Path(manifest["weights"]).stem
    assert weights == f"glare_params{tag}", f"Unity ran {weights}, the study's last run is {tag}"
    w, h = frame["width"], frame["height"]

    def read(name):
        return np.fromfile(PARITY_DIR / f"points_test_{name}.f32", "<f4").reshape(h, w, 4)[..., :3]

    grid = read_hdr(str(ROOT / "data" / "inputs" / "pointgrid.exr"))[..., :3].astype(np.float32)
    assert np.array_equal(read("input"), grid), "points_test isn't pointgrid.exr"
    out = read("unity_spikes")
    info = json.loads((PARITY_DIR / "unity_run.json").read_text())
    return np.stack([view_crop(out, x, y) for x, y in pos]), info


def baseline_crops(run, fit, pos, baselines=BASELINES):
    """Phase 0's strongest tuned baselines (the fit train_points chose; `baselines`: evaluate_gap
    names, BASELINES' by default) and the exact reference, cropped around the view sources
    exactly like the runs' outputs."""
    img = read_hdr(str(ROOT / "data" / "inputs" / "pointgrid.exr"))[..., :3].astype(np.float64)
    ref = read_hdr(str(ROOT / REFS[run] / "pointgrid_ref_exact.exr"))[..., :3]
    ps = PSFSet(psf_path(run))
    fits = run_dir("01_gap_study", run, "fits")
    crops = {"reference": np.stack([view_crop(ref, x, y) for x, y in pos])}
    for b in baselines:
        render, _ = load_baselines(fits, ps, m.fit_suffix(fit[b]))
        out = render[b](img)
        crops[b] = np.stack([view_crop(out, x, y) for x, y in pos])
    return crops, ps.K


def grid(rows, cols, title):
    fig, axes = plt.subplots(rows, cols, figsize=(2.05 * cols + 0.9, 2.15 * rows + 0.6),
                             squeeze=False)
    fig.suptitle(title, fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    return fig, axes


def label_grid(axes, names, hs):
    for ax, name in zip(axes[0], names):
        ax.set_title(textwrap.fill(name, 22, break_on_hyphens=False), fontsize=8)
    for ax, h in zip(axes[:, 0], hs):
        ax.set_ylabel(f"H = {h:.2f}", fontsize=9)


def log_lum(crop):
    return np.log10(np.maximum(luminance(crop), 1e-12))


def fig_look(columns, hs, path):
    fig, axes = grid(len(hs), len(columns), f"What it looks like (Reinhard, exposure {EXPOSURE}), "
                     f"{VIEW_PX} px around a source")
    for c, (_, crops) in enumerate(columns):
        for r in range(len(hs)):
            axes[r, c].imshow(display(crops[r], EXPOSURE), interpolation="nearest")
    label_grid(axes, [n for n, _ in columns], hs)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_log(columns, hs, path):
    vmax = max(log_lum(c).max() for c in columns[0][1])
    fig, axes = grid(len(hs), len(columns), "Log luminance: the whole dynamic range, incl. faint "
                     "halo and spikes")
    for c, (_, crops) in enumerate(columns):
        for r in range(len(hs)):
            im = axes[r, c].imshow(log_lum(crops[r]), cmap="magma", vmin=vmax - DECADES, vmax=vmax,
                                   interpolation="nearest")
    label_grid(axes, [n for n, _ in columns], hs)
    fig.colorbar(im, ax=axes, shrink=0.5, label=f"log10 luminance ({DECADES} decades)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_error(columns, hs, K, path):
    """Column 0 shows the reference; the others the log ratio to it. Grey: outside the
    reference PSF's K x K support, where the reference is 0 by construction."""
    ref = columns[0][1]
    vmax = max(log_lum(c).max() for c in ref)
    yy, xx = np.mgrid[:VIEW_PX, :VIEW_PX] - VIEW_PX // 2
    outside = (np.abs(yy) > K // 2) | (np.abs(xx) > K // 2)
    fig, axes = grid(len(hs), len(columns), f"Error as the loss sees it: log10((out + eps) / "
                     f"(ref + eps)), eps = {EPS:g}.\nGrey frame: outside the reference PSF. Black "
                     f"contour: output below -eps")
    for r in range(len(hs)):
        axes[r, 0].imshow(log_lum(ref[r]), cmap="magma", vmin=vmax - DECADES, vmax=vmax,
                          interpolation="nearest")
        lr = luminance(ref[r])
        for c, (_, crops) in enumerate(columns[1:], start=1):
            ratio = np.log10((luminance(crops[r]) + EPS) / (lr + EPS))
            rgba = DIVERGING(np.clip((ratio + 1) / 2, 0, 1))
            rgba[outside] = matplotlib.colors.to_rgba(OUTSIDE)
            axes[r, c].imshow(rgba, interpolation="nearest")
            negative = (crops[r] < -EPS).any(-1)      # below -eps: log(out + eps) undefined
            if negative.any():
                axes[r, c].contour(negative, levels=[0.5], colors=INK, linewidths=0.8)
    label_grid(axes, [n for n, _ in columns], hs)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-1, 1))
    fig.colorbar(sm, ax=axes, shrink=0.5,
                 label=f"log10 ratio (eps {EPS:g}): blue too bright, orange too dark")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_change(columns, hs, path):
    """Efficiency studies: each variant against the first column (the unoptimised model) as
    log10((out + eps) / (first + eps)), on +-CHANGE_SCALE: fig_error's +-1 decade would show
    nothing. Column 0 shows the first column's log luminance. Under each panel: the largest
    change and where it is, relative to the source."""
    base = columns[0][1]
    vmax = max(log_lum(c).max() for c in base)
    fig, axes = grid(len(hs), len(columns), f"What the speed-ups changed: log10((out + eps) / "
                     f"(unoptimised + eps)), eps = {EPS:g}, colour range +-{CHANGE_SCALE:g}")
    for r in range(len(hs)):
        axes[r, 0].imshow(log_lum(base[r]), cmap="magma", vmin=vmax - DECADES, vmax=vmax,
                          interpolation="nearest")
        lb = luminance(base[r])
        for c, (_, crops) in enumerate(columns[1:], start=1):
            ratio = np.log10((luminance(crops[r]) + EPS) / (lb + EPS))
            axes[r, c].imshow(ratio, cmap=DIVERGING, vmin=-CHANGE_SCALE, vmax=CHANGE_SCALE,
                              interpolation="nearest")
            y, x = np.unravel_index(np.abs(ratio).argmax(), ratio.shape)
            axes[r, c].set_xlabel(f"max {np.abs(ratio).max():.1e}, mean {np.abs(ratio).mean():.0e}"
                                  f"\nat ({x - VIEW_PX // 2:+d}, {y - VIEW_PX // 2:+d}) px",
                                  fontsize=7)
    label_grid(axes, [n for n, _ in columns], hs)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-CHANGE_SCALE, CHANGE_SCALE))
    fig.colorbar(sm, ax=axes, shrink=0.5,
                 label="log10 ratio: blue brighter, orange darker than unoptimised")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def ring_profile(crop):
    """Mean luminance in 1 px rings around the crop centre (the source)."""
    yy, xx = np.mgrid[:VIEW_PX, :VIEW_PX] - VIEW_PX // 2
    ring = np.rint(np.hypot(yy, xx)).astype(int)
    lum = luminance(crop)
    radii = np.arange(VIEW_PX // 2)
    return radii, np.array([lum[ring == r].mean() for r in radii])


def fig_profile(columns, hs, path):
    fig, axes = plt.subplots(1, len(hs), figsize=(4.6 * len(hs), 3.8), squeeze=False)
    fig.suptitle("Radial profile: core (left of each plot) and halo (right)", fontsize=11)
    for r, ax in enumerate(axes[0]):
        for c, (name, crops) in enumerate(columns):
            radii, prof = ring_profile(crops[r])
            style = ({"color": INK, "lw": 2.4} if c == 0 else
                     {"color": SERIES[c - 1], "lw": 1.6})
            ax.plot(radii, np.maximum(prof, FLOOR), label=name, **style)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("log")
        ax.set_xlim(0, VIEW_PX // 2)
        ax.set_title(f"H = {hs[r]:.2f}")
        ax.set_xlabel("distance from source (px)")
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("mean luminance in ring (log)")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_loss(runs, path):
    """Training (solid) and validation (dashed) loss; one panel per loss kind, one y-scale each."""
    kinds = sorted({r["eval"]["args"]["loss"] for r in runs})
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 3.8), squeeze=False)
    names = {"abs": "absolute log error", "sq": "squared log error"}
    for ax, kind in zip(axes[0], kinds):
        for i, r in enumerate(runs):
            if r["eval"]["args"]["loss"] != kind:
                continue
            curve = r["eval"]["curve"]
            steps = [p["step"] for p in curve]
            color = SERIES[2 + i]
            ax.plot(steps, [p["train_loss"] for p in curve], color=color, lw=2, marker="o",
                    ms=4, label=f"{r['label']}: train")
            ax.plot(steps, [p["val_loss"] for p in curve], color=color, lw=2, ls="--",
                    label=f"{r['label']}: validation")
        ax.set_title(names[kind])
        ax.set_xlabel("step")
        ax.set_ylabel(names[kind])
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_blend(runs, path):
    """Each level's blend t over the screen, one row per run. Colour range per level, shared
    by the runs, so a row-to-row difference is a real one; the printed range shows how much
    a level varies at all. A level whose t varies by < CONSTANT relative is drawn flat: its
    variation is float noise (pass-through levels sit at t ~ 1e-4). Drawn 16:9 like the screen,
    so a function of H shows as circles. Runs with fewer mips (study mip_levels) line up by
    level: the full-resolution level, always a run's last, goes in the last column."""
    n = max(r["views"]["blend"].shape[0] for r in runs)

    def level_at(r, c):
        """Run r's level in column c, or None if it has no such level."""
        m = r["views"]["blend"].shape[0]
        if c == n - 1:
            return m - 1
        return c if c < m - 1 else None

    fig, axes = plt.subplots(len(runs), n, figsize=(2.3 * n + 0.6, 1.55 * len(runs) + 0.9),
                             squeeze=False)
    fig.suptitle("Learned blend t = sigmoid(MLP) per level over the screen (dark: more of the "
                 "level below; colour range per level)", fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for c in range(n):
        ts = {i: r["views"]["blend"][k] for i, r in enumerate(runs)
              if (k := level_at(r, c)) is not None}
        lo = min(t.min() for t in ts.values())
        hi = max(t.max() for t in ts.values())
        flat = hi - lo < CONSTANT * hi
        for i in range(len(runs)):
            ax = axes[i, c]
            if i not in ts:
                ax.axis("off")                      # this run has no such level
                continue
            t = ts[i]
            ax.imshow(np.zeros_like(t) if flat else t, cmap=BLUE_RAMP,
                      vmin=0 if flat else lo, vmax=1 if flat else hi, interpolation="nearest",
                      extent=(0, 16, 9, 0))
            ax.set_xlabel(f"t = {t.mean():.2g} (constant)" if flat else
                          f"t {t.min():.3g} – {t.max():.3g}", fontsize=7)
        axes[0, c].set_title("full resolution" if c == n - 1 else f"level {c}", fontsize=8)
    for i, r in enumerate(runs):                    # on the run's first panel: column 0 is off
        c = next(c for c in range(n) if level_at(r, c) is not None)    # for 1 level
        axes[i, c].set_ylabel(r["label"], fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


CORE_TAPS = (("tent_rgb", "tent, +-1 px"), ("wide_rgb", "binomial, +-2 px"))


def fig_core_taps(runs, path):
    """The full-resolution level's own-mip tap weights over the screen, R, G, B, one row per run:
    the core's +-1 px (tent, decision log 2026-11-13) and +-2 px (binomial, 2026-11-16) shoulders.
    Range 0..1 for every panel, so runs and channels compare directly. Runs from before a tap
    existed leave its panels empty."""
    cols = [(key, name, c) for key, name in CORE_TAPS for c in range(3)]
    fig, axes = plt.subplots(len(runs), len(cols), figsize=(1.9 * len(cols) + 0.6,
                                                            1.2 * len(runs) + 0.9), squeeze=False)
    fig.suptitle("Full-resolution own-mip tap weights over the screen (0 white .. 1 dark)",
                 fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for j, (key, name, c) in enumerate(cols):
        axes[0, j].set_title(f"{name}: {'RGB'[c]}", fontsize=7)
        for i, r in enumerate(runs):
            ax = axes[i, j]
            if key not in r["views"]:
                for s in ax.spines.values():        # not axis("off"): keeps column 0's run label
                    s.set_visible(False)
                continue
            t = r["views"][key][-1, c]              # the full-resolution level, a run's last
            ax.imshow(t, cmap=BLUE_RAMP, vmin=0, vmax=1, interpolation="nearest",
                      extent=(0, 16, 9, 0))
            ax.set_xlabel(f"{t.min():.2f} – {t.max():.2f}", fontsize=7)
    for i, r in enumerate(runs):
        axes[i, 0].set_ylabel(textwrap.fill(r["label"], 18), fontsize=7)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_paths(runs, ref, hs, path):
    """Each run's output split by the image its light enters from (train_points.path_outputs),
    one row per run and view source, on 2_log_luminance's scale. Under each path: its share of
    the model's light, and of the model's light in the gaps of the HALO ring (texels below the
    ring's median in the reference, i.e. between the spikes). Runs saved before the split have
    no `paths` and are left out. Path names run input, mip0, mip1, ..., so a run with fewer mips
    has the first of the longest run's paths, and blank panels after them."""
    runs = [r for r in runs if "paths" in r["views"]]
    if not runs:
        return
    names = max(([str(n) for n in r["views"]["path_names"]] for r in runs), key=len)
    vmax = max(log_lum(c).max() for c in ref)
    yy, xx = np.mgrid[:VIEW_PX, :VIEW_PX] - VIEW_PX // 2
    rad = np.hypot(yy, xx)
    ring = (rad >= HALO[0]) & (rad <= HALO[1])
    rows = [(r, i) for r in runs for i in range(len(hs))]
    fig, axes = grid(len(rows), 2 + len(names), f"Light per path: which image a pixel's light "
                     f"enters from (log luminance, {DECADES} decades)")
    for row, (r, i) in enumerate(rows):
        lr = luminance(ref[i])
        gaps = ring & (lr < np.median(lr[ring]))
        model = luminance(r["views"]["out"][i])
        panels = [(ref[i], None), (r["views"]["out"][i], None)]
        own = r["views"]["paths"]
        panels += [(own[k, i] if k < len(own) else None, k) for k in range(len(names))]
        for c, (crop, k) in enumerate(panels):
            ax = axes[row, c]
            if crop is None:
                ax.axis("off")                      # this run has no such mip
                continue
            ax.imshow(log_lum(crop), cmap="magma", vmin=vmax - DECADES, vmax=vmax,
                      interpolation="nearest")
            if k is not None:
                lum = luminance(crop)
                ax.set_xlabel(f"light {lum.sum() / model.sum():.2%}\n"
                              f"gaps {lum[gaps].sum() / model[gaps].sum():.1%}", fontsize=7)
        axes[row, 0].set_ylabel(f"{textwrap.fill(r['label'], 18)}\nH = {hs[i]:.2f}", fontsize=8)
    for ax, name in zip(axes[0], ["Reference (exact lens)", "Model (all paths)"]
                        + [PATH_TITLES.get(n, n) for n in names]):
        ax.set_title(name, fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_glow(runs, K, path):
    """Radial glow runs: one row per glow view source (train_glow.py VIEW_GLOW_H). Log luminance
    of the reference, the frozen base (the glow's share 0), the output and the glow's own light,
    on one scale per row; then |log error| of the output minus the base's (blue: the glow brought
    the output closer to the reference), inside the reference PSF's support."""
    for r in (r for r in runs if "glow_out" in r["views"]):
        v = r["views"]
        hs = v["glow_h"]
        yy, xx = np.mgrid[:VIEW_PX, :VIEW_PX] - VIEW_PX // 2
        outside = (np.abs(yy) > K // 2) | (np.abs(xx) > K // 2)
        names = ["Reference (exact lens)", "Base (glow share 0)", r["label"],
                 "The glow's own light", "|log err| change: blue closer"]
        fig, axes = grid(len(hs), len(names), f"Radial glow around sources where it is on (log "
                         f"luminance, {DECADES} decades; last column log10 ratios, eps {EPS:g})")
        for i in range(len(hs)):
            vmax = log_lum(v["glow_ref"][i]).max()
            for c, key in enumerate(("glow_ref", "glow_base", "glow_out", "glow_term")):
                im = axes[i, c].imshow(log_lum(v[key][i]), cmap="magma", vmin=vmax - DECADES,
                                       vmax=vmax, interpolation="nearest")
            lr = luminance(v["glow_ref"][i]) + EPS
            err = {k: np.abs(np.log10((luminance(v[k][i]) + EPS) / lr))
                   for k in ("glow_base", "glow_out")}
            change = err["glow_out"] - err["glow_base"]
            rgba = DIVERGING(np.clip((-change + 0.25) / 0.5, 0, 1))
            rgba[outside] = matplotlib.colors.to_rgba(OUTSIDE)
            axes[i, 4].imshow(rgba, interpolation="nearest")
            inside = ~outside
            axes[i, 4].set_xlabel(f"mean |log err| {err['glow_base'][inside].mean():.3f} "
                                  f"-> {err['glow_out'][inside].mean():.3f}", fontsize=7)
            share = luminance(v["glow_term"][i]).sum() / luminance(v["glow_out"][i]).sum()
            axes[i, 3].set_xlabel(f"{share:.2%} of the light in the crop", fontsize=7)
        label_grid(axes, names, hs)
        fig.colorbar(im, ax=axes[:, :4], location="bottom", shrink=0.5, pad=0.04,
                     label=f"log10 luminance ({DECADES} decades)")
        sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-0.25, 0.25))
        fig.colorbar(sm, ax=axes[:, 4], location="bottom", shrink=0.9, pad=0.04,
                     label="|log10 err| base - output:\nblue the glow helped, orange it hurt")
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)


def fig_glow_vs_h(runs, path):
    """The glow's learned parameters per test source against H, at init (pre-fitted to the
    shortfall oracle) and trained: its share of the light (G), theta, and b_out / b_in, with the
    design row's predictions (share ~0 below H ~0.55, outward / inward 1.1 - 1.9)."""
    for r in (r for r in runs if "glow_out" in r["views"]
              and "per_source" in r["eval"]["results"]["trained"]):   # not train_glow --on-splat
        res = r["eval"]["results"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        fig.suptitle("Radial glow: learned parameters per test source against field height H",
                     fontsize=11)
        panels = [("share", "glow's share of the light (G, log)"), ("theta_deg", "theta (deg)"),
                  ("out_over_in", "outward / inward (b_out / b_in)")]
        for ax, (key, label) in zip(axes, panels):
            for i, (name, style) in enumerate((("init", "--"), ("trained", "-"))):
                ps = sorted(res[name]["per_source"], key=lambda p: p["H"])
                hs = [p["H"] for p in ps]
                ys = [p[key][1] if key == "share" else p[key] for p in ps]
                ax.plot(hs, ys, ls=style, marker="o", ms=3.5, lw=1.6, color=SERIES[i],
                        label="pre-fit (init)" if name == "init" else "trained")
            if key == "share":
                ax.set_yscale("log")
                ax.axvline(0.55, color=MUTED, lw=0.8, ls=":")
            if key == "out_over_in":
                ax.axhspan(1.1, 1.9, color=GRID, zorder=0, label="predicted 1.1 - 1.9")
                ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
            ax.set_xlabel("H")
            ax.set_ylabel(label)
            ax.grid(True, color=GRID, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)


FRAME = (1920, 1080)                # 12_core_split_vs_H: the point-grid frame (w, h) the maps
                                    # cover, checked against each run's saved view sources
SPLIT_BINS = 12                     # 12_core_split_vs_H: field-height bins over [0, 1]


def grid_field_height(shape):
    """Field height H (glare.slang field_offset) at each point of save_views' screen grid:
    uv = linspace(0, 1) per axis, H = |(uv - 0.5) FRAME| / |0.5 FRAME|."""
    v, u = np.meshgrid(np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij")
    size = np.array(FRAME, np.float64)
    p = np.stack([u - 0.5, v - 0.5], -1) * size
    return np.linalg.norm(p, axis=-1) / np.linalg.norm(0.5 * size)


def fig_core_split(runs, lens_table, path):
    """The full-resolution level's core shoulder against field height, one row per run, R, G, B:
    tent / (tent + binomial) from figure 8's saved maps, binned by H (line: mean, band: min-max
    over the bin's grid points, i.e. over directions). The own-mip delta tap isn't saved with the
    views, so the delta is left out (the trained levels give it <= 0.01). Dots: the lens-best
    split (core width oracle curve_table), renormalised the same way. Runs without the maps leave
    their row empty."""
    shown = [r for r in runs if "tent_rgb" in r["views"] and "wide_rgb" in r["views"]]
    if not shown:
        return
    for r in shown:                         # FRAME must be the frame the sources were saved on
        pos, hs = r["views"]["pos"], r["views"]["h"]
        size = np.array(FRAME, np.float64)
        h_check = np.linalg.norm(pos + 0.5 - 0.5 * size, axis=-1) / np.linalg.norm(0.5 * size)
        assert np.allclose(h_check, hs, atol=1e-3), f"{r['label']}: frame isn't {FRAME}"
    fig, axes = plt.subplots(len(shown), 3, figsize=(11, 2.6 * len(shown) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    fig.suptitle("Full-resolution core shoulder vs field height: tent / (tent + binomial)\n"
                 "line: model mean over directions, band: min-max; dots: lens best", fontsize=10)
    edges = np.linspace(0, 1, SPLIT_BINS + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for i, r in enumerate(shown):
        tent, wide = r["views"]["tent_rgb"][-1], r["views"]["wide_rgb"][-1]   # (channel, row, col)
        H = grid_field_height(tent.shape[1:]).ravel()
        b = np.clip(np.digitize(H, edges) - 1, 0, SPLIT_BINS - 1)
        full = np.bincount(b, minlength=SPLIT_BINS) > 0
        for c in range(3):
            ax = axes[i, c]
            t = (tent[c] / (tent[c] + wide[c])).ravel()
            stats = np.array([(t[b == k].mean(), t[b == k].min(), t[b == k].max())
                              if full[k] else (np.nan,) * 3 for k in range(SPLIT_BINS)])
            ax.fill_between(centres, stats[:, 1], stats[:, 2], color=SERIES[2], alpha=0.25, lw=0)
            ax.plot(centres, stats[:, 0], color=SERIES[2], lw=1.8, label="model")
            if lens_table:
                hl = np.array([float(h) for h in lens_table])
                fit = np.array([lens_table[h]["fitted"][c] for h in lens_table])   # (H, tap)
                with np.errstate(invalid="ignore"):
                    lens = fit[:, 1] / (fit[:, 1] + fit[:, 2])
                ax.plot(hl, lens, "o--", color=INK, ms=4, lw=1, label="lens best")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, color=GRID, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title("RGB"[c])
            if i == len(shown) - 1:
                ax.set_xlabel("field height H")
        axes[i, 0].set_ylabel(textwrap.fill(r["label"], 18) + "\ntent share", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def load_lens_split(run):
    """The core width oracle's lens-best split per H (curve_table), or None if it hasn't run."""
    p = Path(run_dir(EXPERIMENT, run, "eval", "core_width")) / "core_oracle_eval.json"
    return json.loads(p.read_text())["curve_table"] if p.exists() else None


ALONG_FROM = 9                      # 11_splat_along: glare.slang SPLAT_CURVE_D0
ALONG = (("stepped", "stepped (the streak's base-4 digits)", 0, "-"),
         ("s2", "S2: fitted to the lens, untrained", 1, "-"),
         ("trained", "trained curve", 2, "-"),
         ("lens", "lens (measured, 129 training PSFs)", None, ":"))


def fig_along(runs, path):
    """Ray splat runs: the along-ray weight W(d) a splat line carries at distance d from its source,
    per ray family. Top, log-log: below d = ALONG_FROM every curve is the streak's trained digit
    profile; from there on the curves keep the same far light and differ only in shape (glare.slang
    along_weight_curve). The lens's profile (its core included below ALONG_FROM, so drawn only from
    there) is scaled to that far light too. Bottom: each curve over S2's from ALONG_FROM on, which
    shows the stepped profile's steps at 16 / 32 / 48 px and what training changed."""
    for r in (r for r in runs if "along_trained" in r["views"]):
        v = r["views"]
        n = v["along_trained"].shape[1]
        d = np.arange(n)
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
        fig.suptitle(f"Splat along-ray weight W(d) per ray family (from d = {ALONG_FROM} the far "
                     "light is fixed, only the shape is learned)", fontsize=11)
        for f in (0, 1):
            top, bottom = axes[0, f], axes[1, f]
            s2 = v["along_s2"][f]
            for key, label, slot, ls in ALONG:
                w = v[f"along_{key}"][f]
                keep = (d >= (ALONG_FROM if key == "lens" else 1)) & (w > 0)
                style = {"ls": ls, "lw": 1.2 if slot is None else 2,
                         "color": INK if slot is None else SERIES[slot]}
                top.plot(d[keep], w[keep], label=label, **style)
                far = keep & (d >= ALONG_FROM)
                bottom.plot(d[far], w[far] / s2[far], **style)
            for ax in (top, bottom):
                ax.axvline(ALONG_FROM, color=MUTED, lw=0.8, ls="--")
                ax.set_xscale("log")
                ax.grid(True, color=GRID, lw=0.6, which="both")
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            top.text(ALONG_FROM * 1.03, 0.98, "curve starts", transform=top.get_xaxis_transform(),
                     fontsize=7, color=MUTED, va="top")
            top.set_yscale("log")
            top.set_title(f"{'even' if f == 0 else 'odd'} rays", fontsize=9)
            bottom.axhline(1, color=MUTED, lw=0.8)
            bottom.set_xlabel("distance along the ray d (px)")
        axes[0, 0].set_ylabel("W(d)")
        axes[1, 0].set_ylabel("W(d) / S2's")
        axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RUNS, default="default")
    ap.add_argument("--study", choices=sorted(STUDY_RUNS), required=True)
    args = ap.parse_args()

    runs = load_runs(args.run, args.study)
    pos, hs = runs[0]["views"]["pos"], runs[0]["views"]["h"]
    crops, K = baseline_crops(args.run, runs[0]["eval"]["phase0_fit"], pos)
    fit = runs[0]["eval"]["phase0_fit"]
    models = [(r["label"], r["views"]["out"]) for r in runs]
    if args.study in EFFICIENCY:
        unity, info = load_unity(STUDY_RUNS[args.study][-1][1], pos)
        models.append((EFFICIENCY[args.study], unity))
        print(f"Unity output: {info['graphicsDeviceName']}, Unity {info['unityVersion']}, "
              f"ray stack {info.get('rayStack', False)}, pre-exposure {info.get('preExposure', 1)}")
    columns = ([("Reference (exact lens)", crops["reference"])]
               + [(f"{BASELINES[b]} ({fit[b]})", crops[b]) for b in BASELINES] + models)

    out = Path(run_dir(EXPERIMENT, args.run, "report", args.study)) / "views"
    out.mkdir(exist_ok=True)
    fig_look(columns, hs, out / "1_look.png")
    fig_log(columns, hs, out / "2_log_luminance.png")
    fig_error(columns, hs, K, out / "3_error_ratio.png")
    fig_profile(columns, hs, out / "4_radial_profile.png")
    if args.study in EFFICIENCY:            # one model's variants: 5-8 would repeat it
        fig_change(models, hs, out / "3b_change_vs_unoptimised.png")
        print(f"wrote {out}")
        return
    fig_loss(runs, out / "5_loss_curves.png")
    fig_blend(runs, out / "6_blend_maps.png")
    fig_paths(runs, crops["reference"], hs, out / "7_light_per_path.png")
    fig_core_taps(runs, out / "8_core_taps.png")
    fig_glow(runs, K, out / "9_glow.png")
    fig_glow_vs_h(runs, out / "10_glow_vs_H.png")
    fig_along(runs, out / "11_splat_along.png")
    fig_core_split(runs, load_lens_split(args.run), out / "12_core_split_vs_H.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
