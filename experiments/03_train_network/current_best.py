"""The current best model next to the exact lens and Phase 0's strongest tuned baselines, always
written to the same folder, outputs/00_current_best/, so it can be opened without knowing which
study the best came from.

Columns: the reference (exact lens), FFT with the centre PSF, FFT with the best-fit uniform PSF
(each baseline's strongest fit, train_points.strongest_baselines; the pyramid bloom is left out)
and CURRENT_BEST, around point sources at the centre,
mid-field and the corner of the frame (views.py's crops: the model from its run's saved
eval/*_views.npz, the reference and baselines rendered on the same point-grid frame). Update
CURRENT_BEST when the decision log keeps a new model, then re-run:

    uv run python experiments/03_train_network/current_best.py --run default

Writes outputs/00_current_best/ (overwritten each run):
    1_look.png            tonemapped, as a viewer would see it        (views.py figure 1)
    2_log_luminance.png   7 decades of luminance                      (views.py figure 2)
    3_error_ratio.png     log10((out + eps) / (ref + eps))            (views.py figure 3)
    4_radial_profile.png  mean luminance in rings around the source   (views.py figure 4)
    5_scores.png          FLIP per field-height bin on the test point grid, and each model's edge /
                          centre FLIP ratio, baselines vs the best
    scores.md             the scores as a table, the best's validation and HDRI scores, and
                          which run it is
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neuralglare.paths import RUNS, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp
import views as vw

# The current best (decision log 2026-12-07, a splat light budget, stage 3 row; previous best:
# radial_glow/train_glow_on_train_splat_prefit_w32_rgb_lr0.001_lr0.001):
# (study, run, the model variant: shown as "NeuralGlare (<variant>)")
CURRENT_BEST = ("radial_glow", "train_glow_on_train_splat_budget_lr0.001_lr0.001",
                "splat light budget + glow")
# The baselines in column order (views.BASELINES' keys), and each column's colour as in the study
# views (views.SERIES: FFT blue, pyramid orange; the model the next slot, aqua), so a model keeps
# its colour whatever its column
NAMES = {"fft_centre": "FFT (centre PSF)", "fft_best_fit": "FFT (best-fit uniform PSF)"}
COLOURS = {"fft_centre": vw.SERIES[0], "model": vw.SERIES[2],
           "fft_best_fit": vw.SERIES[3]}   # the next free slot (yellow): not in the study views
OUT = ROOT / "outputs" / "00_current_best"
BINS = ("centre", "mid", "edge")
BIN_LABELS = ("centre\nH < 1/3", "mid\n1/3 <= H < 2/3", "edge\nH >= 2/3")   # train_points.BINS


def load_best(run):
    """The current best's saved view crops and its eval record."""
    study, tag, _ = CURRENT_BEST

    def path(stage, suffix):
        return Path(run_dir(tp.EXPERIMENT, run, stage, study)) / f"{tag}{suffix}"
    return dict(np.load(path("eval", "_views.npz"))), json.loads(path("eval", "_eval.json").read_text())


def fig_scores(models, path):
    """Left: grouped bars, median window FLIP per H bin on the test point grid, one bar per model
    in column order, each in its COLOURS colour (as in figure 4), values labelled. Right, on its
    own axis: each model's edge / centre FLIP ratio (1 = as good at the edge as at the centre;
    train_points.EDGE_RATIO, the project's edge criterion, marked)."""
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(10.2, 3.9), width_ratios=(3, 1.25))
    n = len(models)
    width = 0.8 / n
    x = np.arange(len(BINS))
    for i, (key, name, summary) in enumerate(models):
        values = [summary[b]["flip"] for b in BINS]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width * 0.92, label=name,
                      color=COLOURS[key], edgecolor=vw.SURFACE, linewidth=1)
        ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], fontsize=7, color=vw.INK, padding=2)
    ax.set_xticks(x, BIN_LABELS)
    ax.set_ylabel("FLIP (median over windows, lower is better)")
    ax.set_title("Test point grid: FLIP per field-height bin", fontsize=11)
    ax.grid(True, axis="y", color=vw.GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    ratios = [summary["edge"]["flip"] / summary["centre"]["flip"] for _, _, summary in models]
    bars = ax_r.bar(np.arange(n), ratios, 0.72, color=[COLOURS[k] for k, _, _ in models],
                    edgecolor=vw.SURFACE, linewidth=1)
    ax_r.bar_label(bars, labels=[f"{r:.2f}x" for r in ratios], fontsize=7, color=vw.INK, padding=2)
    for level, text in ((1.0, "1x: uniform"), (tp.EDGE_RATIO, f"{tp.EDGE_RATIO:g}x: criterion")):
        ax_r.axhline(level, color=vw.MUTED, lw=0.8, ls="--", zorder=3)
        ax_r.text(1.02, level, text, fontsize=7, color=vw.MUTED, ha="left", va="center",
                  transform=ax_r.get_yaxis_transform(), clip_on=False)   # right of the panel
    ax_r.set_xticks([])
    ax_r.set_ylabel("edge / centre FLIP (lower is more uniform)")
    ax_r.set_title("Edge / centre ratio", fontsize=11)
    ax_r.set_ylim(0, max(ratios) * 1.12)
    ax_r.grid(True, axis="y", color=vw.GRID, lw=0.6)
    ax_r.set_axisbelow(True)
    for side in ("top", "right"):
        ax_r.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RUNS, default="default")
    args = ap.parse_args()
    study, tag, variant = CURRENT_BEST
    label = f"NeuralGlare ({variant})"
    views, record = load_best(args.run)
    best = record["results"]["trained"]
    phase0, fit, gap = tp.strongest_baselines(args.run, tuple(NAMES))
    pos, hs = views["pos"], views["h"]
    crops, K = vw.baseline_crops(args.run, fit, pos, tuple(NAMES))
    columns = ([("Reference (exact lens)", crops["reference"])]
               + [(NAMES[b], crops[b]) for b in NAMES] + [(label, views["out"])])
    # views.fig_profile colours column c with SERIES[c - 1]: this script's column order
    vw.SERIES = [COLOURS[b] for b in NAMES] + [COLOURS["model"]]

    OUT.mkdir(exist_ok=True)
    vw.fig_look(columns, hs, OUT / "1_look.png")
    vw.fig_log(columns, hs, OUT / "2_log_luminance.png")
    vw.fig_error(columns, hs, K, OUT / "3_error_ratio.png")
    vw.fig_profile(columns, hs, OUT / "4_radial_profile.png")
    models = [(b, NAMES[b], phase0[b]) for b in NAMES] + [("model", label, best["summary"])]
    fig_scores(models, OUT / "5_scores.png")

    extra = [f"- Validation frame mean FLIP: **{best['val']['flip']:.5f}**"]
    if "hdri_frame_mean" in best:
        extra.append(f"- HDRI crops (12, eps 1e-3) mean FLIP: whole frame **{best['hdri_frame_mean']:.5f}**, "
                     f"window around the light **{best['hdri_window_mean']:.5f}**")
    report = (f"# Current best: {label}\n\n"
              f"Run `{study}/{tag}` ({args.run}): `{run_dir(tp.EXPERIMENT, args.run, 'eval', study)}/"
              f"{tag}_eval.json`.\n\n"
              f"## Test point grid\n\nMedians over the 35 windows ({gap['window_px']} px), per field-height "
              f"bin. The baselines are Phase 0's, each with its strongest fit (fit loss: "
              + ", ".join(f"{NAMES[b]} {fit[b]}" for b in NAMES) + ").\n\n"
              + tp.table([(n, s) for _, n, s in models]) + "\n\n## The best's other scores\n\n"
              + "\n".join(extra) + "\n\nThe baselines have no validation-frame or HDRI scores in Phase 0's "
              "gap evaluation.\n")
    (OUT / "scores.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
