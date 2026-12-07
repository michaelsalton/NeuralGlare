"""The full-resolution level's core split (own mip, tent, binomial) against field height H.

Per H, the split is sampled over N_DIR screen directions (line: mean, band: min-max) and drawn
with the lens-best split from the core width oracle (core_width/eval/core_oracle_eval.json,
decision log 2026-12-05). The split is the three core taps' weights normalised by their sum, so
it is the core's shape, not its total. The model is core_oracle.START's full-resolution level,
the frozen base every later model (splat, glow, wide line) shares.

    uv run python experiments/03_train_network/core_split_vs_h.py

Writes outputs/03_train_network/<run>/core_width/report/core_split_vs_H.png
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy
import torch

from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp  # puts 02_slang_plumbing on sys.path
import train_splat as ts
from core_oracle import CORE_TAPS, START, STUDY, n_levels

N_H, N_DIR = 64, 32         # field heights, directions per height
H_MAX = 0.95                # beyond ~0.9 no sampled direction stays inside the frame
NAMES = ("delta", "tent +-1 px", "binomial +-2 px")
COLORS = ("#2a78d6", "#1baf7a", "#eb6834")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="default")
    args = ap.parse_args()

    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    _, _, shape = tp.load_bank(args.run)
    h_px, w_px = shape[:2]
    levels = n_levels(module, ts.BASE_ARGS["mips"], shape)
    off = ts.offsets(module, levels)
    fits = Path(run_dir(tp.EXPERIMENT, args.run, "fits", START[0]))
    saved = torch.from_numpy(np.load(fits / f"{START[1]}_params.npy")).cuda()
    level = tp.level_params(module, saved[:off.line].contiguous(), levels - 1)  # full resolution

    # field_offset (glare.slang) inverted: texels from the centre = H * half-diagonal * direction
    H = np.linspace(0.0, H_MAX, N_H)
    a = np.linspace(0.0, 2 * np.pi, N_DIR, endpoint=False)
    r = H[:, None] * 0.5 * np.hypot(w_px, h_px)
    uv = np.stack([0.5 + r * np.cos(a) / w_px, 0.5 + r * np.sin(a) / h_px], -1)  # (N_H, N_DIR, 2)
    inside = np.all((uv >= 0) & (uv <= 1), -1)
    uv_t = torch.tensor(uv.reshape(-1, 2), dtype=torch.float32, device="cuda")

    with torch.no_grad():
        w = np.stack([np.stack([module.tap_weight(uv=uv_t, params=level, channel=c, tap=t)
                                .cpu().numpy() for t in CORE_TAPS], -1)
                      for c in range(3)])                         # (channel, point, core tap)
    share = (w / w.sum(-1, keepdims=True)).reshape(3, N_H, N_DIR, 3)
    share[:, ~inside] = np.nan
    keep = inside.any(1)                                          # heights with a direction inside
    H, share = H[keep], share[:, keep]

    table = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", STUDY))
                        / "core_oracle_eval.json").read_text())["curve_table"]
    h_fit = np.array([float(h) for h in table])
    fit = np.array([table[h]["fitted"] for h in table])           # (H, channel, core tap)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    fig.suptitle("Full-resolution core split vs field height: model (line, band = min-max over "
                 "directions) vs lens best (dots)", fontsize=10)
    for c, ax in enumerate(axes):
        for j in range(3):
            s = share[c, :, :, j]
            ax.fill_between(H, np.nanmin(s, 1), np.nanmax(s, 1), color=COLORS[j], alpha=0.2, lw=0)
            ax.plot(H, np.nanmean(s, 1), color=COLORS[j], lw=1.8, label=f"model: {NAMES[j]}")
            ax.plot(h_fit, fit[:, c, j], "o--", color=COLORS[j], ms=4, lw=1,
                    label=f"lens best: {NAMES[j]}")
        ax.set_title("RGB"[c])
        ax.set_xlabel("field height H")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("share of the core's light")
    axes[0].legend(fontsize=7, frameon=False)
    out = Path(run_dir(tp.EXPERIMENT, args.run, "report", STUDY)) / "core_split_vs_H.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
