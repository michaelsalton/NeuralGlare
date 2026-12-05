"""Rms width (full-res px) of a point after each mip of the URP downsample chain (Slang, GPU),
sampled back to full resolution bilinearly, as a cone-trace tap would read it; over 8 sub-pixel
phases (decision log 2026-12-04, the radial glow design row: the chain's 0.87 -> 7 px gap).

    uv run python experiments/03_train_network/chain_calibration.py
"""

import sys
from pathlib import Path

import numpy as np
import slangpy as spy
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import train_points as tp
from train_pyramid import slang_mips

spy.set_allow_torch_fallback(True)
device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
module = spy.Module.load_from_file(device, "train_glare.slang")
W = H = 1024
rng = np.random.default_rng(0)
phases = [(0, 0)] + [tuple(rng.integers(0, 64, 2)) for _ in range(7)]
rows = {}
for px, py in phases:
    img = np.zeros((H, W, 3), np.float32)
    x0, y0 = 448 + px, 448 + py
    img[y0, x0] = 1.0
    mips = slang_mips(module, img, tp.pyramid(6))
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    for lvl, m in enumerate(mips):
        a = m.cpu().numpy()[..., 1].astype(np.float64)
        mh, mw = a.shape
        up = ndimage.map_coordinates(a, [(yy + 0.5) * mh / H - 0.5, (xx + 0.5) * mw / W - 0.5],
                                     order=1, mode="constant")
        s = up.sum()
        cx, cy = (up * xx).sum() / s, (up * yy).sum() / s
        sx = np.sqrt((up * (xx - cx) ** 2).sum() / s)
        sy = np.sqrt((up * (yy - cy) ** 2).sum() / s)
        rows.setdefault(lvl, []).append((sx, sy, cx - x0, cy - y0, s, mw))
print("level  mip size  rms x (px)      rms y (px)      centroid shift (px)   light kept")
for lvl, r in rows.items():
    r = np.array(r)
    print(f"{lvl:5d}  {int(r[0, 5]):4d}      {r[:, 0].min():5.2f}-{r[:, 0].max():5.2f}     "
          f"{r[:, 1].min():5.2f}-{r[:, 1].max():5.2f}     {np.abs(r[:, 2:4]).max():5.2f}"
          f"                {r[:, 4].min():.4f}-{r[:, 4].max():.4f}")
