"""Rms width of a point after a plain 2x2-box mip chain (from full resolution), sampled back to
full resolution bilinearly, over 8 sub-pixel phases: the comparison for chain_calibration.py's URP
chain (decision log 2026-12-04, the radial glow design row). Superseded by chain_compare.py, which
adds the binomial chains, centroids and roundness.

    uv run python experiments/03_train_network/box_chain.py
"""

import numpy as np
from scipy import ndimage

W = 1024
rng = np.random.default_rng(0)
phases = [(0, 0)] + [tuple(rng.integers(0, 64, 2)) for _ in range(7)]
res = {}
yy, xx = np.mgrid[:W, :W].astype(np.float64)
for px, py in phases:
    a = np.zeros((W, W)); x0, y0 = 448 + px, 448 + py; a[y0, x0] = 1.0
    for lvl in range(1, 7):
        a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
        n = a.shape[0]
        up = ndimage.map_coordinates(a, [(yy + 0.5) * n / W - 0.5, (xx + 0.5) * n / W - 0.5], order=1)
        s = up.sum(); cx = (up * xx).sum() / s
        res.setdefault(lvl, []).append((np.sqrt((up * (xx - cx) ** 2).sum() / s), s * (n / W) ** 0))
for lvl, r in res.items():
    r = np.array(r)
    print(f"box level {lvl} (1/{2**lvl}): rms {r[:,0].min():.2f}-{r[:,0].max():.2f} px")
