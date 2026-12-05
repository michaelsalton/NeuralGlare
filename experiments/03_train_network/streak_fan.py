"""The 2026-11-17 glow row's streak fan (3 passes x 4 taps along d_hat, 3 sideways taps
(1/4, 1/2, 1/4) at +-tan(theta) * n * 4^p, Jacobian r_j / r), outward only, on one point source at
H = 0.8, uniform profile: does it draw a fan or spokes? Tangential profiles at rho = 12, 24, 48 px
from the source. For comparison, a cone trace through a 2x2-box mip chain (16 taps, 8..63 px,
trilinear by width); chain_compare.py replaces the box chain. Decision log 2026-12-04, the radial
glow design row. Optionally a PNG of both.

    uv run python experiments/03_train_network/streak_fan.py [out.png]
"""

import itertools
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

out_png = Path(sys.argv[1]) if len(sys.argv) > 1 else None
FW, FH = 1920, 1080
C = np.array([(FW - 1) / 2, (FH - 1) / 2])
R = np.hypot(*C)
TH = np.radians(15.0)
ang = np.radians(30.0)
src = np.round(C + 0.8 * R * np.array([np.cos(ang), np.sin(ang)]))
N = 256
org = np.round(src - N / 2)                      # window origin (frame coords of window pixel 0, 0)
yy, xx = np.mgrid[:N, :N].astype(np.float64)
X, Y = xx + org[0], yy + org[1]
rx, ry = X - C[0], Y - C[1]
r = np.hypot(rx, ry)
d = np.stack([rx / r, ry / r])
nrm = np.stack([-d[1], d[0]])

img = np.zeros((N, N))
img[int(src[1] - org[1]), int(src[0] - org[0])] = 1.0
b = np.array([1, 4, 6, 4, 1]) / 16.0             # the input's 5x5 binomial: sigma 1 px
img = ndimage.convolve1d(ndimage.convolve1d(img, b, 0), b, 1)


def sample(a, fx, fy):                           # bilinear, frame coords -> window
    return ndimage.map_coordinates(a, [fy - org[1], fx - org[0]], order=1, mode="constant")


def streak_fan(a):
    for p in range(3):
        step = 4.0 ** p
        out = np.zeros_like(a)
        for n in range(4):
            s = n * step
            J = np.where(r - s > 0, (r - s) / r, 0.0)
            for m, f in ((-1, .25), (0, .5), (1, .25)):
                off = m * np.tan(TH) * s
                out += 0.25 * f * J * sample(a, X - s * d[0] + off * nrm[0],
                                              Y - s * d[1] + off * nrm[1])
        a = out
    return a


def cone(a):
    """16 taps at geometric distances 8..63, each reading a 2x2-box mip chain of `a` at the level
    whose rms width ~ d tan(theta) (box chain: rms 0.87 * 2^(l-1) px at level l >= 1, level 0 = a,
    rms ~0.4), trilinear; uniform weights; Jacobian."""
    chain = [a]
    for _ in range(6):
        c = chain[-1]
        chain.append(c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean((1, 3)))
    widths = np.array([0.4] + [0.87 * 2 ** (lvl - 1) for lvl in range(1, 7)])

    def read(level, fx, fy):
        m = chain[level]
        sc = N / m.shape[0]
        return ndimage.map_coordinates(m, [(fy - org[1] + 0.5) / sc - 0.5,
                                           (fx - org[0] + 0.5) / sc - 0.5], order=1, mode="constant")

    out = np.zeros_like(a)
    dists = np.geomspace(8, 63, 16)
    for dj in dists:
        want = dj * np.tan(TH)
        lod = np.interp(np.log2(want), np.log2(widths), np.arange(7))
        lo = int(np.floor(lod)); t = lod - lo; hi = min(lo + 1, 6)
        fx, fy = X - dj * d[0], Y - dj * d[1]
        J = np.where(r - dj > 0, (r - dj) / r, 0.0)
        out += J / len(dists) * ((1 - t) * read(lo, fx, fy) + t * read(hi, fx, fy))
    return out


dh = (src - C) / np.hypot(*(src - C))
nh = np.array([-dh[1], dh[0]])
results = {}
for name, g in (("streak fan", streak_fan(img)), ("cone trace", cone(img))):
    results[name] = g
    print(f"{name}: light in {img.sum():.4f}, out {g.sum():.4f}")
    for rho in (12, 24, 48):
        t = np.arange(-2.5 * rho * np.tan(TH), 2.5 * rho * np.tan(TH) + 1e-9, 0.25)
        p = src + rho * dh
        prof = sample(g, p[0] + t * nh[0], p[1] + t * nh[1])
        pk = ndimage.maximum_filter1d(prof, 9) == prof
        peaks = np.where(pk & (prof > 0.1 * prof.max()))[0]
        valleys = [prof[a:b2].min() / min(prof[a], prof[b2]) for a, b2 in itertools.pairwise(peaks)]
        w = np.sqrt((prof * t ** 2).sum() / prof.sum())
        print(f"  rho {rho:2d} px: rms width {w:5.1f} px (target d tan theta {rho * np.tan(TH):4.1f}); "
              f"{len(peaks)} peak(s) at t = " + ", ".join(f"{t[i]:+.1f}" for i in peaks)
              + (f"; deepest valley / smaller peak {min(valleys):.2f}" if valleys else ""))
if out_png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, g) in zip(axes, results.items()):
        crop = g[60:220, 60:220]
        ax.imshow(np.log10(crop + 1e-12), cmap="magma", vmin=np.log10(crop.max()) - 3)
        ax.set_title(f"{name}, theta 15 deg, log10 (3 decades)")
        ax.axis("off")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    print("saved", out_png)
