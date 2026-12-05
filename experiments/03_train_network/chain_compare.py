"""Box vs binomial 2x downsample chains for the radial glow's cone trace (decision log 2026-12-04,
the radial glow design row, which picks the 6-tap binomial):
(1) per level: rms width (full-res px) of a point sampled back bilinearly, its centroid shift, and
    its footprint's roundness (contour radius along the diagonal / along the axis at 1e-2 and 1e-3
    of the peak; 1 = round, sqrt(2) = a square's corners);
(2) the cone trace (16 taps 8..63 px, trilinear by width, Jacobian) on a point at H = 0.8,
    theta 15 deg: tangential rms width, peaks, sideways drift, and the drift with d_hat fixed to
    the source's (geometry vs chain). Optionally a PNG of the three cones.

    uv run python experiments/03_train_network/chain_compare.py [out.png]
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

out_png = Path(sys.argv[1]) if len(sys.argv) > 1 else None
FILTERS = {"box": np.array([1, 1]) / 2,
           "binomial4": np.array([1, 3, 3, 1]) / 8,
           "binomial6": np.array([1, 5, 10, 10, 5, 1]) / 32}
LEVELS = 6


def down(a, f):
    """2x downsample with an even-length filter centred on each 2x2 block, zero padding:
    out[i] = sum_t f[t] a[2i - pad + t], pad = (len(f) - 2) / 2, per axis."""
    k = len(f)
    pad = (k - 2) // 2
    p = np.pad(a, pad)
    n = a.shape[0] // 2
    rows = sum(f[t] * p[t: t + 2 * n: 2] for t in range(k))
    return sum(f[t] * rows[:, t: t + 2 * n: 2] for t in range(k))


def chain(a, f):
    out = [a]
    for _ in range(LEVELS):
        out.append(down(out[-1], f))
    return out


def upsample(m, N, org=(0.0, 0.0), fx=None, fy=None):
    sc = N / m.shape[0]
    if fx is None:
        yy, xx = np.mgrid[:N, :N].astype(np.float64)
        fx, fy = xx, yy
    return ndimage.map_coordinates(m, [(fy - org[1] + 0.5) / sc - 0.5,
                                       (fx - org[0] + 0.5) / sc - 0.5], order=1, mode="constant")


# (1) per level
W = 512
yy, xx = np.mgrid[:W, :W].astype(np.float64)
widths = {}
print("chain       level  rms (px)  shift (px)  roundness diag/axis @1e-2  @1e-3")
for name, f in FILTERS.items():
    a = np.zeros((W, W))
    a[256, 256] = 1.0                    # phase 0 (on a block corner at every level)
    ws = [0.0]
    for lvl, m in enumerate(chain(a, f)[1:], 1):
        up = upsample(m, W)
        s = up.sum()
        cx, cy = (up * xx).sum() / s, (up * yy).sum() / s
        rms = np.sqrt((up * (xx - cx) ** 2).sum() / s)
        ws.append(rms)
        rnd = []
        for lvl_c in (1e-2, 1e-3):
            above = up >= lvl_c * up.max()
            rr = np.hypot(xx - cx, yy - cy)
            diag = np.abs(np.abs(xx - cx) - np.abs(yy - cy)) < 1.0
            axis = (np.abs(yy - cy) < 1.0) | (np.abs(xx - cx) < 1.0)
            rnd.append(rr[above & diag].max() / rr[above & axis].max())
        print(f"{name:10s}  {lvl:5d}  {rms:7.2f}  {cx - 256:+.2f},{cy - 256:+.2f}   "
              f"{rnd[0]:.2f}                       {rnd[1]:.2f}")
    widths[name] = np.array(ws)

# (2) the cone trace
FW, FH = 1920, 1080
C = np.array([(FW - 1) / 2, (FH - 1) / 2])
R = np.hypot(*C)
TH = np.radians(15.0)
src = np.round(C + 0.8 * R * np.array([np.cos(np.radians(30)), np.sin(np.radians(30))]))
N = 256
org = np.round(src - 128)
yy, xx = np.mgrid[:N, :N].astype(np.float64)
X, Y = xx + org[0], yy + org[1]
r = np.hypot(X - C[0], Y - C[1])
d_field = np.stack([(X - C[0]) / r, (Y - C[1]) / r])
dh = (src - C) / np.hypot(*(src - C))
nh = np.array([-dh[1], dh[0]])
img = np.zeros((N, N))
img[int(src[1] - org[1]), int(src[0] - org[0])] = 1.0
b = np.array([1, 4, 6, 4, 1]) / 16.0
img = ndimage.convolve1d(ndimage.convolve1d(img, b, 0), b, 1)
w0 = 1.0                                     # level 0 = the binomial-blurred input: rms 1 px


def cone(f, fixed_dhat=False):
    ch = chain(img, f)
    ws = widths_with0[fname_of[id(f)]]
    d = np.broadcast_to(dh[:, None, None], (2, N, N)) if fixed_dhat else d_field
    out = np.zeros_like(img)
    dists = np.geomspace(8, 63, 16)
    for dj in dists:
        want = np.sqrt(max((dj * np.tan(TH)) ** 2 - w0 ** 2, 1e-6))   # the input already has w0
        lod = np.interp(np.log2(want), np.log2(np.maximum(ws, 1e-3)), np.arange(len(ws)))
        lo = int(np.floor(lod))
        t = lod - lo
        hi = min(lo + 1, LEVELS)
        fx, fy = X - dj * d[0], Y - dj * d[1]
        J = np.where(r - dj > 0, (r - dj) / r, 0.0)
        out += J / len(dists) * ((1 - t) * upsample(ch[lo], N, org, fx, fy)
                                 + t * upsample(ch[hi], N, org, fx, fy))
    return out


def sample(a, px, py):
    return ndimage.map_coordinates(a, [py - org[1], px - org[0]], order=1, mode="constant")


fname_of = {id(f): n for n, f in FILTERS.items()}
widths_with0 = {n: np.concatenate([[0.4], w[1:]]) for n, w in widths.items()}
print("\ncone trace, theta 15 deg, H = 0.8 (targets d tan theta: 3.2 / 6.4 / 12.9 px)")
images = {}
for name, f in FILTERS.items():
    g = cone(f)
    gf = cone(f, fixed_dhat=True)
    images[name] = g
    line = []
    for rho in (12, 24, 48):
        t = np.arange(-2.5 * rho * np.tan(TH), 2.5 * rho * np.tan(TH) + 1e-9, 0.25)
        p = src + rho * dh
        prof = sample(g, p[0] + t * nh[0], p[1] + t * nh[1])
        proff = sample(gf, p[0] + t * nh[0], p[1] + t * nh[1])
        pk = ndimage.maximum_filter1d(prof, 9) == prof
        npk = int((pk & (prof > 0.1 * prof.max())).sum())
        w = np.sqrt((prof * t ** 2).sum() / prof.sum())
        drift = (prof * t).sum() / prof.sum()
        driftf = (proff * t).sum() / proff.sum()
        line.append(f"rho {rho}: rms {w:4.1f}, {npk} peak, drift {drift:+.2f} (fixed d_hat {driftf:+.2f})")
    print(f"{name:10s} light {g.sum():.4f}; " + "; ".join(line))
if out_png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 5))
    for ax, (name, g) in zip(axes, images.items()):
        crop = g[48:208, 48:208]
        ax.imshow(np.log10(crop + 1e-12), cmap="magma", vmin=np.log10(crop.max()) - 3)
        ax.set_title(f"cone trace, {name} chain, log10 (3 decades)")
        ax.axis("off")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    print("saved", out_png)
