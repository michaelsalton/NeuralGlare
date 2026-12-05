"""Shape of the between-ray glow in the exact 1x PSF bank, relative to the field direction
(decision log 2026-12-04, the glow-shape result row): per source with H >= 0.3, outward / inward /
tangential light per radial bin, the glow's rms width across the radial axis, and its excess over
the tangential level as a share of the PSF.

    uv run python experiments/03_train_network/glow_shape.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl

z = np.load(ROOT / "data" / "psf" / "psf_bank_default.npz")
psf, H, fd = z["psf"].astype(np.float64), z["field_height"], z["field_dir"]
K = psf.shape[1]
c = K // 2
m = cl.coma_masks(K)
y, x = np.mgrid[:K, :K]
dx, dy = x - c, y - c
r = np.hypot(dx, dy)
glow = m["glow"] & (r >= 9)
lum = psf @ np.array([0.2126, 0.7152, 0.0722])
BINS = [(9, 16), (16, 32), (32, 63)]

print("H     | out/tan  in/tan  out/in  per bin [9,16) [16,32) [32,63) | rms t (px) out-side per bin | excess % of PSF (out, in)")
order = np.argsort(H)
for i in order:
    if H[i] < 0.3:
        continue
    ang = np.arctan2(dy, dx) - np.arctan2(fd[i, 1], fd[i, 0])
    phi = (ang + np.pi) % (2 * np.pi) - np.pi                     # 0 = outward (away from centre)
    L = lum[i]
    tot = L.sum()
    out_c, in_c = np.abs(phi) < np.radians(30), np.abs(phi) > np.radians(150)
    tan_c = (np.abs(phi) > np.radians(60)) & (np.abs(phi) < np.radians(120))
    rows, widths, ex_out, ex_in = [], [], 0.0, 0.0
    for lo, hi in BINS:
        b = glow & (r >= lo) & (r < hi)
        mo, mi, mt = (L[b & s].mean() for s in (out_c, in_c, tan_c))
        rows.append(f"{mo / mt:5.2f} {mi / mt:5.2f} {mo / mi:5.2f}")
        # excess over the tangential level in the outward half-plane, its rms tangential spread
        half = b & (np.abs(phi) < np.radians(90))
        e = np.clip(L[half] - mt, 0, None)
        t = (r * np.sin(phi))[half]
        widths.append(np.sqrt((e * t * t).sum() / max(e.sum(), 1e-30)))
        ex_out += e.sum()
        ex_in += np.clip(L[b & (np.abs(phi) > np.radians(90))] - mt, 0, None).sum()
    print(f"{H[i]:.2f}  | " + " | ".join(rows) + " | "
          + " ".join(f"{w:5.1f}" for w in widths)
          + f" | {100 * ex_out / tot:5.2f} {100 * ex_in / tot:5.2f}")
