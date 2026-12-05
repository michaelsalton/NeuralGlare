"""Why the mean reference failed its kernel control (decision log 2026-12-04, the mean result row).
At the H = 0.0006 source: each of the 14 symmetry copies' glow-mask and ray-band light against the
exact PSF's (rotation fills the square kernel's corners with zeros), the light beyond the
inscribed circle (r = 63 px), and the mean's and median's glow inside it.

    uv run python experiments/03_train_network/axial_copies.py
Needs glow_oracle.py's median run (the cached aperture_fine kernels).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl

S = 5                                           # the fine bank's oversampling


def main():
    with np.load(ROOT / "data" / "psf" / "psf_bank_default.npz") as z:
        H = z["field_height"][z["split"] == "test"]
    i0 = int(np.argmin(H))
    with np.load(ROOT / "data" / "psf" / "psf_bank_default_x5.npz") as z:
        fine = z["psf"][i0].astype(np.float64)
    K = fine.shape[0] // S
    yy, xx = np.mgrid[:K, :K]
    r = np.hypot(xx - K // 2, yy - K // 2)
    m = cl.coma_masks(K)
    glow, rays = m["glow"] & (r >= 9), m["rays"] & (r >= 9)
    exact = cl.bin_fine(fine, S)
    print(f"H={H[i0]:.4f}  exact glow {exact[glow].sum() / 3:.3e}  rays {exact[rays].sum() / 3:.3e}")
    copies = cl.aperture_copies(fine)
    for j, c in enumerate(copies):
        b = cl.bin_fine(c, S)
        print(f"copy {j:2d} ({'mirror' if j >= 7 else 'direct'} rot {j % 7}): "
              f"glow/exact {b[glow].sum() / exact[glow].sum():.3f}  "
              f"rays/exact {b[rays].sum() / exact[rays].sum():.3f}  "
              f"neg share {-np.minimum(c, 0).sum() / c.sum():.1e}")
    # is the axial PSF mirror-symmetric on the pixel grid (no rotation involved)?
    print("pixel mirror |ex - ex[::-1]| in glow / glow light:",
          np.abs(exact - exact[::-1])[glow].sum() / exact[glow].sum())
    inner = glow & (r < K // 2)
    print(f"glow light beyond r = {K // 2}: {exact[glow & ~inner].sum() / exact[glow].sum():.3f} "
          "of the glow mask's")
    print("inside r < 63, glow/exact per copy:", " ".join(
        f"{cl.bin_fine(c, S)[inner].sum() / exact[inner].sum():.3f}" for c in copies[:7]))

    def per_channel(k):
        return (k[inner].reshape(-1, 3).sum(0) / exact[inner].reshape(-1, 3).sum(0)).round(4)

    print("mean, glow r in [9, 63) per channel:", per_channel(cl.aperture_mean_psf(None, fine, S)))
    with np.load(ROOT / "outputs" / "03_train_network" / "default" / "glow_oracle" / "fits"
                 / "aperture_fine_test.npz") as z:
        print("median, glow r in [9, 63) per channel:", per_channel(z["sym"][i0]))


if __name__ == "__main__":
    main()
