"""Why the first glow in-model oracle (median reference) failed its centre control (decision log
2026-12-04, its result row). Per source, each oracle's FLIP change from its eval JSON; then, at the
H = 0.001 source, how much glow-mask light `aperture_fine` misses against the exact PSF, in the 1x
and the binned 5x bank (so the bias is the median's, not the banks').

    uv run python experiments/03_train_network/glow_diag.py
Needs glow_oracle.py's median run (eval JSON and the cached aperture_fine kernels).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import glow_oracle as go

STUDY_DIR = ROOT / "outputs" / "03_train_network" / "default" / "glow_oracle"


def per_source():
    """Each oracle's FLIP change from G0 at the sources below H = 0.15 and above 0.6."""
    e = json.loads((STUDY_DIR / "eval" / "glow_oracle_eval.json").read_text())
    rec = {n: e["results"][n]["records"] for n in go.ORACLES}
    print("H     G0      G1-G0    G2-G0    G3-G0   G2 added  theta")
    for i in np.argsort([r["H"] for r in rec["G0"]]):
        h = rec["G0"][i]["H"]
        if 0.15 < h < 0.6:
            continue
        d = [rec[n][i]["flip"] - rec["G0"][i]["flip"] for n in ("G1", "G2", "G3")]
        print(f"{h:.2f}  {rec['G0'][i]['flip']:.4f}  " + "  ".join(f"{v:+.4f}" for v in d)
              + f"  {e['added_share']['G2'][i]:.2e}  {e['theta_deg'][i]['theta']:.0f}")


def axial_bias():
    """At the H = 0.001 source: glow-mask light of exact - aperture_fine, 1x and binned 5x."""
    with np.load(ROOT / "data" / "psf" / "psf_bank_default.npz") as z:
        test = z["split"] == "test"
        H = z["field_height"][test]
        i0 = int(np.argmin(H))
        exact = z["psf"][test][i0].astype(np.float64)
    with np.load(ROOT / "data" / "psf" / "psf_bank_default_x5.npz") as z:
        binned = go.cl.bin_fine(z["psf"][i0].astype(np.float64), 5)
    with np.load(STUDY_DIR / "fits" / "aperture_fine_test.npz") as z:
        sym = z["sym"][i0]
    K = exact.shape[0]
    yy, xx = np.mgrid[:K, :K]
    glow = go.cl.coma_masks(K)["glow"] & (np.hypot(xx - K // 2, yy - K // 2) >= 9)
    for name, a in (("1x exact - sym", exact - sym), ("5x-binned exact - sym", binned - sym),
                    ("1x - 5x-binned", exact - binned)):
        print(f"H={H[i0]:.3f} {name}: positive part in glow {np.maximum(a, 0)[glow].sum() / 3:.2e}, "
              f"signed {a[glow].sum() / 3:.2e}, exact in glow {exact[glow].sum() / 3:.2e}")


if __name__ == "__main__":
    per_source()
    axial_bias()
