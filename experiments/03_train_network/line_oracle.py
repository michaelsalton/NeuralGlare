"""Line parameter oracle inside the current best (decision log 2026-12-05, line parameter oracle
row): which of the splat line's parameters costs the most FLIP?

The current best (radial_glow/train_glow_onsplat_lr0.001) rendered as it is, but with LineMLP's
line parameters at each test source swapped, one group at a time, for the lens's best-fit grey
line (xs_oracle.py's xs_line_grey: one Gaussian per ray for all three channels, the splat's own
form, fitted to the exact 5x oversampled PSF's wedge at r >= 9 px):

    lens offset     (a, b): the fit's offset p0 + p1 ln(r / 16) as the splat's a + b d / 16,
                    least squares over d = 9..63 px (as train_splat.oracle_lines)
    lens width      (a', b') = the fit's (p2, p3): the same form, sigma = exp(a' + b' ln(d / 16))
    lens line       both
and the rays' light restored per (ray, radial segment) in the +-2 px band (error_split
.restore_rays, grey or per channel), on its own and on top of the lens line. Everything else
(core, pyramid, streak, along-ray curve, gains, glow) is the model's.

    uv run python experiments/03_train_network/line_oracle.py --run default

Writes outputs/03_train_network/<run>/line_oracle/{eval,report}/line_oracle.*
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuralglare.paths import psf_bank_path, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
sys.path.insert(0, str(ROOT / "experiments" / "01_gap_study"))
import ceiling as cl  # puts 02_slang_plumbing on sys.path
import error_split as es
import train_points as tp
import xs_oracle as xo

STUDY = "line_oracle"
FIT = "xs_line_grey"
D_FIT = np.arange(9.0, 64.0)                 # the splat's far reach, d = 9..63 px
SPLAT_D0 = 16.0                              # glare.slang SPLAT_D0
DELTA_COMA = 2.18e-4


def splat_form(p):
    """xs_line_grey's (p0, p1, p2, p3) as the splat's (a, b, a', b'): the offset refitted linear
    in d / 16 over D_FIT, the width's form is the splat's already."""
    mu = p[0] + p[1] * np.log(D_FIT / SPLAT_D0)
    (a, b), *_ = np.linalg.lstsq(np.stack([np.ones_like(D_FIT), D_FIT / SPLAT_D0], 1), mu, rcond=None)
    return np.array([a, b, p[2], p[3]])


def pixel_lines(psf):
    """A pixel PSF (K, K, 3) -> its (RAYS, 4) best-fit grey lines in the splat's form, fitted on
    the pixels themselves (s = 1; the splat draws pixel-integrated lines): the targets of
    train_splat.py --prefit-lines, from PSFs with no oversampled render (the training split)."""
    psf = psf.astype(np.float64)
    geo = cl.xs_geometry(psf.shape[0], 1)
    out = []
    for k in range(cl.SPIKES):
        sel = geo["far"] & (geo["ray"] == k)
        _, p = xo.fit_shared([psf[..., c][sel] for c in range(3)], geo["d"][sel], geo["r"][sel], FIT, 1)
        out.append(splat_form(p))
    return np.stack(out)


def render(module, img, ref, full, lines_override):
    """The current best on img, with the splat lines at each source replaced where
    lines_override (S, RAYS, 4) is given (None: LineMLP's)."""
    import torch
    import train_glow as tg
    import train_splat as ts
    n_levels = tp.level_count(tp.prepare(module, np.zeros(img.shape, np.float32), mips=1)[0])
    off = ts.offsets(module, n_levels)
    base, line, curve, glow = ts.split_splat(module, full, off, tg.glow_layout(module).param_count)
    mips, src, ref_t = tp.prepare(module, img, ref, mips=1)
    with torch.no_grad():
        sources, streak_src = ts.detect(module, src)
        lines, gains = ts.source_terms(module, sources, base, line, off, src.shape)
        if lines_override is not None:
            lines = lines_override(sources, lines)
        se, so = ts.splat_families(module, sources, lines, gains, base, off.profile, src.shape,
                                   curve=curve)
        b, rays = tp.glare(module, mips, src, base, "input", streak_src=streak_src, parts=True)
        h, w = src.shape[:2]
        import slangpy as spy
        fam = [module.stack_family_pass(texel=spy.grid((h, w)), out_size=spy.int2(w, h), rays=rays,
                                        params=base, offset=off.spike, family=f) for f in (0, 1)]
        frame = tg.Frame(b, fam[0], fam[1], tg.glow_chain(module, src), src, ref_t, se, so)
        return tg.forward(module, frame, base, glow, off).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    import slangpy as spy
    import torch
    from train_levels import environment

    split, bank, shape = tp.load_bank(args.run)
    K = bank["psf"].shape[1]
    _, _, gap = tp.strongest_baselines(args.run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    img, ref, pos = tp.eval_frames(args.run, split, bank, shape)["test"]
    ref = ref.astype(np.float32)
    with np.load(ROOT / psf_bank_path(args.run, cl.OVERSAMPLE)) as z:
        fine_test = z["split"] == "test"
        assert [tuple(int(v) for v in p) for p in z["pos_px"][fine_test]] == [
            tuple(int(v) for v in p) for p in pos], "the oversampled bank's test sources differ"
        fines = z["psf"][fine_test]
    with ProcessPoolExecutor() as pool:
        fits = [p for _, p in pool.map(xo.wedge_kernel, [(f, FIT) for f in fines])]
    lens = {tuple(int(v) for v in p): np.stack([splat_form(np.asarray(f[k][0])) for k in range(cl.SPIKES)])
            for p, f in zip(pos, fits)}

    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    full = torch.from_numpy(np.load(Path(run_dir(tp.EXPERIMENT, args.run, "fits", es.MODEL[0]))
                                    / f"{es.MODEL[1]}_params.npy")).cuda()

    def swap(cols):
        def override(sources, lines):
            out = lines.clone()
            for i, (x, y) in enumerate(sources[:, :2].long().cpu().numpy()):
                lp = lens.get((int(x), int(y)))
                if lp is not None:
                    out[i, :, cols] = torch.tensor(lp[:, cols], dtype=out.dtype, device=out.device)
            return out
        return override

    frames = {"model": render(module, img, ref, full, None),
              "lens offset": render(module, img, ref, full, swap([0, 1])),
              "lens width": render(module, img, ref, full, swap([2, 3])),
              "lens line": render(module, img, ref, full, swap([0, 1, 2, 3]))}
    frames["model + light (grey)"] = es.restore_rays(frames["model"], ref, pos, K, per_channel=False)
    frames["lens line + light (grey)"] = es.restore_rays(frames["lens line"], ref, pos, K, per_channel=False)
    frames["lens line + light (RGB)"] = es.restore_rays(frames["lens line"], ref, pos, K, per_channel=True)
    results = {}
    for name, f in frames.items():
        results[name] = tp.summarize(tp.window_records(f, ref, pos, size, ppd))
        s = results[name]
        print(f"{name:>26s}: {s['centre']['flip']:.4f} / {s['mid']['flip']:.4f} / {s['edge']['flip']:.4f}",
              flush=True)

    bins = ("centre", "mid", "edge")
    model_eval = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                             / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    control = all(abs(results["model"][b]["flip"] - model_eval[b]["flip"]) <= 1e-5 for b in bins)
    gains = {n: {b: results["model"][b]["flip"] - r[b]["flip"] for b in bins}
             for n, r in results.items() if n != "model"}
    singles = ("lens offset", "lens width", "model + light (grey)")
    ranking = sorted(singles, key=lambda n: -gains[n]["edge"])
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / "line_oracle_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "fit": FIT, "control": control,
        "lens_lines": {f"{k[0]},{k[1]}": v.tolist() for k, v in lens.items()},
        "results": results, "gains": gains, "edge_ranking": ranking}, indent=2))
    rows = "\n".join(f"| {n} | " + " | ".join(f"{r[b]['flip']:.4f}" for b in bins) + " | "
                     + (" | ".join(f"{gains[n][b]:+.4f}" for b in bins) if n in gains else " | ")
                     + " |" for n, r in results.items())
    report = (f"# Line parameter oracle inside {es.MODEL[1]} ({args.run})\n\n"
              f"The model with LineMLP's line parameters swapped for the lens's best-fit grey line "
              f"({FIT}) at every test source, and / or the rays' light restored per ray and radial "
              f"segment; median FLIP over the 35 windows ({size} px). Control (the model reproduces "
              f"its eval to 1e-5): **{control}**. Single fixes ranked at the edge: {ranking}.\n\n"
              "| | FLIP centre | FLIP mid | FLIP edge | gain c | gain m | gain e |\n"
              "|---|---|---|---|---|---|---|\n" + rows + "\n\n"
              "Design and predictions: decision log 2026-12-05 (line parameter oracle row).\n")
    (out_dir["report"] / "line_oracle.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
