"""Glow in-model oracle (decision log 2026-12-04, study glow_oracle).

How much could a radial glow term win inside the current best model? ray_bright's output on the
test point grid, untrained, edited around each source inside the coma split's glow mask (r >= 9 px):

    G0  control: unchanged
    G1  glow_ref:  the reference inside the mask (any change confined to the glow region)
    G2  glow_asym: + I * max(exact - sym, 0) inside the mask (the most an additive term can add)
    G3  glow_fan:  + I * F, F the best fan fit to G2's added light (the proposed basis)

exact = the 1x bank PSF; sym = ceiling.aperture_fine_psf from the 5x bank (as sym_glow).

--reference mean (the amendment, decision log 2026-12-04, after the median run failed its centre
control): sym = ceiling.aperture_mean_psf, the mean of the 14 symmetry copies, which keeps the
symmetric glow, and a symmetric/asymmetric split of the glow region:

    Gs   glow_sym: the glow mask set to I * sym (a perfect symmetric glow); Gs + the signed
         asymmetry I * (exact - sym) is G1
    G2s, G3s: G2's and G3's light added to Gs instead of G0
    symmetric part = FLIP(G0) - FLIP(Gs), asymmetric part = FLIP(Gs) - FLIP(G1)

The median's G2 / G3 are rerun in the same report for the record.

    uv run python experiments/03_train_network/glow_oracle.py --run default                    # median
    uv run python experiments/03_train_network/glow_oracle.py --run default --reference mean
    uv run python experiments/03_train_network/glow_oracle.py --run default --reference mean --glow-r1 63

--glow-r1 63 (second amendment): the mask stops at the kernel's inscribed circle, where the
rotated copies keep the glow (beyond it, rotation fills the square's corners with zeros).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import slangpy as spy

import torch

from neuralglare.paths import psf_bank_path, run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl  # puts 01_gap_study on sys.path, which train_points needs
import train_points as tp

STUDY = "glow_oracle"
GLOW_R0 = 9.0                                   # the mask starts here (sym_glow_far, ANNULUS_PX)
THETAS = np.radians(np.arange(5, 41))           # G3's fan half-width grid, 5..40 deg in 1 deg steps
DELTA_COMA = 2.18e-4                            # decision log, delta_coma (as unity_parity.py)
ORACLES = ("G0", "G1", "G2", "G3")
BINS = ("centre", "mid", "edge")
BUILD_GAIN = 0.003                              # reading (1): G3's edge gain that builds the glow
SPLAT_ORACLE_GAIN = 0.0117                      # reading (2): the splat oracle's edge gain (2026-11-30)
REFERENCES = {"median": "aperture_fine", "mean": "aperture_mean"}   # --reference: kernel, cache name
MEAN_GLOW_TOL = 0.02                            # control (k): sym_mean's axial glow light vs exact
MEAN_TOTAL_TOL = 0.005                          # control (k): each sym_mean kernel's total vs exact


def load_test(run):
    """The test frame, its reference, the source positions, intensities, field directions and
    heights, and the 1x and 5x PSFs, all in the 1x bank's test order."""
    split, bank, shape = tp.load_bank(run)
    img, ref, positions = tp.eval_frames(run, split, bank, shape)["test"]
    positions = [(int(x), int(y)) for x, y in positions]
    test = bank["split"] == "test"
    exact = bank["psf"][test].astype(np.float64)                     # (35, K, K, 3)
    field_dir = bank["field_dir"][test]                              # (35, 2), unit, y down
    field_h = bank["field_height"][test]                             # (35,)
    with np.load(ROOT / psf_bank_path(run, cl.OVERSAMPLE)) as z:
        assert int(z["oversample"]) == cl.OVERSAMPLE
        fine_test = z["split"] == "test"
        assert [tuple(int(v) for v in p) for p in z["pos_px"][fine_test]] == positions, \
            "the 5x bank's test positions differ from the 1x bank's"
        fines = z["psf"][fine_test]
    light = np.array([img[y, x] for x, y in positions], np.float64)  # (35, 3), each 1e4
    return img, ref, positions, light, exact, fines, field_dir, field_h  # ref float32, as tp scores


def model_output(run, img):
    """ray_bright's output on the test frame (float32, as tp.evaluate scores it: float64 moves FLIP
    by ~5e-7), and its eval JSON's test summary."""
    study, tag = cl.CURRENT
    base_eval = json.loads((Path(run_dir(tp.EXPERIMENT, run, "eval", study)) / f"{tag}_eval.json")
                           .read_text())
    args = base_eval["args"]
    params = torch.from_numpy(np.load(Path(run_dir(tp.EXPERIMENT, run, "fits", study))
                                      / f"{tag}_params.npy")).cuda()
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    mips, src, _ = tp.prepare(module, img, mips=args["mips"])
    with torch.no_grad():
        out = tp.glare(module, mips, src, params, tp.SPIKE_SOURCE[args["arch"]])
    return out.cpu().numpy(), base_eval["results"]["trained"]["summary"]


def sym_job(job):
    """One source's symmetric kernel: a process-pool job, (kernel name, 1x PSF, 5x PSF)."""
    name, psf, fine = job
    return getattr(cl, f"{name}_psf")(psf, fine.astype(np.float64), cl.OVERSAMPLE)


def sym_kernels(run, exact, fines, positions, reference="median"):
    """The symmetric kernel (REFERENCES) of every test source, cached in the study's fits/ (the
    rotations are slow)."""
    name = REFERENCES[reference]
    path = Path(run_dir(tp.EXPERIMENT, run, "fits", STUDY)) / f"{name}_test.npz"
    if path.exists():
        with np.load(path) as z:
            assert [tuple(p) for p in z["pos_px"].tolist()] == positions, "stale cache"
            return z["sym"]
    with ProcessPoolExecutor() as pool:
        sym = np.stack(list(pool.map(sym_job, [(name, e, f) for e, f in zip(exact, fines)])))
    np.savez(path, sym=sym, pos_px=np.array(positions, np.int32))
    return sym


def patch(x, y, K, shape):
    """(frame slices, kernel slices) of a K x K kernel centred on (x, y), cropped to the frame."""
    c, (h, w) = K // 2, shape[:2]
    y0, y1, x0, x1 = max(0, y - c), min(h, y + c + 1), max(0, x - c), min(w, x + c + 1)
    return ((slice(y0, y1), slice(x0, x1)),
            (slice(y0 - y + c, y1 - y + c), slice(x0 - x + c, x1 - x + c)))


def add_at_sources(out, positions, light, kernels):
    """out + each source's light x its kernel (K x K x 3)."""
    out = out.copy()
    for (x, y), lt, k in zip(positions, light, kernels):
        f, kk = patch(x, y, k.shape[0], out.shape)
        out[f] += lt * k[kk]
    return out


def replace_at_sources(out, ref, positions, mask):
    """out with the reference inside each source's mask (K x K bool)."""
    out = out.copy()
    for x, y in positions:
        f, kk = patch(x, y, mask.shape[0], out.shape)
        out[f] = np.where(mask[kk][..., None], ref[f], out[f])
    return out


def field_phi(K, d):
    """Each pixel's angle from the field direction d (unit, y down), in [-pi, pi): 0 = outward."""
    c = K // 2
    yy, xx = np.mgrid[:K, :K]
    a = np.arctan2(yy - c, xx - c) - np.arctan2(d[1], d[0])
    return (a + np.pi) % (2 * np.pi) - np.pi


def fan_fit(A, phi, ring, mask, thetas=THETAS):
    """The best fan F (K x K x 3) for A (K x K x 3, >= 0) and its theta: per channel, ring and
    half-plane one amplitude (closed-form least squares, >= 0 as A >= 0), theta shared by the
    channels, from the grid."""
    n = ring.max() + 1
    halves = ((mask & (np.abs(phi) < np.pi / 2), phi),                # outward, angle from 0
              (mask & (np.abs(phi) >= np.pi / 2), np.abs(phi) - np.pi))  # inward, angle from pi
    best_err, best = np.inf, None
    for th in thetas:
        F = np.zeros_like(A)
        for sel, ang in halves:
            g = np.exp(-ang[sel] ** 2 / (2 * th ** 2))
            den = np.maximum(np.bincount(ring[sel], g * g, n), 1e-300)
            for ch in range(A.shape[-1]):
                a = np.bincount(ring[sel], A[..., ch][sel] * g, n) / den
                F[..., ch][sel] = a[ring[sel]] * g
        err = ((F - A)[mask] ** 2).sum()
        if err < best_err:
            best_err, best = err, (F, float(th))
    return best


def round_fit(A, ring, mask):
    """The best round kernel R (K x K x 3) for A inside the mask: per channel and integer ring one
    amplitude, the ring's mean (closed-form least squares; >= 0 as A >= 0). The shortfall
    oracle's symmetric basis (decision log 2026-12-04, re-plan)."""
    n = ring.max() + 1
    count = np.maximum(np.bincount(ring[mask], minlength=n), 1)
    R = np.zeros_like(A)
    for ch in range(A.shape[-1]):
        a = np.bincount(ring[mask], A[..., ch][mask], n) / count
        R[..., ch][mask] = a[ring[mask]]
    return R


def crop_at_sources(frame, positions, K):
    """Each source's K x K patch of a frame (35, K, K, 3); every test patch lies inside the frame."""
    patches = []
    for x, y in positions:
        f, _ = patch(x, y, K, frame.shape)
        assert f[0].stop - f[0].start == K and f[1].stop - f[1].start == K, "patch leaves the frame"
        patches.append(frame[f].astype(np.float64))
    return np.stack(patches)


def asymmetry(exact, sym, glow, field_dir, ring):
    """G2's kernels (the positive part of exact - sym inside the mask), their best fans and
    the fans' thetas."""
    K = exact.shape[1]
    excess = np.maximum(exact - sym, 0) * glow[None, :, :, None]
    fans, thetas = [], []
    for A, d in zip(excess, field_dir):
        F, th = fan_fit(A, field_phi(K, d), ring, glow)
        fans.append(F)
        thetas.append(th)
    return excess, np.stack(fans), thetas


LABELS = {"G0": "G0: ray_bright (control)",
          "G1": "G1: reference in the glow mask",
          "G2": "G2: + the lens's asymmetric excess",
          "G3": "G3: + its best fan fit",
          "G2_median": "G2, median reference (record)",
          "G3_median": "G3, median reference (record)",
          "Gs": "Gs: symmetric glow (I x sym_mean in the mask)",
          "G2s": "G2s: Gs + the asymmetric excess",
          "G3s": "G3s: Gs + its best fan fit",
          "S1": "S1: reference in the glow mask",
          "S2": "S2: + the model's shortfall",
          "S3": "S3: + its best fan fit",
          "S4": "S4: + its best round fit",
          "S3_log": "S3_log: + its best fan, log-space fit",
          "S4_log": "S4_log: + its best round, log-space fit"}
AXIAL_FAN_TOL = 0.0005                          # shortfall: S3's gain over S4 at the axial source
SHAPE_MARGIN = 0.002                            # shortfall reading (2): S3 over S4 at the edge
LOG_LR = 0.05                                   # --fit log: Adam on ln a (decision log 2026-12-04)
LOG_STEPS = 500
FIT_EPS = cl.XS_FIT_EPS                         # the log loss's eps as a share of the source (EPS / I)


def mask_log_loss(exact, base, F, mask):
    """The training loss inside the mask: sum over its pixels and channels of
    |ln(base + F + e) - ln(exact + e)|, base (the model, as a share of the source) clipped at 0."""
    m = np.maximum(base[mask], 0)
    return float(np.abs(np.log(m + F[mask] + FIT_EPS) - np.log(exact[mask] + FIT_EPS)).sum())


def log_fit(exact, base, g, group, ring, mask, a0):
    """Amplitudes a > 0 minimising mask_log_loss for F = a[c, group, ring, channel] * g[c], one
    independent fit per candidate c (a fan's theta). g: (C, P) basis weights of the mask's P
    pixels; group: (P,) each pixel's group (a fan's half-plane); a0: (C, groups, rings, 3), the
    start (the squared-error fit). Adam on ln a, CPU float64; each candidate's best iterate is
    kept, the start included, so no candidate ends above its start. Returns (C, P, 3) kernels and
    (C,) losses."""
    t = torch.from_numpy(np.ascontiguousarray(exact[mask], np.float64))
    m = torch.from_numpy(np.ascontiguousarray(np.maximum(base[mask], 0), np.float64))
    gt = torch.from_numpy(np.ascontiguousarray(g, np.float64))[..., None]
    grp = torch.from_numpy(group.astype(np.int64))
    rng = torch.from_numpy(ring[mask].astype(np.int64))
    target = torch.log(t + FIT_EPS)
    la = torch.log(torch.from_numpy(a0).clamp_min(1e-30)).requires_grad_()

    def losses(la):
        return (torch.log(m + la.exp()[:, grp, rng, :] * gt + FIT_EPS) - target).abs().sum((1, 2))

    optimizer = torch.optim.Adam([la], lr=LOG_LR)
    best, best_la = None, la.detach().clone()
    for _ in range(LOG_STEPS + 1):
        optimizer.zero_grad()
        cur = losses(la)
        with torch.no_grad():
            better = cur.detach() if best is None else torch.minimum(best, cur.detach())
            take = cur.detach() <= better
            best_la[take] = la.detach()[take]
            best = better
        cur.sum().backward()
        optimizer.step()
    with torch.no_grad():
        F = best_la.exp()[:, grp, rng, :] * gt
        return F.numpy(), losses(best_la).numpy()


def fan_fit_log(exact, base, S, phi, ring, mask, thetas=THETAS):
    """The fan (fan_fit's basis) minimising the training loss: started from the squared-error
    fit to the shortfall S at every theta, theta chosen by the loss. Returns (F, theta, loss)."""
    n = ring.max() + 1
    p = phi[mask]
    half = (np.abs(p) >= np.pi / 2).astype(np.int64)                 # 0 outward, 1 inward
    ang = np.where(half == 0, p, np.abs(p) - np.pi)
    g = np.exp(-ang[None] ** 2 / (2 * thetas[:, None] ** 2))          # (T, P)
    idx = half * n + ring[mask]
    a0 = np.zeros((len(thetas), 2, n, 3))
    for c in range(len(thetas)):
        den = np.maximum(np.bincount(idx, g[c] ** 2, 2 * n), 1e-300)
        for ch in range(3):
            a0[c, :, :, ch] = (np.bincount(idx, S[mask][:, ch] * g[c], 2 * n) / den).reshape(2, n)
    F, loss = log_fit(exact, base, g, half, ring, mask, a0)
    c = int(np.argmin(loss))
    out = np.zeros_like(exact)
    out[mask] = F[c]
    return out, float(thetas[c]), float(loss[c])


def round_fit_log(exact, base, S, ring, mask):
    """The round kernel (round_fit's basis) minimising the training loss, started from the ring
    means of the shortfall S. Returns (R, loss)."""
    n = ring.max() + 1
    count = np.maximum(np.bincount(ring[mask], minlength=n), 1)
    a0 = np.stack([np.bincount(ring[mask], S[mask][:, ch], n) / count for ch in range(3)], -1)
    P = int(mask.sum())
    F, loss = log_fit(exact, base, np.ones((1, P)), np.zeros(P, np.int64), ring, mask,
                      a0[None, None])
    out = np.zeros_like(exact)
    out[mask] = F[0]
    return out, float(loss[0])


def shortfall_main(args, ref, positions, light, exact, field_dir, field_h, glow, ring, size, ppd,
                   out, base_summary):
    """The shortfall fan oracle (decision log 2026-12-04, re-plan): fan and round terms fitted to
    what the model lacks, S = max(exact - G0 / I, 0) in the glow mask. No symmetric reference.
    --fit log adds the same bases fitted with the training loss (S3_log, S4_log)."""
    K = exact.shape[1]
    log_mode = args.fit == "log"
    base = crop_at_sources(out, positions, K) / light[:, None, None, :]
    shortfall = np.maximum(exact - base, 0) * glow[None, :, :, None]
    fans, thetas = [], []
    for A, d in zip(shortfall, field_dir):
        F, th = fan_fit(A, field_phi(K, d), ring, glow)
        fans.append(F)
        thetas.append(th)
    fans = np.stack(fans)
    rounds = np.stack([round_fit(A, ring, glow) for A in shortfall])
    kernels = {"S2": shortfall, "S3": fans, "S4": rounds}
    log_losses, thetas_log = None, None
    if log_mode:
        fans_log, rounds_log, thetas_log = [], [], []
        log_losses = {n: [] for n in ("S3", "S4", "S3_log", "S4_log")}
        for i, d in enumerate(field_dir):
            F, th, lf = fan_fit_log(exact[i], base[i], shortfall[i], field_phi(K, d), ring, glow)
            R, lr_ = round_fit_log(exact[i], base[i], shortfall[i], ring, glow)
            fans_log.append(F)
            rounds_log.append(R)
            thetas_log.append(th)
            log_losses["S3"].append(mask_log_loss(exact[i], base[i], fans[i], glow))
            log_losses["S4"].append(mask_log_loss(exact[i], base[i], rounds[i], glow))
            log_losses["S3_log"].append(lf)
            log_losses["S4_log"].append(lr_)
            print(f"log fit {i + 1}/{len(field_dir)}: H {field_h[i]:.2f}, theta "
                  f"{np.degrees(thetas[i]):.0f} -> {np.degrees(th):.0f}, fan loss "
                  f"{log_losses['S3'][-1]:.1f} -> {lf:.1f}, round {log_losses['S4'][-1]:.1f} -> "
                  f"{lr_:.1f}", flush=True)
        kernels.update({"S3_log": np.stack(fans_log), "S4_log": np.stack(rounds_log)})
    for name, k in kernels.items():
        assert (k >= 0).all(), f"{name} would remove light"

    frames = {"G0": out, "S1": replace_at_sources(out, ref, positions, glow)}
    frames.update({n: add_at_sources(out, positions, light, k) for n, k in kernels.items()})
    results = {}
    for name, frame in frames.items():
        records = tp.window_records(frame, ref, positions, size, ppd)
        results[name] = {"summary": tp.summarize(records), "records": records}
        print(f"{name}: FLIP " + " / ".join(f"{results[name]['summary'][b]['flip']:.4f}"
                                            for b in BINS), flush=True)

    def flip(name, b="edge"):
        return results[name]["summary"][b]["flip"]

    i0 = int(np.argmin(field_h))

    def axial(fan, rnd):
        return results[rnd]["records"][i0]["flip"] - results[fan]["records"][i0]["flip"]

    g0_diff = max(abs(flip("G0", b) - base_summary[b]["flip"]) for b in BINS)
    controls = {"g0_max_diff": g0_diff, "g0_reproduces": g0_diff < 1e-5,
                "axial_H": float(field_h[i0]), "axial_fan_over_round": axial("S3", "S4"),
                "axial_ok": axial("S3", "S4") <= AXIAL_FAN_TOL}
    gain = {n: flip("G0") - flip(n) for n in frames}
    split = None
    if not log_mode:
        ranked = controls["g0_reproduces"] and controls["axial_ok"]
        answers = {"worth_building": gain["S3"] >= BUILD_GAIN,
                   "shape_matters": gain["S3"] - gain["S4"] >= SHAPE_MARGIN,
                   "before_rays": gain["S3"] >= SPLAT_ORACLE_GAIN / 2,
                   "basis_ok": gain["S3"] >= 0.5 * gain["S2"]}
    else:
        # the squared-error oracles reproduce the shortfall run, and the log fits never end above
        # the squared-error fits in the training loss (by construction: their start is kept)
        prev_path = Path(run_dir(tp.EXPERIMENT, args.run, "eval", STUDY)) / (
            "glow_oracle_shortfall" + ("" if args.glow_r1 is None else f"_r{args.glow_r1:g}")
            + "_eval.json")
        prev = json.loads(prev_path.read_text())["results"] if prev_path.exists() else {}
        controls["l2_reproduces"] = bool(prev) and all(
            results[n]["summary"] == prev[n]["summary"] for n in ("S1", "S2", "S3", "S4"))
        controls["log_never_worse"] = all(
            lo <= hi * (1 + 1e-9) + 1e-9 for k in ("S3", "S4")
            for lo, hi in zip(log_losses[f"{k}_log"], log_losses[k]))
        controls["axial_log_fan_over_round"] = axial("S3_log", "S4_log")
        controls["axial_log_ok"] = axial("S3_log", "S4_log") <= AXIAL_FAN_TOL
        ranked = all(controls[k] for k in ("g0_reproduces", "l2_reproduces", "log_never_worse",
                                           "axial_log_ok"))
        split = {"objective": flip("S3") - flip("S3_log"), "basis": flip("S3_log") - flip("S2")}
        answers = {"fan_stands": gain["S3_log"] >= 0.5 * gain["S2"],
                   "shape_matters": gain["S3_log"] - gain["S4_log"] >= SHAPE_MARGIN,
                   "before_rays": gain["S3_log"] >= SPLAT_ORACLE_GAIN / 2}
    print(f"controls: {controls}", flush=True)
    if not ranked:
        answers = None
    per_source = [{"H": rec["H"], **{n: results["G0"]["records"][i]["flip"]
                                     - results[n]["records"][i]["flip"] for n in kernels}}
                  for i, rec in enumerate(results["G0"]["records"])]
    added = {n: [float((lt * k).sum() / lt.sum()) for lt, k in zip(light, ks)]
             for n, ks in kernels.items()}

    suffix = ("_shortfall" + ("" if args.glow_r1 is None else f"_r{args.glow_r1:g}")
              + ("_log" if log_mode else ""))
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / f"glow_oracle{suffix}_eval.json").write_text(json.dumps({
        "base": cl.CURRENT, "target": "shortfall", "fit": args.fit, "glow_r0": GLOW_R0,
        "glow_r1": args.glow_r1, "delta_coma": DELTA_COMA,
        "log_fit": {"lr": LOG_LR, "steps": LOG_STEPS, "eps": FIT_EPS} if log_mode else None,
        "results": results, "edge_gain": gain, "split": split, "controls": controls,
        "answers": answers, "per_source_gain": per_source,
        "theta_deg": [{"H": float(h), "theta": float(np.degrees(t))} for h, t in zip(field_h, thetas)],
        "theta_log_deg": None if thetas_log is None else [
            {"H": float(h), "theta": float(np.degrees(t))} for h, t in zip(field_h, thetas_log)],
        "mask_log_loss": log_losses, "added_share": added}, indent=2))
    mask_text = "r >= 9 px" if args.glow_r1 is None else f"9 <= r < {args.glow_r1:g} px"
    fan_round = ("S3", "S4") if not log_mode else ("S3_log", "S4_log")
    report = (f"# Glow shortfall fan oracle ({args.run}, glow mask {mask_text}, {args.fit} fit)\n\n"
              f"{tp.table([(LABELS[n], results[n]['summary']) for n in frames])}\n\n"
              "Edge gain over ray_bright: " + ", ".join(f"{n} {gain[n]:+.4f}" for n in frames
                                                         if n != "G0")
              + f"; fan over round ({fan_round[0]} - {fan_round[1]}) "
              + f"{gain[fan_round[0]] - gain[fan_round[1]]:+.4f}"
              + ("" if split is None else "\n\nSplit at the edge: " + ", ".join(
                  f"{k} {v:+.4f}" for k, v in split.items()))
              + f"\n\nControls: {controls}\n\nAnswers: "
              + (str(answers) if ranked else "not ranked: a control failed")
              + "\n\nDesign: decision log 2026-12-04 (re-plan"
              + (", log-space fit" if log_mode else "") + ").\n")
    (out_dir["report"] / f"glow_oracle{suffix}.md").write_text(report)
    print("\n" + report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--reference", choices=tuple(REFERENCES), default="median",
                    help="the symmetric reference: median (aperture_fine, the first run) or mean "
                         "(aperture_mean, the amendment with the Gs split; decision log 2026-12-04)")
    ap.add_argument("--target", choices=("symmetric", "shortfall"), default="symmetric",
                    help="symmetric: the asymmetry against a rotated reference (the earlier runs); "
                         "shortfall: fan and round terms fitted to the model's own shortfall, no "
                         "reference (re-plan, decision log 2026-12-04)")
    ap.add_argument("--fit", choices=("l2", "log"), default="l2",
                    help="--target shortfall: l2, the closed-form squared-error fits; log, also the "
                         "same bases fitted with the training loss (decision log 2026-12-04)")
    ap.add_argument("--glow-r1", type=float, default=None,
                    help="the glow mask stops below this radius (px); 63 = the kernel's inscribed "
                         "circle, beyond which rotation loses the corners (second amendment, "
                         "decision log 2026-12-04). Default: no cut, as the earlier runs")
    args = ap.parse_args()
    mean = args.reference == "mean"
    img, ref, positions, light, exact, fines, field_dir, field_h = load_test(args.run)
    gap = tp.strongest_baselines(args.run)[2]
    size, ppd = gap["window_px"], gap["flip_ppd"]
    K = exact.shape[1]
    yy, xx = np.mgrid[:K, :K]
    r = np.hypot(xx - K // 2, yy - K // 2)
    glow = cl.coma_masks(K)["glow"] & (r >= GLOW_R0)
    if args.glow_r1 is not None:
        assert args.glow_r1 <= K // 2, "past the inscribed circle, rotation loses the corners"
        glow &= r < args.glow_r1
    ring = np.rint(r).astype(int)

    # control: the exact kernels placed at the sources rebuild the reference
    placed = add_at_sources(np.zeros(ref.shape), positions, light, exact)
    assert np.allclose(placed, ref, rtol=1e-3, atol=tp.EPS), \
        f"exact kernels don't rebuild the reference: max |diff| {np.abs(placed - ref).max():.3e}"

    out, base_summary = model_output(args.run, img)
    if args.target == "shortfall":
        return shortfall_main(args, ref, positions, light, exact, field_dir, field_h, glow, ring,
                              size, ppd, out, base_summary)
    excess, fans, thetas = asymmetry(exact, sym_kernels(args.run, exact, fines, positions, "median"),
                                     glow, field_dir, ring)
    frames = {"G0": out,
              "G1": replace_at_sources(out, ref, positions, glow),
              "G2": add_at_sources(out, positions, light, excess),
              "G3": add_at_sources(out, positions, light, fans)}
    kernel = None
    if mean:
        sym = sym_kernels(args.run, exact, fines, positions, "mean")
        # control (k), before any FLIP: the mean keeps the axial glow and each kernel's light
        i0 = int(np.argmin(field_h))
        glow_ratio = sym[i0][glow].sum(0) / exact[i0][glow].sum(0)
        total_ratio = sym.sum((1, 2)) / exact.sum((1, 2))            # (35, 3)
        kernel = {"axial_H": float(field_h[i0]), "axial_glow_ratio": glow_ratio.tolist(),
                  "total_ratio_min": float(total_ratio.min()),
                  "total_ratio_max": float(total_ratio.max()),
                  "glow_ok": bool(np.all(np.abs(glow_ratio - 1) < MEAN_GLOW_TOL)),
                  "total_ok": bool(np.all(np.abs(total_ratio - 1) < MEAN_TOTAL_TOL))}
        print(f"kernel control: {kernel}", flush=True)
        frames["G2_median"], frames["G3_median"] = frames.pop("G2"), frames.pop("G3")
        excess, fans, thetas = asymmetry(exact, sym, glow, field_dir, ring)
        gs = replace_at_sources(out, add_at_sources(np.zeros(ref.shape), positions, light, sym),
                                positions, glow)
        signed = add_at_sources(gs, positions, light, (exact - sym) * glow[None, :, :, None])
        assert np.allclose(signed, frames["G1"], rtol=1e-3, atol=tp.EPS), \
            "Gs plus the signed asymmetry isn't G1"
        frames.update({"Gs": gs,
                       "G2": add_at_sources(out, positions, light, excess),
                       "G3": add_at_sources(out, positions, light, fans),
                       "G2s": add_at_sources(gs, positions, light, excess),
                       "G3s": add_at_sources(gs, positions, light, fans)})

    results = {}
    for name, frame in frames.items():
        records = tp.window_records(frame, ref, positions, size, ppd)
        results[name] = {"summary": tp.summarize(records), "records": records}
        print(f"{name}: FLIP " + " / ".join(f"{results[name]['summary'][b]['flip']:.4f}"
                                            for b in BINS), flush=True)

    def flip(name, b="edge"):
        return results[name]["summary"][b]["flip"]

    # controls, recorded rather than asserted, so a failing run is kept (as ceiling.py's validity):
    # G0 is ray_bright's scored run. Not bit-exact: its eval JSON (2026-11-19) predates the ray
    # stack (efficiency step 1c, 2026-11-24), which sums the rays in another order (~5e-7)
    g0_diff = max(abs(flip("G0", b) - base_summary[b]["flip"]) for b in BINS)
    # no glow below H ~ 0.5: what's added leaves the centre bin alone, from G0 or from Gs
    bases = {"G2": "G0", "G3": "G0"} | ({"G1": "Gs", "G2s": "Gs", "G3s": "Gs"} if mean else {})
    centre_moved = {n: abs(flip(n, "centre") - flip(b, "centre")) for n, b in bases.items()}
    controls = {"g0_max_diff": g0_diff, "g0_reproduces": g0_diff < 1e-5,
                "centre_moved": centre_moved,
                "centre_still": all(v < DELTA_COMA for v in centre_moved.values())}
    if kernel is not None:
        controls["kernel"] = kernel
    print(f"controls: {controls}", flush=True)
    ranked = (controls["g0_reproduces"] and controls["centre_still"]
              and (kernel is None or (kernel["glow_ok"] and kernel["total_ok"])))

    gain = {n: flip("G0") - flip(n) for n in frames}
    split = None
    if not mean:
        answers = {"worth_building": gain["G3"] >= BUILD_GAIN,
                   "before_rays": gain["G3"] >= SPLAT_ORACLE_GAIN / 2,
                   "mostly_symmetric": (flip("G2") - flip("G1")) > gain["G2"],
                   "basis_ok": gain["G3"] >= 0.5 * gain["G2"]}
    else:
        split = {"symmetric": flip("G0") - flip("Gs"), "asymmetric": flip("Gs") - flip("G1"),
                 "G2s_over_Gs": flip("Gs") - flip("G2s"), "G3s_over_Gs": flip("Gs") - flip("G3s")}
        answers = {"halo_first": split["symmetric"] > split["asymmetric"],
                   "worth_building": split["G3s_over_Gs"] >= BUILD_GAIN,
                   "before_rays": gain["G3"] >= SPLAT_ORACLE_GAIN / 2,
                   "basis_ok": split["G3s_over_Gs"] >= 0.5 * split["G2s_over_Gs"]}
    if not ranked:
        answers = None
    hs = [rec["H"] for rec in results["G0"]["records"]]
    added = {n: [float((lt * k).sum() / lt.sum()) for lt, k in zip(light, ks)]
             for n, ks in (("G2", excess), ("G3", fans))}

    suffix = ("_mean" if mean else "") + ("" if args.glow_r1 is None else f"_r{args.glow_r1:g}")
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    (out_dir["eval"] / f"glow_oracle{suffix}_eval.json").write_text(json.dumps({
        "base": cl.CURRENT, "reference": args.reference, "glow_r0": GLOW_R0,
        "glow_r1": args.glow_r1,
        "delta_coma": DELTA_COMA, "results": results, "edge_gain": gain, "split": split,
        "controls": controls, "answers": answers,
        "theta_deg": [{"H": h, "theta": float(np.degrees(t))} for h, t in zip(hs, thetas)],
        "added_share": added}, indent=2))
    rows = [(LABELS[n], results[n]["summary"]) for n in frames]
    mask_text = "r >= 9 px" if args.glow_r1 is None else f"9 <= r < {args.glow_r1:g} px"
    report = (f"# Glow in-model oracle ({args.run}, {args.reference} reference, glow mask "
              f"{mask_text})\n\n"
              f"{tp.table(rows)}\n\n"
              "Edge gain over ray_bright: " + ", ".join(f"{n} {gain[n]:+.4f}" for n in frames
                                                         if n != "G0")
              + ("" if split is None else "\n\nSplit at the edge: " + ", ".join(
                  f"{k} {v:+.4f}" for k, v in split.items()))
              + f"\n\nControls: {controls}\n\nAnswers: "
              + (str(answers) if ranked else "not ranked: a control failed")
              + "\n\nDesign: decision log 2026-12-04.\n")
    (out_dir["report"] / f"glow_oracle{suffix}.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
