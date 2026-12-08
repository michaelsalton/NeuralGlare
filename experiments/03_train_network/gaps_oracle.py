"""gaps_mid oracle (decision log 2026-12-07, gaps_mid oracle design row): is the error between the
rays at 32-63 px a glow of the wrong shape, or a haze around each ray the model doesn't spread?

The current best's output on the test point grid (error_split.model_output, model
current_best.CURRENT_BEST) gets an additive term in each test source's support outside the core
(EDIT_R[0] <= r < EDIT_R[1] px, the ray band included), fitted per source to the reference in
log space, and the frame is re-scored on the point grid. Families (r px from the source, psi the
angle to the field direction, d_k the distance across ray k on its half-line, rays at k pi / 7):

    R      round halo   A_c (r / R0)^q
    F      fan          A_(s,c) (r / R0)^q exp(-psi_s^2 / 2 theta^2), s = outward / inward half
    Hz     ray haze     sum_k A_c (r / R0)^q exp(-d_k^2 / 2 sigma(r)^2), sigma = sigma0 (r / R0)^p
    Hz+R   both

Fit: sum over the fit pixels (the edit region without the ray centres, d_k <= CENTRE_PX) and
channels of |ln(eps + model + term) - ln(eps + ref)|, eps = train_points.EPS (the training
loss's form, as glow_oracle.py --fit log), Adam (LR, STEPS) on CPU float64 from a few starts per
family, the best iterate kept; a fit that ends above the model's own loss is dropped (term 0).
Also: the pastes of gaps_mid and of all gaps, NP (the light per channel restored in each cell of
gaps_mid: distance from the ray x angle sector x radius), the gain split (each frame re-scored
with the reference pasted per region) and the fitted parameters.

    uv run python experiments/03_train_network/gaps_oracle.py --run default

Writes outputs/03_train_network/<run>/gaps_mid/{eval,report}/gaps_oracle.*
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import slangpy as spy
import torch

from neuralglare.io import luminance
from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl
import error_split as es
import train_points as tp  # puts 02_slang_plumbing on sys.path
from train_levels import environment

STUDY = "gaps_mid"
EDIT_R = (cl.ANNULUS_PX, 63.0)          # px: the edit region outside the core
R0 = 32.0                               # px: the radial power laws' pivot
CENTRE_PX = 1.0                         # px across a ray: left out of the fit (the haze's line)
SIGMA_FLOOR = 0.3                       # px, added in quadrature: no sub-pixel haze
LR, STEPS = 0.05, 500                   # glow_oracle.py's log fit (LOG_LR, LOG_STEPS)
THETA0 = (10.0, 20.0, 35.0)             # F: starting fan half-widths (deg)
SIGMA0 = (1.5, 3.0, 6.0)                # Hz: starting haze widths at R0 (px)
FAMILIES = ("R", "F", "Hz", "Hz+R")
N_PARAMS = {"R": 4, "F": 8, "Hz": 6, "Hz+R": 10}
NP_DIST = (2.0, 4.0, 8.0)               # NP / split: distance from the ray bands (px)
NP_R = (32.0, 48.0, 63.0)               # NP: radius bands of gaps_mid
SECTOR_DEG = (30.0, 150.0)              # out |psi| < 30, side, in |psi| > 150
GATE = 0.0022                           # the best smooth family's edge gain (10 delta_coma)
CHOICE_MARGIN = 0.0005
CONTROL_TOL = 1e-5
SPLIT = ("gaps_mid", "gaps_near", "gaps_corner", "rays", "annulus")
BINS = ("centre", "mid", "edge")
ONSET_H = 0.6                           # watched: the glow's onset, inside the mid bin


def geometry(K):
    """About the centre pixel of a K x K support: radius, angle, distance to each of the 14 ray
    half-lines (inf behind a ray's source), the edit and fit masks, the error split's regions and
    the NP cells' distance / radius labels."""
    c = K // 2
    y, x = np.mgrid[:K, :K]
    dx, dy = x - c, y - c
    r = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    ang = np.angle(np.exp(1j * (phi[..., None] - np.arange(cl.SPIKES) * np.pi / 7)))
    dk = np.where(np.abs(ang) < np.pi / 2, r[..., None] * np.abs(np.sin(ang)), np.inf)   # (K, K, 14)
    m = cl.coma_masks(K, cl.RAY_HALF_WIDTH_PX)
    edit = ~m["core"] & (r >= EDIT_R[0]) & (r < EDIT_R[1])
    reg = es.regions(K, cl.RAY_HALF_WIDTH_PX)
    dmin = dk.min(-1)
    return {"r": r, "phi": phi, "dk": dk, "dmin": dmin, "edit": edit, "fit": edit & (dmin > CENTRE_PX),
            "centre": edit & (dmin <= CENTRE_PX), "regions": reg,
            "dist": np.digitize(dmin, NP_DIST) - 1, "rband": np.digitize(r, NP_R) - 1}


# ------------------------------------------------------------------------------- the families
def theta_of(raw):
    return np.radians(1.0) + np.radians(89.0) * torch.sigmoid(raw)


def term(fam, p, t):
    """The family's added light (P, 3) at the pixels t (torch tensors r, psi, dk) for its flat
    parameters p."""
    rn = t["r"] / R0
    if fam == "R":
        return p[0:3].exp()[None] * rn[:, None] ** p[3]
    if fam == "F":
        theta, q = theta_of(p[0]), p[1]
        inward = t["psi"].abs() >= np.pi / 2
        ang = torch.where(inward, t["psi"].abs() - np.pi, t["psi"])
        g = torch.exp(-ang ** 2 / (2 * theta ** 2)) * rn ** q
        a = torch.where(inward[:, None], p[5:8].exp()[None], p[2:5].exp()[None])
        return a * g[:, None]
    if fam == "Hz":
        sigma2 = (p[0].exp() * rn ** p[1]) ** 2 + SIGMA_FLOOR ** 2
        g = torch.exp(-t["dk"] ** 2 / (2 * sigma2[:, None])).sum(1) * rn ** p[2]
        return p[3:6].exp()[None] * g[:, None]
    assert fam == "Hz+R"
    return term("Hz", p[:6], t) + term("R", p[6:], t)


def starts(fam, s):
    """Starting parameter vectors: s (3,) the mean positive shortfall per channel."""
    la = np.log(np.maximum(0.5 * s, 1e-30))
    if fam == "R":
        return [np.concatenate([la, [-1.0]])]
    if fam == "F":
        return [np.concatenate([[float(torch.logit(torch.tensor((np.radians(t) - np.radians(1)) / np.radians(89)))),
                                 -1.0], la, la - 1.0]) for t in THETA0]
    if fam == "Hz":
        return [np.concatenate([[np.log(s0), 0.5, -1.0], la]) for s0 in SIGMA0]
    raise ValueError(fam)


def fit(fam, model, ref, t, p0s):
    """Adam on the log loss from each start, the best iterate kept. Returns (params, loss, the
    model's own loss)."""
    m = torch.from_numpy(np.maximum(model, 0).astype(np.float64))
    target = torch.log(torch.from_numpy(ref.astype(np.float64)) + tp.EPS)
    own = float((torch.log(m + tp.EPS) - target).abs().sum())
    best_p, best = None, np.inf
    for p0 in p0s:
        p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([p], lr=LR)
        for _ in range(STEPS + 1):
            opt.zero_grad()
            loss = (torch.log(m + term(fam, p, t) + tp.EPS) - target).abs().sum()
            if torch.isfinite(loss) and loss.item() < best:
                best, best_p = loss.item(), p.detach().clone().numpy()
            loss.backward()
            opt.step()
    return best_p, best, own


def describe(fam, p):
    """Readable parameters."""
    if fam == "R":
        return {"q": p[3], "A": np.exp(p[0:3]).tolist()}
    if fam == "F":
        return {"theta_deg": float(np.degrees(theta_of(torch.tensor(p[0])).item())), "q": p[1],
                "A_out": np.exp(p[2:5]).tolist(), "A_in": np.exp(p[5:8]).tolist()}
    if fam == "Hz":
        return {"sigma0": float(np.exp(p[0])), "p": p[1], "q": p[2], "A": np.exp(p[3:6]).tolist()}
    return {**describe("Hz", p[:6]), "R": describe("R", p[6:])}


# ------------------------------------------------------------------------------ per source
def crops(out, ref, pos, K):
    """Per test source: the support's slices into the frame and into the K x K geometry."""
    h, w = out.shape[:2]
    c = K // 2
    for px, py in pos:
        x0, y0 = int(px) - c, int(py) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        yield (px, py), (slice(fy0, fy1), slice(fx0, fx1)), (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))


def field_psi(px, py, w, h, phi):
    f = np.array([px + 0.5 - w / 2, py + 0.5 - h / 2])
    return np.angle(np.exp(1j * (phi - np.arctan2(f[1], f[0]))))


def run_families(out, ref, pos, geo, K):
    """Every family fitted at every test source: {fam: (frame, per-source info)}."""
    h, w = out.shape[:2]
    frames = {f: out.copy() for f in FAMILIES}
    info = {f: {} for f in FAMILIES}
    t0 = time.perf_counter()
    for i, ((px, py), fs, gs) in enumerate(crops(out, ref, pos, K)):
        o, e = out[fs], ref[fs]
        psi = field_psi(px, py, w, h, geo["phi"][gs])
        H = tp.field_height(px, py, w, h)
        sel = {k: geo[k][gs] for k in ("fit", "edit", "centre")}

        def tensors(mask, gs=gs, psi=psi):
            return {"r": torch.from_numpy(geo["r"][gs][mask].astype(np.float64)),
                    "psi": torch.from_numpy(psi[mask].astype(np.float64)),
                    "dk": torch.from_numpy(np.minimum(geo["dk"][gs][mask], 1e6).astype(np.float64))}
        tf, te = tensors(sel["fit"]), tensors(sel["edit"])
        s = np.maximum(e[sel["fit"]] - np.maximum(o[sel["fit"]], 0), 0).mean(0)
        fitted = {}
        for fam in FAMILIES:
            p0s = (starts(fam, s) if fam != "Hz+R" else
                   [np.concatenate([fitted["Hz"][0] if fitted["Hz"][0] is not None else starts("Hz", s)[1],
                                    starts("R", s)[0]])])
            p, loss, own = fit(fam, o[sel["fit"]], e[sel["fit"]], tf, p0s)
            keep = p is not None and loss < own
            fitted[fam] = (p if keep else None, loss, own)
            add = np.zeros_like(o)
            if keep:
                with torch.no_grad():
                    add[sel["edit"]] = term(fam, torch.from_numpy(p), te).numpy()
                    centre_add = term(fam, torch.from_numpy(p), tensors(sel["centre"])).numpy().sum(0)
            frames[fam][fs] = o + add
            total = luminance(e.sum((0, 1))[None])[0]
            info[fam][(int(px), int(py))] = {
                "H": H, "kept": bool(keep), "loss": loss, "own_loss": own,
                "params": describe(fam, p) if keep else None,
                "added_share": float(luminance(add.sum((0, 1))[None])[0] / total),
                "centre_share": float(luminance(centre_add[None])[0]
                                      / max(luminance(add.sum((0, 1))[None])[0], 1e-30)) if keep else 0.0}
        print(f"source {i + 1}/{len(pos)} H {H:.2f}: " + "  ".join(
            f"{f} {1 - fitted[f][1] / fitted[f][2]:+.1%}" for f in FAMILIES)
            + f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
    return frames, info


def np_restore(out, ref, pos, geo, K):
    """NP: gaps_mid's light per channel restored in each (distance x sector x radius) cell."""
    h, w = out.shape[:2]
    res = out.copy()
    gm = geo["regions"]["gaps_mid"]
    lo, hi = np.radians(SECTOR_DEG)
    for (px, py), fs, gs in crops(out, ref, pos, K):
        psi = np.abs(field_psi(px, py, w, h, geo["phi"][gs]))
        sector = np.where(psi < lo, 0, np.where(psi > hi, 2, 1))
        groups = (geo["dist"][gs] * 3 + sector) * len(NP_R) + geo["rband"][gs]
        res[fs] = cl.restore_ray_light(res[fs], ref[fs], gm[gs], groups)
    return res


def param_summary(info, w, h):
    """Medians of the fitted parameters per H bin (kept fits only)."""
    out = {}
    for name, lo, hi in tp.BINS:
        ps = [v["params"] for v in info.values() if lo <= v["H"] < hi and v["kept"]]
        if not ps:
            continue
        flat = {}
        for p in ps:
            for k, v in p.items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        flat.setdefault(f"R.{k2}", []).append(np.mean(v2) if isinstance(v2, list) else v2)
                else:
                    flat.setdefault(k, []).append(np.mean(v) if isinstance(v, list) else v)
        out[name] = {k: float(np.median(v)) for k, v in flat.items()}
        out[name]["kept"] = len(ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    torch.manual_seed(0)
    split, bank, shape = tp.load_bank(args.run)
    K = bank["psf"].shape[1]
    _, _, gap = tp.strongest_baselines(args.run)
    size, ppd = gap["window_px"], gap["flip_ppd"]
    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")
    img, ref, pos = tp.eval_frames(args.run, split, bank, shape)["test"]
    ref = ref.astype(np.float32)
    out = es.model_output(module, args.run, img, ref)
    h, w = out.shape[:2]
    geo = geometry(K)

    def score(frame):
        return tp.window_records(frame, ref, pos, size, ppd)

    base_rec = score(out)
    base = tp.summarize(base_rec)
    saved = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                        / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    control = all(abs(base[b]["flip"] - saved[b]["flip"]) <= CONTROL_TOL for b in BINS)
    print(f"control (the model reproduces its eval): {control}", flush=True)

    frames, info = run_families(out, ref, pos, geo, K)
    frames["NP"] = np_restore(out, ref, pos, geo, K)
    frames["paste gaps_mid"] = es.paste(out, ref, pos, geo["regions"]["gaps_mid"], K)
    frames["paste gaps"] = es.paste(out, ref, pos, geo["regions"]["gaps"], K)

    results, gains, records = {"model": base}, {}, {"model": base_rec}
    for name, frame in frames.items():
        records[name] = score(frame)
        results[name] = tp.summarize(records[name])
        gains[name] = {b: base[b]["flip"] - results[name][b]["flip"] for b in BINS}
        print(f"{name}: " + " / ".join(f"{results[name][b]['flip']:.4f}" for b in BINS) + "  gain "
              + " / ".join(f"{gains[name][b]:+.4f}" for b in BINS), flush=True)

    # gain split: the paste gain of each region on the model and on each family's frame
    split_gain = {}
    for name in ("model", *FAMILIES):
        frame = out if name == "model" else frames[name]
        flip = results[name]
        split_gain[name] = {}
        for region in SPLIT:
            s = tp.summarize(score(es.paste(frame, ref, pos, geo["regions"][region], K)))
            split_gain[name][region] = {b: flip[b]["flip"] - s[b]["flip"] for b in BINS}
    located = {f: {reg: {b: split_gain["model"][reg][b] - split_gain[f][reg][b] for b in BINS} for reg in SPLIT}
               for f in FAMILIES}

    best = max(FAMILIES, key=lambda f: gains[f]["edge"])
    gate = gains[best]["edge"] >= GATE
    close = [f for f in FAMILIES if gains[best]["edge"] - gains[f]["edge"] <= CHOICE_MARGIN]
    fewest = min(N_PARAMS[f] for f in close)
    choice = max([f for f in close if N_PARAMS[f] == fewest], key=lambda f: gains[f]["mid"])
    meaning = {"Hz": "a wide splat skirt (a second Gaussian per ray line, widening with r, from the light budget)",
               "R": "a round component for the glow",
               "F": "the existing glow's form suffices: its training (share, profile, theta), not a new term",
               "Hz+R": "both: the skirt first"}[choice]

    params = {f: param_summary(info[f], w, h) for f in FAMILIES}
    shares = {f: {b: float(np.median([v["added_share"] for v in info[f].values() if lo <= v["H"] < hi]))
                  for b, lo, hi in tp.BINS} for f in FAMILIES}
    centre_share = {f: float(np.median([v["centre_share"] for v in info[f].values() if v["kept"]] or [0.0]))
                    for f in FAMILIES}
    kept = {f: int(sum(v["kept"] for v in info[f].values())) for f in FAMILIES}
    hz_gaps = sum(located["Hz"][r]["edge"] for r in ("gaps_mid", "gaps_near"))
    # watched: the mid bin's sources below / above the glow's onset, per-source FLIP gain
    onset = {}
    for f in FAMILIES:
        g = [(rb["H"], rb["flip"] - rf["flip"]) for rb, rf in zip(base_rec, records[f]) if 1 / 3 <= rb["H"] < 2 / 3]
        onset[f] = {"below": float(np.median([d for H, d in g if H < ONSET_H] or [np.nan])),
                    "above": float(np.median([d for H, d in g if H >= ONSET_H] or [np.nan])),
                    "n_below": sum(H < ONSET_H for H, _ in g), "n_above": sum(H >= ONSET_H for H, _ in g)}
    reading = {"control": control, "best_smooth": best,
               "gate": {"min_edge_gain": GATE, "edge_gain": gains[best]["edge"], "passed": bool(gate)},
               "within_margin": close, "choice": choice, "meaning": meaning,
               "hz_edge_gain_in_gaps_share": hz_gaps / gains["Hz"]["edge"] if gains["Hz"]["edge"] > 0 else None,
               "kept_fits": kept}

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    for d in out_dir.values():
        d.mkdir(parents=True, exist_ok=True)
    per_source = {f: {f"{x},{y}": v for (x, y), v in info[f].items()} for f in FAMILIES}
    (out_dir["eval"] / "gaps_oracle_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size,
        "edit_r_px": EDIT_R, "r0_px": R0, "centre_px": CENTRE_PX, "sigma_floor_px": SIGMA_FLOOR,
        "lr": LR, "steps": STEPS, "theta0_deg": THETA0, "sigma0_px": SIGMA0, "np_dist_px": NP_DIST,
        "np_r_px": NP_R, "sector_deg": SECTOR_DEG, "reading": reading, "results": results, "gains": gains,
        "split_paste_gain": split_gain, "gain_located": located, "params": params, "added_share": shares,
        "centre_share": centre_share, "onset": onset, "per_source": per_source}, indent=2, default=float))

    def row(name, label=None):
        r_, g = results[name], gains[name]
        return (f"| {label or name} | " + " | ".join(f"{r_[b]['flip']:.4f}" for b in BINS) + " | "
                + " | ".join(f"{g[b]:+.4f}" for b in BINS) + " |")
    head = ["| edit | FLIP centre | FLIP mid | FLIP edge | gain centre | gain mid | gain edge |",
            "|---|---|---|---|---|---|---|",
            "| (none: the model) | " + " | ".join(f"{base[b]['flip']:.4f}" for b in BINS) + " | | | |"]
    table = head + [row(f, f"{f} ({N_PARAMS[f]} params)") for f in FAMILIES] + [
        row("NP", "NP (gaps_mid light restored per cell)"), row("paste gaps_mid"), row("paste gaps")]
    split_lines = ["| family | " + " | ".join(SPLIT) + " |", "|---|" + "---|" * len(SPLIT)]
    for f in FAMILIES:
        split_lines.append(f"| {f} | " + " | ".join(" / ".join(f"{located[f][r][b]:+.4f}" for b in BINS)
                                                   for r in SPLIT) + " |")
    split_lines.append("| (model's paste gain) | " + " | ".join(
        " / ".join(f"{split_gain['model'][r][b]:+.4f}" for b in BINS) for r in SPLIT) + " |")
    share = reading["hz_edge_gain_in_gaps_share"]
    hz_share = f"{share:.0%}" if share is not None else "n/a (Hz gains nothing at the edge)"
    plines = []
    for f in FAMILIES:
        for b, v in params[f].items():
            plines.append(f"| {f} | {b} | " + ", ".join(f"{k} {x:.3g}" for k, x in v.items()) + " |")
    report = (f"# gaps_mid oracle inside {es.MODEL[1]} ({args.run})\n\n"
              f"Additive terms fitted per source in log space over {EDIT_R[0]:g} <= r < {EDIT_R[1]:g} px "
              f"outside the core (ray centres within {CENTRE_PX:g} px left out of the fit), the test point grid "
              f"re-scored (medians over the 35 windows, {size} px). Control (the model reproduces its eval to "
              f"{CONTROL_TOL:g}): **{control}**.\n\n" + "\n".join(table) + "\n\n"
              f"**Gate** (best smooth family >= {GATE:g} at the edge): {best} {gains[best]['edge']:+.4f}, "
              f"**{'passed' if gate else 'FAILED'}**. Within {CHOICE_MARGIN:g} of it: {', '.join(close)}; "
              f"**choice: {choice}** ({meaning}).\n\n"
              "## Where each family's gain is\n\nThe drop in each region's paste gain (the model's minus the "
              "family frame's), centre / mid / edge; the last row is the model's own paste gain.\n\n"
              + "\n".join(split_lines) + "\n\n"
              f"Hz's edge gain in gaps_mid + gaps_near: {hz_share}.\n\n"
              "## Fitted parameters (medians of the kept fits per bin)\n\n| family | bin | parameters |\n|---|---|---|\n"
              + "\n".join(plines) + "\n\n"
              "Added light as a share of the source's (median, centre / mid / edge): "
              + "; ".join(f"{f} " + " / ".join(f"{shares[f][b]:.3%}" for b in BINS) for f in FAMILIES)
              + ". Share of the added light on the ray centres (median): "
              + ", ".join(f"{f} {centre_share[f]:.1%}" for f in FAMILIES)
              + ". Kept fits: " + ", ".join(f"{f} {kept[f]}/35" for f in FAMILIES) + ".\n\n"
              f"Mid bin, per-source FLIP gain below / above H = {ONSET_H:g}: "
              + "; ".join(f"{f} {onset[f]['below']:+.4f} ({onset[f]['n_below']}) / {onset[f]['above']:+.4f} "
                          f"({onset[f]['n_above']})" for f in FAMILIES) + ".\n\n"
              "Design and predictions: decision log 2026-12-07 (gaps_mid oracle design row).\n")
    (out_dir["report"] / "gaps_oracle.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
