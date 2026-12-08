"""Rays' scatter oracle (decision log 2026-12-07, rays' scatter oracle design row): why does the
trained light network leave the per-ray scatter the light oracle still finds?

The current best's output (error_split.model_output, model current_best.CURRENT_BEST): in each
test source's ray band (light_oracle.geometry, 9 <= r < 63 px) CG1 (a_R, a_G, a_B, alpha: a gain per
channel and one grey tilt, f_c = e^a_c (r / 16)^alpha) is fitted per (source, ray) by
light_oracle.ray_factors: the corrections the current net missed. Each of the 4 numbers is then
predicted leave-one-source-out (source i's rays from the other 34 only) and applied to the band:

    CG1    the ray's own fit (the ceiling; control: the same frame as light_oracle.apply's CG1)
    IN     kernel ridge on the light net's own inputs (e.v, n.v, parity) (glare.slang line_input,
           v from train_glare.slang source_field): what a better-trained light net could reach
    K      the mean of the same ray index k over the other sources: a fixed per-screen-angle bias
    IN+K   one additive fit: the RBF kernel plus a per-k kernel

The RBF width, the ridge penalty and (IN+K) the per-k kernel's weight are chosen per number by an
inner leave-one-source-out over the 34 (closed form for kernel ridge). The frame is re-scored on
the test point grid (FLIP, medians over the 35 windows).

    uv run python experiments/03_train_network/scatter_oracle.py --run default

Writes outputs/03_train_network/<run>/ray_scatter/{eval,report}/scatter_oracle.*
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import slangpy as spy
import torch

from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl
import error_split as es
import light_oracle as lo
import train_points as tp  # puts 02_slang_plumbing on sys.path
from train_levels import environment

STUDY = "ray_scatter"
TARGETS = ("a_R", "a_G", "a_B", "alpha")
WIDTHS = (0.05, 0.1, 0.2, 0.4, 0.8)    # RBF length scale on (e.v, n.v, parity); |v| <= 1
RIDGES = (0.01, 0.1, 1.0)               # kernel ridge penalty (the RBF kernel's diagonal is 1)
K_WEIGHTS = (0.0, 0.25, 1.0, 4.0)       # IN+K: the per-k kernel's weight
FAMILIES = ("CG1", "IN", "K", "IN+K")
GATE = 0.0022                           # the best of IN, K, IN+K at the edge (10 delta_coma)
DELTA_COMA = es.DELTA_COMA
K_ADDS = 0.0005                         # IN+K - IN: the screen angle matters
CONTROL_TOL = 1e-5
BINS = ("centre", "mid", "edge")


# ------------------------------------------------------------------------------- the fits
def cg1_fits(out, ref, pos, K, geo):
    """Per (source, ray) CG1's 4 numbers (S, RAYS, 4) and whether the ray had a fit (S, RAYS)."""
    h, w = out.shape[:2]
    c = K // 2
    P = np.zeros((len(pos), cl.SPIKES, 4))
    ok = np.zeros((len(pos), cl.SPIKES), bool)
    for i, (px, py) in enumerate(pos):
        x0, y0 = int(px) - c, int(py) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        o, e = out[fy0:fy1, fx0:fx1], ref[fy0:fy1, fx0:fx1]
        band, ray, rbin = geo["band"][sl], geo["ray"][sl], geo["rbin"][sl]
        for k in range(cl.SPIKES):
            sel = band & (ray == k)
            if sel.any():
                p = lo.ray_factors(o, e, sel, rbin, "CG1")
                P[i, k] = [*p[:, 0], p[0, 1]]
                ok[i, k] = bool(np.any(p != 0))
    return P, ok


def apply_given(out, pos, K, geo, P):
    """out with each source's ray band scaled by the given numbers (S, RAYS, 4), as
    light_oracle.apply."""
    res = out.copy()
    h, w = out.shape[:2]
    c = K // 2
    for i, (px, py) in enumerate(pos):
        x0, y0 = int(px) - c, int(py) - c
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + K, w), min(y0 + K, h)
        sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        o = res[fy0:fy1, fx0:fx1]
        band, ray, r = geo["band"][sl], geo["ray"][sl], geo["r"][sl]
        for k in range(cl.SPIKES):
            sel = band & (ray == k)
            if sel.any():
                lr = np.log(r[sel] / lo.R0)[:, None]
                o[sel] = o[sel] * np.exp(P[i, k, :3][None] + P[i, k, 3] * lr)
    return res


# ------------------------------------------------------------------------- the predictors
def rbf(X, width):
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * width ** 2))


def logo_predict(Kmat, Y, groups, ridge):
    """Kernel ridge leave-one-group-out in closed form, for every column of Y at once: with
    H = K + ridge I and a = H^-1 (Y - m) (m the rows' mean), group g's held-out prediction is
    Y_g - ((H^-1)_gg)^-1 a_g (the mean m is shared by the folds: a fixed centring)."""
    m = Y.mean(0)
    Hinv = np.linalg.inv(Kmat + ridge * np.eye(len(Y)))
    a = Hinv @ (Y - m)
    out = np.empty_like(Y)
    for g in np.unique(groups):
        te = groups == g
        out[te] = Y[te] - np.linalg.solve(Hinv[np.ix_(te, te)], a[te])
    return out


def inner_choice(kernels, Y, groups):
    """Per column of Y, the (kernel, ridge) with the smallest leave-one-group-out error."""
    best = [(np.inf, None)] * Y.shape[1]
    for name, Kmat in kernels.items():
        for ridge in RIDGES:
            err = ((logo_predict(Kmat, Y, groups, ridge) - Y) ** 2).mean(0)
            best = [(e_, (name, ridge)) if e_ < b[0] else b for e_, b in zip(err, best)]
    return [b[1] for b in best]


def predict(family, X, kidx, P, ok, src):
    """Leave-one-source-out predictions (S, RAYS, 4) of the valid rays (0 elsewhere), and the
    inner choices per (source, target)."""
    rows = ok.ravel()
    Xr, kr, Pr, gr = X.reshape(-1, X.shape[-1])[rows], kidx.ravel()[rows], P.reshape(-1, 4)[rows], src.ravel()[rows]
    same_k = (kr[:, None] == kr[None]).astype(float)
    if family == "K":
        kernels = None
    elif family == "IN":
        kernels = {f"w{w_}": rbf(Xr, w_) for w_ in WIDTHS}
    else:
        base = {w_: rbf(Xr, w_) for w_ in WIDTHS}
        kernels = {f"w{w_} k{kw}": base[w_] + kw * same_k for w_, kw in itertools.product(WIDTHS, K_WEIGHTS)}
    pred = np.zeros_like(Pr)
    choices = []
    for g in np.unique(gr):
        tr, te = gr != g, gr == g
        if family == "K":
            for k in np.unique(kr[te]):
                m = tr & (kr == k)
                pred[te & (kr == k)] = Pr[m].mean(0) if m.any() else 0.0
            continue
        picks = inner_choice({n: Km[np.ix_(tr, tr)] for n, Km in kernels.items()}, Pr[tr], gr[tr])
        for t, (name, ridge) in enumerate(picks):
            choices.append((int(g), TARGETS[t], name, ridge))
            Km, y = kernels[name], Pr[:, t]
            m = y[tr].mean()
            alpha = np.linalg.solve(Km[np.ix_(tr, tr)] + ridge * np.eye(tr.sum()), y[tr] - m)
            pred[te, t] = m + Km[np.ix_(te, tr)] @ alpha
    full = np.zeros_like(P)
    full.reshape(-1, 4)[rows] = pred
    return full, choices


def r2(y, yhat):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


# ------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    np.random.seed(0)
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
    geo = lo.geometry(K)

    def score(frame):
        return tp.summarize(tp.window_records(frame, ref, pos, size, ppd))

    base = score(out)
    saved = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                        / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    control = all(abs(base[b]["flip"] - saved[b]["flip"]) <= CONTROL_TOL for b in BINS)
    print(f"control (the model reproduces its eval): {control}", flush=True)

    # the light net's inputs: v from the model's own source_field, line_input's (e.v, n.v, parity)
    pix = torch.tensor(np.array([[float(x), float(y)] for x, y in pos]), dtype=torch.float32, device="cuda")
    v = module.source_field(pixel=pix, size=spy.int2(w, h)).cpu().numpy()           # (S, 2)
    th = np.arange(cl.SPIKES) * np.pi / 7
    e = np.stack([np.cos(th), np.sin(th)], 1)
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    parity = np.where(np.arange(cl.SPIKES) % 2 == 0, 1.0, -1.0)
    X = np.stack([v @ e.T, v @ n.T, np.broadcast_to(parity, (len(pos), cl.SPIKES))], -1)  # (S, RAYS, 3)
    kidx = np.broadcast_to(np.arange(cl.SPIKES), (len(pos), cl.SPIKES))
    src = np.broadcast_to(np.arange(len(pos))[:, None], (len(pos), cl.SPIKES))
    H = np.array([tp.field_height(x, y, w, h) for x, y in pos])
    hb = np.array([next(name for name, lo_, hi in tp.BINS if lo_ <= x < hi) for x in H])

    P, ok = cg1_fits(out, ref, pos, K, geo)
    print(f"CG1 fits: {ok.sum()} rays of {ok.size}", flush=True)
    ref_frame, _, _ = lo.apply(out, ref, pos, K, geo, "CG1")
    own_frame = apply_given(out, pos, K, geo, P)
    same_frame = bool(np.array_equal(ref_frame, own_frame))
    print(f"CG1 frame equals light_oracle.apply's: {same_frame}", flush=True)

    preds, choices = {"CG1": P}, {}
    for fam in ("IN", "K", "IN+K"):
        preds[fam], choices[fam] = predict(fam, X, kidx, P, ok, src)
        print(f"{fam} predicted", flush=True)

    results, gains = {"model": base}, {}
    for fam in FAMILIES:
        results[fam] = score(own_frame if fam == "CG1" else apply_given(out, pos, K, geo, preds[fam]))
        gains[fam] = {b: base[b]["flip"] - results[fam][b]["flip"] for b in BINS}
        print(f"{fam}: " + " / ".join(f"{results[fam][b]['flip']:.4f}" for b in BINS) + "  gain "
              + " / ".join(f"{gains[fam][b]:+.4f}" for b in BINS), flush=True)

    # held-out variance explained, per H bin and number (valid rays)
    explained = {}
    for fam in ("IN", "K", "IN+K"):
        explained[fam] = {}
        for b in BINS:
            m = ok & (hb[:, None] == b)
            explained[fam][b] = {t: r2(P[..., i][m], preds[fam][..., i][m]) for i, t in enumerate(TARGETS)}
    # per-k means of the grey gain (channel mean) and the tilt, all sources and the centre bin
    per_k = {}
    for name, sel in (("all", np.ones(len(pos), bool)), ("centre", hb == "centre"), ("edge", hb == "edge")):
        per_k[name] = {int(k): {"a": float(P[sel, k, :3].mean(-1)[ok[sel, k]].mean()),
                                "alpha": float(P[sel, k, 3][ok[sel, k]].mean()),
                                "sd_a": float(P[sel, k, :3].mean(-1)[ok[sel, k]].std())}
                       for k in range(cl.SPIKES) if ok[sel, k].any()}

    pass_of = {f: gains[f]["edge"] >= GATE and min(gains[f]["centre"], gains[f]["mid"]) >= -DELTA_COMA
               for f in ("IN", "K", "IN+K")}
    best = max(("IN", "K", "IN+K"), key=lambda f: gains[f]["edge"])
    k_adds = gains["IN+K"]["edge"] - gains["IN"]["edge"]
    if pass_of["IN"] and k_adds < K_ADDS:
        outcome = "IN passes and K adds < 0.0005: the light net underfits (a wider SplatLightMLP / longer training)"
    elif pass_of["IN+K"] or pass_of["K"]:
        outcome = "IN+K passes with K adding >= 0.0005: add the ray's screen direction to line_input"
    else:
        outcome = "nothing passes: the rays' scatter is not learnable from position and angle; park it"
    print("outcome:", outcome, flush=True)

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    for d in out_dir.values():
        d.mkdir(parents=True, exist_ok=True)
    chosen = {f: {t: {} for t in TARGETS} for f in choices}
    for f, cs in choices.items():
        for _, t, name, ridge in cs:
            key = f"{name} ridge {ridge:g}"
            chosen[f][t][key] = chosen[f][t].get(key, 0) + 1
    (out_dir["eval"] / "scatter_oracle_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size, "control": control,
        "cg1_frame_matches_light_oracle": same_frame, "rays_fitted": int(ok.sum()),
        "widths": WIDTHS, "ridges": RIDGES, "k_weights": K_WEIGHTS, "gate": GATE,
        "results": results, "gains": gains, "explained": explained, "per_k": per_k, "chosen": chosen,
        "passed": pass_of, "best": best, "k_adds_edge": k_adds, "outcome": outcome,
        "per_source": [{"pos": (int(x), int(y)), "H": float(H[i]), "v": v[i].tolist(), "cg1": P[i].tolist(),
                        "ok": ok[i].tolist(), **{f: preds[f][i].tolist() for f in ("IN", "K", "IN+K")}}
                       for i, (x, y) in enumerate(pos)]}, indent=2, default=float))

    table = ["| family | FLIP centre | FLIP mid | FLIP edge | gain centre | gain mid | gain edge |",
             "|---|---|---|---|---|---|---|",
             "| (none: the model) | " + " | ".join(f"{base[b]['flip']:.4f}" for b in BINS) + " | | | |"]
    for f in FAMILIES:
        table.append(f"| {f} | " + " | ".join(f"{results[f][b]['flip']:.4f}" for b in BINS) + " | "
                     + " | ".join(f"{gains[f][b]:+.4f}" for b in BINS) + " |")
    ex = ["| predictor | bin | " + " | ".join(TARGETS) + " |", "|---|---|" + "---|" * len(TARGETS)]
    for f in explained:
        for b in BINS:
            ex.append(f"| {f} | {b} | " + " | ".join(f"{explained[f][b][t]:.2f}" for t in TARGETS) + " |")
    kt = ["| k (deg) | a all | alpha all | a centre | a edge | sd a all |", "|---|---|---|---|---|---|"]
    for k in range(cl.SPIKES):
        a = per_k["all"].get(k)
        if a is None:
            continue
        kt.append(f"| {k} ({k * 180 / 7:.0f}) | {a['a']:+.3f} | {a['alpha']:+.3f} | "
                  f"{per_k['centre'].get(k, {}).get('a', float('nan')):+.3f} | "
                  f"{per_k['edge'].get(k, {}).get('a', float('nan')):+.3f} | {a['sd_a']:.3f} |")
    report = (f"# Rays' scatter oracle inside {es.MODEL[1]} ({args.run})\n\n"
              f"CG1 fitted per (source, ray) in the ray band at {lo.R_MIN:g}-{lo.R_MAX:g} px ({ok.sum()} rays), "
              "then predicted leave-one-source-out; the test point grid re-scored. Control (the model reproduces "
              f"its eval to {CONTROL_TOL:g}): **{control}**; the CG1 frame equals light_oracle.apply's: "
              f"**{same_frame}**.\n\n" + "\n".join(table) + "\n\n"
              f"**Gate** (best of IN, K, IN+K >= {GATE:g} at the edge, centre and mid no worse than "
              f"{DELTA_COMA:g}): best {best} {gains[best]['edge']:+.4f}; passed: "
              + ", ".join(f"{f} {pass_of[f]}" for f in pass_of) + f". IN+K - IN at the edge: {k_adds:+.4f}.\n\n"
              f"**Outcome:** {outcome}.\n\n"
              "## Held-out variance explained (R^2 over the valid rays of each bin)\n\n" + "\n".join(ex) + "\n\n"
              "## Per ray index k (CG1's grey gain a = channel mean, and tilt alpha; means over sources)\n\n"
              + "\n".join(kt) + "\n\n"
              "Design and predictions: decision log 2026-12-07 (rays' scatter oracle design row).\n")
    (out_dir["report"] / "scatter_oracle.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
