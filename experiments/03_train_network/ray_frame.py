"""Ray-frame measurement (decision log 2026-12-07, ray-frame measurement design row): how much of
gaps_mid's edge error is the rays' light sitting off the nominal ray line?

The current best's output (error_split.model_output, model current_best.CURRENT_BEST) and the
reference on the test point grid, measured in each ray's own frame. Every pixel of a source's
support belongs to its nearest nominal ray k (coma_masks' wedge, rays at k pi / 7); d is its
distance along the ray and c its signed distance across it, + on the side facing the field
direction (n_k . f > 0, f from the frame centre to the source; mirror-consistent about the field
axis). No fitting of models, no training.

    (1) ridge     per source, ray and d bin (9-63 px), the light-weighted centroid in c of the
                  luminance above the window's floor, within +-WINDOW_PX of the ridge (recentred
                  RECENTRE times from nominal, inside the wedge): mu_lens(d), mu_model(d)
    (2) split     error_split's pastes with the ray band |c - mu(d)| <= 2 px following the lens's
                  ridge (and, as controls, its mirror -mu and the model's ridge)
    (3) doubled   cross-ray profiles (0.5 px bins, 8 px slabs of d at 32-63 px): secondary peaks
                  3-12 px from the main one with >= 10 % of its height
    (4) sheets    light 2-12 px off each image's own ridge on the + vs the - side, d 32-63 px
    (5) figure    mean cross-ray profiles about the lens's ridge, reference vs model

    uv run python experiments/03_train_network/ray_frame.py --run default

Writes outputs/03_train_network/<run>/ray_frame/{eval,report}/ray_frame*
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy
import torch

from neuralglare.io import luminance
from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
import ceiling as cl
import error_split as es
import gaps_oracle as go
import train_points as tp  # puts 02_slang_plumbing on sys.path
from train_levels import environment

STUDY = "ray_frame"
D_EDGES = np.r_[9:30:4, 32:61:4, 63].astype(float)  # px along the ray: 4 px bins (3 px at 29-32, 60-63)
FAR = (32.0, 63.0)                      # px: gaps_mid's radii
WINDOW_PX = 6.0                         # (1): +-px across the ridge
RECENTRE = 3                            # (1): window recentred on the centroid this many times
VISIBLE = 2.0                           # a cell / profile counts if its peak >= this x its floor
FIT_FROM_PX = 17.0                      # (1): line fit over d bins from here (the wedge >= +-3.9 px)
OFF_PX = cl.RAY_HALF_WIDTH_PX           # (1, 2): the ray band's half width
CURVE_PX = 1.0                          # (1): the lens's ridge 'curves' where it leaves its line by this
SLABS = (32.0, 40.0, 48.0, 56.0, 63.0)  # (3): d slabs
BIN_PX = 0.5                            # (3, 5): profile bins across the ray
SECOND_PX = (3.0, 12.0)                 # (3): secondary peak distance from the main one
SECOND_MIN = 0.10                       # (3): its height / the main peak's
SECOND_PROM = 0.05                      # (3): its rise above the valley between them / the main peak
SHEET_PX = (2.0, 12.0)                  # (4): px off the ridge
AXIS_COS = 0.7                          # (4): near the field axis: |u_k . f| > this
SIGN_MIN = 0.05                         # (3, 4): |n_k . f| below this: no + / - side (ray on the axis)
FIG_R = ((32.0, 48.0), (48.0, 63.0))    # (5)
FIG_HALF = 12.0                         # (5): px across
MOVE_HALF = 0.5                         # decides: share of gaps_mid's edge paste gain moved
SHEET_RATIO = 2.0                       # decides: the reference's sheet asymmetry
CONTROL_TOL = 1e-5
BINS = ("centre", "mid", "edge")
REF_COLOR, MODEL_COLOR = "#3d3d3a", "#1baf7a"


# ---------------------------------------------------------------------------------- geometry
def frame_geometry(K):
    """About the centre pixel of a K x K support: each pixel's wedge ray, d, c (unsigned: along
    n_k = (-sin, cos), y down), r, the wedge's half width at d, and precomputed pixel indices."""
    c = K // 2
    y, x = np.mgrid[:K, :K]
    dx, dy = (x - c).astype(float), (y - c).astype(float)
    m = cl.coma_masks(K)
    th = m["ray"] * 2 * np.pi / cl.SPIKES
    g = {"ray": m["ray"], "d": dx * np.cos(th) + dy * np.sin(th), "c": -dx * np.sin(th) + dy * np.cos(th),
         "r": np.hypot(dx, dy), "core": m["core"]}
    g["wedge"] = g["d"] * np.tan(np.pi / cl.SPIKES)
    out = ~m["core"] & (g["r"] >= cl.ANNULUS_PX)
    g["outer"] = out
    g["cells"] = [[np.flatnonzero((g["ray"] == k) & out & (g["d"] >= lo) & (g["d"] < hi))
                   for lo, hi in itertools.pairwise(D_EDGES)] for k in range(cl.SPIKES)]
    g["slabs"] = [[np.flatnonzero((g["ray"] == k) & (g["d"] >= lo) & (g["d"] < hi)
                                  & (np.abs(g["c"]) <= lo * np.tan(np.pi / cl.SPIKES) - 0.5))
                   for lo, hi in itertools.pairwise(SLABS)] for k in range(cl.SPIKES)]
    g["far"] = [np.flatnonzero((g["ray"] == k) & out & (g["d"] >= FAR[0]) & (g["d"] < FAR[1]))
                for k in range(cl.SPIKES)]
    return g


def orientation(px, py, w, h):
    """Per ray: the sign that makes + face the field direction, whether that side is defined,
    and whether the ray lies near the field axis."""
    f = np.array([px + 0.5 - w / 2, py + 0.5 - h / 2])
    f = f / max(np.hypot(*f), 1e-9)
    th = np.arange(cl.SPIKES) * 2 * np.pi / cl.SPIKES
    nf = -np.sin(th) * f[0] + np.cos(th) * f[1]
    uf = np.cos(th) * f[0] + np.sin(th) * f[1]
    return np.where(nf >= 0, 1.0, -1.0), np.abs(nf) >= SIGN_MIN, np.abs(uf) > AXIS_COS


def full_lum(img, fs, gs, K):
    """K x K luminance about a source, nan outside the frame."""
    L = np.full((K, K), np.nan)
    L[gs] = luminance(img[fs])
    return L


# ------------------------------------------------------------------------------- (1) ridges
def ridges(L, g, visible=None):
    """mu (14, NB) unsigned, the brightest pixel's c (14, NB), visible (14, NB). visible given:
    the reference's cells, reused for the model."""
    nb = len(D_EDGES) - 1
    mu, peak = np.full((cl.SPIKES, nb), np.nan), np.full((cl.SPIKES, nb), np.nan)
    vis = np.zeros((cl.SPIKES, nb), bool)
    Lf, cf = L.ravel(), g["c"].ravel()
    for k in range(cl.SPIKES):
        for b in range(nb):
            idx = g["cells"][k][b]
            v, c = Lf[idx], cf[idx]
            ok = np.isfinite(v)
            v, c = v[ok], c[ok]
            if len(v) < 4:
                continue
            m = 0.0
            for _ in range(RECENTRE + 1):
                win = np.abs(c - m) <= WINDOW_PX
                vw, cw = v[win], c[win]
                wgt = vw - vw.min()
                if len(vw) < 4 or wgt.sum() <= 0:
                    break
                m = float((wgt * cw).sum() / wgt.sum())
            else:
                mu[k, b], peak[k, b] = m, cw[np.argmax(vw)]
                vis[k, b] = vw.max() >= VISIBLE * vw.min() if visible is None else visible[k, b]
    return mu, peak, vis


def ridge_at(mu, vis, k, d):
    """The ray's ridge (unsigned) interpolated at d; 0 (nominal) where no bin is visible."""
    dc = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    ok = vis[k] & np.isfinite(mu[k])
    return np.interp(d, dc[ok], mu[k][ok]) if ok.any() else np.zeros_like(d)


def line_residuals(mu, vis):
    """Per ray, a straight line in d fitted to the visible bins from FIT_FROM_PX: residuals
    (14, NB) and RMS of the line and of a parabola (14,)."""
    dc = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    res = np.full(mu.shape, np.nan)
    rms1, rms2 = np.full(cl.SPIKES, np.nan), np.full(cl.SPIKES, np.nan)
    for k in range(cl.SPIKES):
        ok = vis[k] & np.isfinite(mu[k]) & (dc >= FIT_FROM_PX)
        if ok.sum() < 4:
            continue
        p1 = np.polyfit(dc[ok], mu[k][ok], 1)
        p2 = np.polyfit(dc[ok], mu[k][ok], 2)
        res[k, ok] = mu[k][ok] - np.polyval(p1, dc[ok])
        rms1[k] = np.sqrt(np.mean(res[k, ok] ** 2))
        rms2[k] = np.sqrt(np.mean((mu[k][ok] - np.polyval(p2, dc[ok])) ** 2))
    return res, rms1, rms2


# ------------------------------------------------------------------------- (2) ridge masks
def band_regions(g, mu, vis, K):
    """error_split's regions with the ray band |c - mu(d)| <= OFF_PX about the given ridges."""
    off = np.zeros((K, K))
    for k in range(cl.SPIKES):
        sel = g["ray"] == k
        off[sel] = ridge_at(mu, vis, k, g["d"][sel])
    band = (np.abs(g["c"] - off) <= OFF_PX + 1e-9) & g["outer"]
    r = g["r"]
    out = {}
    for name, lo, hi in (("near", es.RADII[0], es.RADII[1]), ("mid", es.RADII[1], es.RADII[2])):
        ring = (r >= lo) & (r < hi)
        out[f"rays_{name}"] = band & ring
        out[f"gaps_{name}"] = g["outer"] & ~band & ring
    return out


def paste_each(out, ref, pos, masks, K):
    """es.paste with a mask per source."""
    res = out.copy()
    for ((px, py), fs, gs), m in zip(go.crops(out, ref, pos, K), masks):
        res[fs][m[gs]] = ref[fs][m[gs]]
    return res


# ----------------------------------------------------------------------- (3, 5) profiles
def profile(L, g, idx, sign, centre, half, lo_hi=None):
    """Mean light (x (d / d_mid)^2: the ray's fall-off along the slab) in BIN_PX bins of
    sign * (c - centre(d)) over [-half, half]; nan where empty. Returns (bin centres, profile)."""
    v, c, d = L.ravel()[idx], g["c"].ravel()[idx], g["d"].ravel()[idx]
    x = sign * (c - centre(d))
    ok = np.isfinite(v) & (np.abs(x) <= half)
    v, x, d = v[ok], x[ok], d[ok]
    edges = np.arange(-half, half + 1e-9, BIN_PX)
    n = len(edges) - 1
    if len(v) == 0:
        return 0.5 * (edges[:-1] + edges[1:]), np.full(n, np.nan)
    dm = np.median(d)
    i = np.clip(((x + half) / BIN_PX).astype(int), 0, n - 1)
    s = np.bincount(i, v * (d / dm) ** 2, n)
    cnt = np.bincount(i, None, n)
    p = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), p


def second_peak(x, p):
    """The main peak and the strongest secondary one (None if absent): (main x, secondary x,
    height ratio, light ratio within +-1 px), or None if the profile isn't visible."""
    ok = np.isfinite(p)
    if ok.sum() < 8:
        return None
    p = np.interp(x, x[ok], p[ok])
    i0 = int(np.argmax(p))
    if p[i0] < VISIBLE * p.min():
        return None
    best = None
    for i in range(1, len(p) - 1):
        dist = abs(x[i] - x[i0])
        if not (SECOND_PX[0] <= dist <= SECOND_PX[1] and p[i] > p[i - 1] and p[i] >= p[i + 1]
                and p[i] >= SECOND_MIN * p[i0]):
            continue
        a, b = sorted((i, i0))
        if p[i] - p[a:b + 1].min() < SECOND_PROM * p[i0]:
            continue
        if best is None or p[i] > p[best]:
            best = i
    if best is None:
        return (x[i0], None, 0.0, 0.0)
    def near(c):
        return np.abs(x - c) <= 1.0
    return (x[i0], x[best], p[best] / p[i0], p[near(x[best])].sum() / p[near(x[i0])].sum())


# ----------------------------------------------------------------------------- (4) sheets
def sheet(L, g, k, sign, mu, vis):
    """Light 2-12 px off the ray's own ridge on the + and the - side, d 32-63 px, symmetric
    about the ridge inside the wedge."""
    idx = g["far"][k]
    v, c, d, wd = (a.ravel()[idx] for a in (L, g["c"], g["d"], g["wedge"]))
    m = ridge_at(mu, vis, k, d)
    x = sign * (c - m)
    room = np.minimum(SHEET_PX[1], wd - np.abs(m))
    ok = np.isfinite(v) & (np.abs(x) >= SHEET_PX[0]) & (np.abs(x) <= room)
    return float(v[ok & (x > 0)].sum()), float(v[ok & (x < 0)].sum())


# ------------------------------------------------------------------------------------ main
def hbin(H):
    return next(name for name, lo, hi in tp.BINS if lo <= H < hi)


def med(a):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.median(a)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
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
    g = frame_geometry(K)
    dc = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    far_b = (D_EDGES[:-1] >= FAR[0]) & (D_EDGES[1:] <= FAR[1])

    def score(frame):
        return tp.summarize(tp.window_records(frame, ref, pos, size, ppd))

    base = score(out)
    saved = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                        / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    control = all(abs(base[b]["flip"] - saved[b]["flip"]) <= CONTROL_TOL for b in BINS)
    print(f"control (the model reproduces its eval): {control}", flush=True)
    nominal_regions = es.regions(K, cl.RAY_HALF_WIDTH_PX)

    src = []
    for (px, py), fs, gs in go.crops(out, ref, pos, K):
        H = tp.field_height(px, py, w, h)
        sign, sided, axis = orientation(px, py, w, h)
        Lr, Lm = full_lum(ref, fs, gs, K), full_lum(out, fs, gs, K)
        mu_r, pk_r, vis = ridges(Lr, g)
        mu_m, _, _ = ridges(Lm, g, vis)
        res, rms1, rms2 = line_residuals(mu_r, vis)
        s = {"pos": (int(px), int(py)), "H": H, "bin": hbin(H), "sign": sign, "sided": sided, "axis": axis,
             "mu_ref": mu_r * sign[:, None], "mu_model": mu_m * sign[:, None], "peak_ref": pk_r * sign[:, None],
             "vis": vis, "res": res * sign[:, None], "rms1": rms1, "rms2": rms2,
             "mu_raw": mu_r, "mu_model_raw": mu_m}
        # (2) masks
        s["masks"] = {"lens": band_regions(g, mu_r, vis, K), "mirror": band_regions(g, -mu_r, vis, K),
                      "model": band_regions(g, mu_m, vis, K),
                      "nominal": band_regions(g, np.zeros_like(mu_r), vis, K)}
        # (3) doubled lines, (4) sheets
        s["second"], s["sheet"] = {"ref": [], "model": []}, {"ref": [], "model": []}
        for k in range(cl.SPIKES):
            for j, (lo, _) in enumerate(itertools.pairwise(SLABS)):
                half = lo * np.tan(np.pi / cl.SPIKES) - 0.5
                for name, L in (("ref", Lr), ("model", Lm)):
                    x, p = profile(L, g, g["slabs"][k][j], sign[k], lambda d: 0.0 * d, half)
                    s["second"][name].append((k, j, second_peak(x, p)))
            if vis[k, far_b].any():
                for name, L, mu in (("ref", Lr, mu_r), ("model", Lm, mu_m)):
                    s["sheet"][name].append((k, *sheet(L, g, k, sign[k], mu, vis)))
        # (5) figure profiles about the lens's ridge
        s["fig"] = {}
        for fr in FIG_R:
            for k in range(cl.SPIKES):
                if not vis[k, far_b].any():
                    continue
                idx = g["far"][k]
                dd = g["d"].ravel()[idx]
                idx = idx[(dd >= fr[0]) & (dd < fr[1])]
                cen = lambda d, k=k, mu=mu_r, v=vis: ridge_at(mu, v, k, d)
                x, pr = profile(Lr, g, idx, sign[k], cen, FIG_HALF)
                _, pm = profile(Lm, g, idx, sign[k], cen, FIG_HALF)
                top = np.nanmax(pr)
                if np.isfinite(top) and top > 0:
                    s["fig"].setdefault(fr, []).append((pr / top, pm / top))
        src.append(s)
        print(f"source {len(src)}/{len(pos)} H {H:.2f}: visible far cells {vis[:, far_b].mean():.0%}, "
              f"median |mu_lens| far {med(np.abs(s['mu_ref'][:, far_b][vis[:, far_b]])):.2f} px", flush=True)

    # sanity: the nominal band reproduces error_split's masks
    nom_check = {r: int((src[0]["masks"]["nominal"][r] != nominal_regions[r]).sum())
                 for r in ("rays_near", "gaps_near", "rays_mid", "gaps_mid")}
    print("nominal masks vs error_split (pixels differing):", nom_check, flush=True)

    # ---------------------------------------------------------------- (1) ridge statistics
    ridge = {}
    for b in BINS:
        S = [s for s in src if s["bin"] == b]
        def cell(key, S=S):
            return np.concatenate([s[key][:, far_b][s["vis"][:, far_b]] for s in S])
        mr, mm, pk = cell("mu_ref"), cell("mu_model"), cell("peak_ref")
        rs = cell("res")
        curved = np.abs(rs) > CURVE_PX
        ridge[b] = {
            "n_sources": len(S), "far_cells": len(mr),
            "visible_share": float(np.mean([s["vis"][:, far_b].mean() for s in S])),
            "median_abs_mu_lens": med(np.abs(mr)), "mean_mu_lens_signed": float(np.mean(mr)),
            "share_off_2px": float(np.mean(np.abs(mr) > OFF_PX)),
            "median_abs_mu_model": med(np.abs(mm)),
            "median_model_miss": med(np.abs(mm - mr)),
            "median_model_miss_where_curved": med(np.abs(mm - mr)[curved]) if curved.any() else float("nan"),
            "share_cells_curved": float(np.mean(curved[np.isfinite(rs)])) if np.isfinite(rs).any() else float("nan"),
            "median_line_rms": med(np.concatenate([s["rms1"] for s in S])),
            "median_parabola_rms": med(np.concatenate([s["rms2"] for s in S])),
            "median_centroid_minus_peak": med(np.abs(mr - pk)),
        }
        print(f"ridge {b}: " + ", ".join(f"{k} {v:.3g}" for k, v in ridge[b].items()), flush=True)

    # ---------------------------------------------------------------- (2) the error split
    pastes = {}
    for frame_name in ("nominal", "lens", "mirror", "model"):
        for region in ("gaps_mid", "rays_mid") + (("gaps_near", "rays_near") if frame_name in ("nominal", "lens") else ()):
            r = score(paste_each(out, ref, pos, [s["masks"][frame_name][region] for s in src], K))
            pastes[f"{frame_name} {region}"] = {b: base[b]["flip"] - r[b]["flip"] for b in BINS}
            print(f"paste {frame_name} {region}: " + " / ".join(
                f"{pastes[f'{frame_name} {region}'][b]:+.4f}" for b in BINS), flush=True)
    moved = {f: {b: (pastes["nominal gaps_mid"][b] - pastes[f"{f} gaps_mid"][b]) / pastes["nominal gaps_mid"][b]
                 for b in BINS} for f in ("lens", "mirror", "model")}

    # ---------------------------------------------------------------- (3) doubled lines
    doubled = {}
    for b in BINS:
        S = [s for s in src if s["bin"] == b]
        doubled[b] = {}
        for name in ("ref", "model"):
            recs = [(s, k, j, t) for s in S for k, j, t in s["second"][name] if t is not None]
            has = [t for _, _, _, t in recs if t[1] is not None]
            sided = [(s["sided"][k], t) for s, k, j, t in recs if t[1] is not None]
            rays_any = {}
            for s, k, j, t in recs:
                rays_any[(s["pos"], k)] = rays_any.get((s["pos"], k), False) or t[1] is not None
            doubled[b][name] = {
                "profiles": len(recs), "share_with_second": len(has) / max(len(recs), 1),
                "share_rays_any_slab": float(np.mean(list(rays_any.values()))) if rays_any else float("nan"),
                "plus_side_share": float(np.mean([t[1] > t[0] for ok, t in sided if ok])) if sided else float("nan"),
                "median_distance_px": med([abs(t[1] - t[0]) for t in has]),
                "median_height_ratio": med([t[2] for t in has]), "median_light_ratio": med([t[3] for t in has])}
        print(f"doubled {b}: {doubled[b]}", flush=True)

    # ---------------------------------------------------------------- (4) sheets
    sheets = {}
    for b in BINS:
        S = [s for s in src if s["bin"] == b]
        sheets[b] = {}
        for group, want in (("near_axis", True), ("across", False)):
            sheets[b][group] = {}
            for name in ("ref", "model"):
                ratios = [p / m for s in S for k, p, m in s["sheet"][name]
                          if s["sided"][k] and s["axis"][k] == want and p > 0 and m > 0]
                lr = np.log(ratios) if ratios else np.array([np.nan])
                sheets[b][group][name] = {"n": len(ratios), "median_ratio_plus_minus": float(np.exp(np.median(lr))),
                                          "asymmetry": float(np.exp(np.median(np.abs(lr))))}
        print(f"sheets {b}: {sheets[b]}", flush=True)

    # ---------------------------------------------------------------- decides
    m_edge = moved["lens"]["edge"]
    sh = sheets["edge"]["near_axis"]
    one_sided = (sh["ref"]["asymmetry"] >= SHEET_RATIO
                 and np.log(sh["model"]["asymmetry"]) < 0.5 * np.log(sh["ref"]["asymmetry"]))
    if m_edge >= MOVE_HALF:
        outcome = "rays' path: >= half of gaps_mid's edge paste gain moves into the ridge band"
    elif one_sided:
        outcome = "sheets: little moves, and the reference's sheets are one-sided where the model's are not"
    else:
        outcome = "neither: gaps_mid stays parked; next the rays' scatter or the corner rays"
    print("outcome:", outcome, flush=True)

    # ---------------------------------------------------------------- (5) figure
    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    for d in out_dir.values():
        d.mkdir(parents=True, exist_ok=True)
    edges = np.arange(-FIG_HALF, FIG_HALF + 1e-9, BIN_PX)
    x = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(len(FIG_R), len(BINS), figsize=(13, 7), sharex=True, sharey=True)
    fig_data = {}
    for i, fr in enumerate(FIG_R):
        for j, b in enumerate(BINS):
            ax = axes[i, j]
            rows = [p for s in src if s["bin"] == b for p in s["fig"].get(fr, [])]
            if not rows:
                continue
            pr = np.nanmedian(np.stack([a for a, _ in rows]), 0)
            pm = np.nanmedian(np.stack([m for _, m in rows]), 0)
            fig_data[f"{b} r {fr[0]:g}-{fr[1]:g}"] = {"x": x.tolist(), "ref": pr.tolist(), "model": pm.tolist(),
                                                     "rays": len(rows)}
            ax.plot(x, np.log10(np.maximum(pr, 1e-6)), color=REF_COLOR, lw=2, label="reference")
            ax.plot(x, np.log10(np.maximum(pm, 1e-6)), color=MODEL_COLOR, lw=2, label="current best")
            for e in (-OFF_PX, OFF_PX):
                ax.axvline(e, color="#c8c7c1", lw=1, zorder=0)
            ax.grid(True, color="#e8e7e1", lw=0.5)
            ax.set_title(f"{b}, r {fr[0]:g}-{fr[1]:g} px ({len(rows)} rays)", fontsize=10)
            if i == len(FIG_R) - 1:
                ax.set_xlabel("px across the lens's ridge (+: toward the field direction)")
            if j == 0:
                ax.set_ylabel("log10 light / reference peak")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("Median cross-ray profile about the lens's ridge (grey: the +-2 px ray band)")
    fig.tight_layout()
    fig.savefig(out_dir["report"] / "ray_frame_profiles.png", dpi=110)
    plt.close(fig)

    # ---------------------------------------------------------------- outputs
    per_source = [{"pos": s["pos"], "H": s["H"], "bin": s["bin"],
                   "mu_lens": np.where(s["vis"], s["mu_ref"], np.nan).tolist(),
                   "mu_model": np.where(s["vis"], s["mu_model"], np.nan).tolist(),
                   "line_rms": s["rms1"].tolist(), "near_axis": s["axis"].tolist(), "sided": s["sided"].tolist(),
                   "sheet_ref": s["sheet"]["ref"], "sheet_model": s["sheet"]["model"]} for s in src]
    (out_dir["eval"] / "ray_frame_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size, "control": control,
        "constants": {"d_edges_px": D_EDGES.tolist(), "window_px": WINDOW_PX, "recentre": RECENTRE,
                      "visible": VISIBLE, "fit_from_px": FIT_FROM_PX, "off_px": OFF_PX, "curve_px": CURVE_PX,
                      "slabs_px": SLABS, "bin_px": BIN_PX, "second_px": SECOND_PX, "second_min": SECOND_MIN,
                      "second_prom": SECOND_PROM, "sheet_px": SHEET_PX, "axis_cos": AXIS_COS,
                      "sign_min": SIGN_MIN},
        "base": base, "nominal_mask_check": nom_check, "ridge": ridge, "pastes": pastes, "moved": moved,
        "doubled": doubled, "sheets": sheets, "outcome": outcome, "figure": fig_data,
        "dc_px": dc.tolist(), "per_source": per_source}, indent=2, default=float))

    def f3(v, fmt="{:.2f}"):
        return fmt.format(v) if np.isfinite(v) else "n/a"
    rl = ["| | " + " | ".join(BINS) + " |", "|---|---|---|---|"]
    for key, label, fmt in (
            ("far_cells", "visible far cells (32-63 px)", "{:.0f}"),
            ("visible_share", "visible share of far cells", "{:.0%}"),
            ("median_abs_mu_lens", "median abs(mu_lens) px", "{:.2f}"),
            ("mean_mu_lens_signed", "mean mu_lens (+: toward the field direction) px", "{:+.2f}"),
            ("share_off_2px", "cells > 2 px off nominal", "{:.0%}"),
            ("median_abs_mu_model", "median abs(mu_model) px", "{:.2f}"),
            ("median_model_miss", "median abs(mu_model - mu_lens) px", "{:.2f}"),
            ("share_cells_curved", f"cells > {CURVE_PX:g} px off the lens's own line", "{:.0%}"),
            ("median_model_miss_where_curved", "  model miss there px", "{:.2f}"),
            ("median_line_rms", f"median RMS of a line (d >= {FIT_FROM_PX:g}) px", "{:.2f}"),
            ("median_parabola_rms", "median RMS of a parabola px", "{:.2f}"),
            ("median_centroid_minus_peak", "median abs(centroid - brightest pixel) px", "{:.2f}")):
        rl.append(f"| {label} | " + " | ".join(f3(ridge[b][key], fmt) for b in BINS) + " |")
    pl = ["| paste | centre | mid | edge |", "|---|---|---|---|"]
    for k, v in pastes.items():
        pl.append(f"| {k} | " + " | ".join(f"{v[b]:+.4f}" for b in BINS) + " |")
    ml = [f"| {f} | " + " | ".join(f"{moved[f][b]:+.0%}" for b in BINS) + " |" for f in moved]
    dl = ["| bin | image | profiles | with a secondary | rays (any slab) | on the + side | distance px | height | light |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b in BINS:
        for name in ("ref", "model"):
            v = doubled[b][name]
            dl.append(f"| {b} | {name} | {v['profiles']} | {v['share_with_second']:.0%} | {v['share_rays_any_slab']:.0%} "
                      f"| {f3(v['plus_side_share'], '{:.0%}')} | {f3(v['median_distance_px'], '{:.1f}')} "
                      f"| {f3(v['median_height_ratio'])} | {f3(v['median_light_ratio'])} |")
    sl = ["| bin | rays | n | ref + : - | ref asymmetry | model + : - | model asymmetry |", "|---|---|---|---|---|---|---|"]
    for b in BINS:
        for group in ("near_axis", "across"):
            r_, m_ = sheets[b][group]["ref"], sheets[b][group]["model"]
            sl.append(f"| {b} | {group} | {r_['n']} | {f3(r_['median_ratio_plus_minus'])} | {f3(r_['asymmetry'])} "
                      f"| {f3(m_['median_ratio_plus_minus'])} | {f3(m_['asymmetry'])} |")
    report = (
        f"# Ray-frame measurement inside {es.MODEL[1]} ({args.run})\n\n"
        f"Test frame, {len(src)} sources. Control (the model reproduces its eval to {CONTROL_TOL:g}): **{control}**. "
        f"Nominal ridge-frame masks vs error_split's (pixels differing, first source): {nom_check}.\n\n"
        "## (1) The lens's ridge (d 32-63 px, visible cells)\n\n" + "\n".join(rl) + "\n\n"
        "## (2) The error split about the ridge\n\nPaste gains (FLIP, the model minus the frame with the "
        "reference pasted in the region; ray band +-2 px about the nominal line, the lens's ridge, its mirror "
        "-mu, or the model's ridge).\n\n" + "\n".join(pl) + "\n\n"
        "Share of gaps_mid's nominal paste gain that leaves gaps_mid when the band follows each ridge "
        "(centre / mid / edge):\n\n| ridge | centre | mid | edge |\n|---|---|---|---|\n" + "\n".join(ml) + "\n\n"
        "## (3) Doubled lines (cross-ray profiles, 8 px slabs of d at 32-63 px)\n\n" + "\n".join(dl) + "\n\n"
        "## (4) One-sided sheets (light 2-12 px off each image's own ridge, d 32-63 px; median over rays)\n\n"
        + "\n".join(sl) + "\n\n"
        f"## Outcome\n\n{outcome} (moved {m_edge:+.0%} at the edge; reference near-axis edge asymmetry "
        f"{f3(sh['ref']['asymmetry'])}, model {f3(sh['model']['asymmetry'])}).\n\n"
        "![profiles](ray_frame_profiles.png)\n\n"
        "Design and predictions: decision log 2026-12-07 (ray-frame measurement design row).\n")
    (out_dir["report"] / "ray_frame.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
