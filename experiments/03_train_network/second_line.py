"""Second-line oracle (decision log 2026-12-07, second-line oracle design row): are the edge's
second lines beside the rays worth FLIP, and could a network learn where they go?

Stage 0 (this file; stage 1 is added only if stage 0 clears the gate): the reference pasted into
the second-line pixels only. ray_frame.py's detector runs on the reference's cross-ray profiles
(8 px slabs of d at 32-63 px, field-signed c); where it finds a secondary peak, every pixel of that
slab's wedge within +-HALF_PX of it is pasted. Control: the same, at the position mirrored across
the main peak. The current best's output (error_split.model_output) on the test point grid.

    uv run python experiments/03_train_network/second_line.py --run default

Writes outputs/03_train_network/<run>/second_line/{eval,report}/second_line_stage0*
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
import gaps_oracle as go
import ray_frame as rf
import train_points as tp  # puts 02_slang_plumbing on sys.path
from train_levels import environment

STUDY = "second_line"
HALF_PX = 1.5                           # px across the secondary peak: pasted
GATE = 0.0022                           # edge paste gain (10 delta_coma)
CONTROL_TOL = 1e-5
BINS = ("centre", "mid", "edge")


def masks_for(g, Lr, sign, K):
    """K x K masks of the second-line pixels and of their mirror across the main peak, and the
    detections [(ray, slab, main x, second x, height ratio)]."""
    line, mirror = np.zeros((K, K), bool), np.zeros((K, K), bool)
    found = []
    for k in range(cl.SPIKES):
        for j, (lo, hi) in enumerate(itertools.pairwise(rf.SLABS)):
            half = lo * np.tan(np.pi / cl.SPIKES) - 0.5
            x, p = rf.profile(Lr, g, g["slabs"][k][j], sign[k], lambda d: 0.0 * d, half)
            t = rf.second_peak(x, p)
            if t is None or t[1] is None:
                continue
            x1, x2 = t[0], t[1]
            slab = (g["ray"] == k) & (g["d"] >= lo) & (g["d"] < hi)
            c = sign[k] * g["c"]
            line |= slab & (np.abs(c - x2) <= HALF_PX)
            mirror |= slab & (np.abs(c - (2 * x1 - x2)) <= HALF_PX)
            found.append((k, j, float(x1), float(x2), float(t[2])))
    return line, mirror, found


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
    g = rf.frame_geometry(K)

    def score(frame):
        return tp.summarize(tp.window_records(frame, ref, pos, size, ppd))

    base = score(out)
    saved = json.loads((Path(run_dir(tp.EXPERIMENT, args.run, "eval", es.MODEL[0]))
                        / f"{es.MODEL[1]}_eval.json").read_text())["results"]["trained"]["summary"]
    control = all(abs(base[b]["flip"] - saved[b]["flip"]) <= CONTROL_TOL for b in BINS)
    print(f"control (the model reproduces its eval): {control}", flush=True)

    lines, mirrors, per_source = [], [], []
    for (px, py), fs, gs in go.crops(out, ref, pos, K):
        H = tp.field_height(px, py, w, h)
        sign, _, _ = rf.orientation(px, py, w, h)
        Lr = rf.full_lum(ref, fs, gs, K)
        line, mirror, found = masks_for(g, Lr, sign, K)
        lines.append(line)
        mirrors.append(mirror)
        inside = np.zeros((K, K), bool)
        inside[gs] = True
        per_source.append({"pos": (int(px), int(py)), "H": H, "bin": rf.hbin(H), "detections": found,
                           "line_px": int((line & inside).sum()), "mirror_px": int((mirror & inside).sum()),
                           "overlap_px": int((line & mirror & inside).sum())})
        print(f"source {len(per_source)}/{len(pos)} H {H:.2f}: {len(found)} second lines, "
              f"{per_source[-1]['line_px']} px (mirror {per_source[-1]['mirror_px']})", flush=True)

    results, gains = {"model": base}, {}
    for name, ms in (("second lines", lines), ("mirror control", mirrors),
                     ("second lines + mirror", [a | b for a, b in zip(lines, mirrors)])):
        results[name] = score(rf.paste_each(out, ref, pos, ms, K))
        gains[name] = {b: base[b]["flip"] - results[name][b]["flip"] for b in BINS}
        print(f"paste {name}: " + " / ".join(f"{gains[name][b]:+.4f}" for b in BINS), flush=True)

    counts = {}
    for b in BINS:
        S = [s for s in per_source if s["bin"] == b]
        n_slabs = len(S) * cl.SPIKES * (len(rf.SLABS) - 1)
        counts[b] = {"sources": len(S), "detections": sum(len(s["detections"]) for s in S),
                     "share_of_slabs": sum(len(s["detections"]) for s in S) / max(n_slabs, 1),
                     "line_px": sum(s["line_px"] for s in S), "mirror_px": sum(s["mirror_px"] for s in S),
                     "overlap_px": sum(s["overlap_px"] for s in S)}
    gate = gains["second lines"]["edge"] >= GATE
    ratio = (gains["mirror control"]["edge"] / gains["second lines"]["edge"]
             if gains["second lines"]["edge"] > 0 else float("nan"))
    print(f"gate (edge >= {GATE:g}): {gate}; mirror / line at the edge {ratio:.2f}", flush=True)

    out_dir = {s: Path(run_dir(tp.EXPERIMENT, args.run, s, STUDY)) for s in ("eval", "report")}
    for d in out_dir.values():
        d.mkdir(parents=True, exist_ok=True)
    (out_dir["eval"] / "second_line_stage0_eval.json").write_text(json.dumps({
        "environment": environment(device), "model": es.MODEL, "K": K, "window_px": size, "control": control,
        "half_px": HALF_PX, "gate": GATE, "passed": bool(gate), "results": results, "gains": gains,
        "mirror_over_line_edge": ratio, "counts": counts, "per_source": per_source}, indent=2, default=float))

    table = ["| paste | FLIP centre | FLIP mid | FLIP edge | gain centre | gain mid | gain edge |",
             "|---|---|---|---|---|---|---|",
             "| (none: the model) | " + " | ".join(f"{base[b]['flip']:.4f}" for b in BINS) + " | | | |"]
    for name in gains:
        table.append(f"| {name} | " + " | ".join(f"{results[name][b]['flip']:.4f}" for b in BINS) + " | "
                     + " | ".join(f"{gains[name][b]:+.4f}" for b in BINS) + " |")
    ct = ["| bin | sources | detections | share of (ray, slab) | line px | mirror px | overlap px |",
          "|---|---|---|---|---|---|---|"]
    for b in BINS:
        c = counts[b]
        ct.append(f"| {b} | {c['sources']} | {c['detections']} | {c['share_of_slabs']:.0%} | {c['line_px']} "
                  f"| {c['mirror_px']} | {c['overlap_px']} |")
    report = (f"# Second-line oracle, stage 0, inside {es.MODEL[1]} ({args.run})\n\n"
              f"The reference pasted into the pixels within +-{HALF_PX:g} px of each secondary peak ray_frame.py's "
              f"detector finds (8 px slabs of d at 32-63 px), and, as the control, at the position mirrored across "
              f"the main peak. Test point grid, medians over the {len(pos)} windows. Control (the model reproduces "
              f"its eval to {CONTROL_TOL:g}): **{control}**.\n\n" + "\n".join(table) + "\n\n" + "\n".join(ct) + "\n\n"
              f"**Gate** (second-line paste >= {GATE:g} at the edge): {gains['second lines']['edge']:+.4f}, "
              f"**{'passed: stage 1 runs' if gate else 'FAILED: stop, the second lines cannot pay'}**. "
              f"Mirror control / second lines at the edge: {ratio:.2f}.\n\n"
              "Design and predictions: decision log 2026-12-07 (second-line oracle design row).\n")
    (out_dir["report"] / "second_line_stage0.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
