"""Splat step 6: the trained splat model and fixed input frames, for timing it in Unity (decision
log 2026-12-04, engine build).

    uv run python experiments/03_train_network/export_splat.py --run default

Writes
- outputs/03_train_network/<run>/ray_splat/export/glare_params_splat<tag>_rayfp16.bytes and .json:
  train_splat.py's weights ([ray_bright][LineMLP], float32 little-endian) and their engine layout
  (ray_bright's, fp16 rays as the timed ray_bright, plus lineParamCount; mips as trained). Unity
  loads them with -ngWeights / -ngLayout.
- outputs/04_timing/inputs/<frame>.f32 and inputs.json: raw float32 RGBA frames (unity_parity.py
  write_rgba: row 0 = texel y = 0), which Unity reads with -ngInput in place of the camera colour,
  so the splats are timed on frames with known sources: the 12 HDRI crops (the pre-registered
  timing condition (iv)), the point grid's validation and test frames, and synthetic stress frames
  (STRESS_COUNTS lone white pixels of luminance STRESS_LIGHT at seeded random positions, at least
  STRESS_SPACING px apart, so every one is a splat source: the cost per source). inputs.json lists
  each frame's size and its splat sources (s > 0, glare.slang splat_weight) as Python counts them,
  to check Unity's splatSources against.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import slangpy as spy
import torch

from neuralglare.io import read_hdr
from neuralglare.paths import run_dir

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "03_train_network"))
sys.path.insert(0, str(ROOT / "experiments" / "02_slang_plumbing"))
import train_points as tp
import train_splat as ts
from train_levels import engine_layout, line_mlp
from unity_parity import write_rgba

TIMING_INPUTS = ROOT / "outputs" / "04_timing" / "inputs"
CROP_VIEWS = ("center", "mid", "corner")
STRESS_COUNTS = (100, 1000, 10000)
STRESS_LIGHT = 1e4      # the point grid's intensity: s = 1
STRESS_SPACING = 3      # px between sources (Chebyshev): each pixel's 3x3 holds only itself
STRESS_SEED = 0


def crops():
    """{name: frame} of the HDRI crops in data/inputs (<scene>_<view>.exr)."""
    paths = sorted(p for p in (ROOT / "data" / "inputs").glob("*.exr")
                   if p.stem.rsplit("_", 1)[-1] in CROP_VIEWS)
    return {p.stem: read_hdr(str(p))[..., :3] for p in paths}


def stress(shape, n, seed=STRESS_SEED):
    """n lone white pixels of luminance STRESS_LIGHT on a black frame, at random cells of a
    STRESS_SPACING grid (so no two share a 3x3)."""
    h, w = shape[:2]
    rows, cols = h // STRESS_SPACING, w // STRESS_SPACING
    assert n <= rows * cols, f"{n} sources don't fit {rows} x {cols} cells"
    cells = np.random.default_rng(seed).choice(rows * cols, n, replace=False)
    img = np.zeros((h, w, 3), np.float32)
    img[(cells // cols) * STRESS_SPACING, (cells % cols) * STRESS_SPACING] = STRESS_LIGHT
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=tp.RUNS, default="default")
    ap.add_argument("--tag", default="_lr0.001", help="train_splat.py's run tag")
    args = ap.parse_args()

    spy.set_allow_torch_fallback(True)
    device = spy.create_torch_device(type=spy.DeviceType.vulkan, include_paths=[ROOT / "slang"])
    module = spy.Module.load_from_file(device, "train_glare.slang")

    # the weights: ray_bright's buffer with LineMLP appended, as train_splat.py saved it
    split, bank, shape = tp.load_bank(args.run)
    mips = ts.BASE_ARGS["mips"]
    n_levels = tp.level_count(tp.prepare(module, np.zeros(shape, np.float32), mips=mips)[0])
    off = ts.offsets(module, n_levels)
    fits = Path(run_dir(tp.EXPERIMENT, args.run, "fits", ts.STUDY))
    params = np.load(fits / f"train_splat{args.tag}_params.npy").astype("<f4")
    assert params.size == off.line + line_mlp(module).param_count, (
        f"{params.size} parameters, expected {off.line} (ray_bright) + {line_mlp(module).param_count} (LineMLP)")
    layout = engine_layout(module, n_levels, True, "input", cross=True, bright=True,
                           ray_storage="fp16", line=True)
    layout["mips"] = mips
    export = ROOT / run_dir(tp.EXPERIMENT, args.run, "export", ts.STUDY)
    name = f"glare_params_splat{args.tag}_rayfp16"      # the tag has dots: no with_suffix
    weights = export / f"{name}.bytes"
    params.tofile(weights)
    (export / f"{name}.json").write_text(json.dumps(layout, indent=2))
    print(f"wrote {weights} ({params.size} floats) and {name}.json")

    # the input frames, with Python's splat source count
    frames = {f"points_{key}": img for key, (img, _, _) in
              tp.eval_frames(args.run, split, bank, shape).items()}
    frames |= crops()
    frames |= {f"splat_stress_{n}": stress(shape, n) for n in STRESS_COUNTS}
    TIMING_INPUTS.mkdir(parents=True, exist_ok=True)
    listing = []
    for name, img in frames.items():
        img = np.ascontiguousarray(img, np.float32)
        h, w = img.shape[:2]
        src = torch.from_numpy(img).cuda()
        s = module.splat_weight_pass(texel=spy.grid((h, w)), src=src)
        n = int((s > 0).sum().item())
        write_rgba(TIMING_INPUTS / f"{name}.f32", img)
        listing.append({"name": name, "width": w, "height": h, "splat_sources": n})
        print(f"{name}: {w}x{h}, {n} splat sources")
    (TIMING_INPUTS / "inputs.json").write_text(json.dumps(
        {"frames": listing, "weights": weights.relative_to(ROOT).as_posix(),
         "stress": {"light": STRESS_LIGHT, "spacing_px": STRESS_SPACING, "seed": STRESS_SEED}},
        indent=2))
    print(f"wrote {len(listing)} frames to {TIMING_INPUTS}")


if __name__ == "__main__":
    main()
