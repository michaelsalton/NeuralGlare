# Accuracy improvement: the rays' cross-section

Started 2026-11-26, after the efficiency work (decision log 2026-11-26).

## Where we are

`ray_bright` (the current best): validation FLIP 0.040928, test FLIP 0.0317 / 0.0384 / 0.0659 (centre / mid / edge), edge/centre 2.08×. Criterion (2) fails on the **centre** bin: the FFT's centre kernel scores 0.0123 there, and the centre has no coma, so the gap isn't about spatial variation. The model can't draw the lens's ray shape.

**Error split** (scratch; the exact reference pasted into one region of every window, re-scored; regions as `ceiling.far_masks`):

| Region made exact | centre | mid | edge |
|---|---|---|---|
| model as is | 0.0317 | 0.0384 | 0.0659 |
| core (< 5.25 px) | −0.0007 | −0.0006 | −0.0007 |
| annulus (5.25–9 px) | −0.0007 | −0.0009 | −0.0010 |
| **far rays (±2 px, ≥ 9 px)** | **−0.0234** | **−0.0286** | **−0.0325** |
| far glow | −0.0040 | −0.0048 | −0.0201 |
| (glow at 32–127 px) | −0.0039 | −0.0044 | −0.0145 |
| model's rays, light per ray exact | −0.0005 | −0.0030 | −0.0032 |
| model's rays, light per ray × 3 segments exact | −0.0001 | −0.0029 | −0.0051 |

- The core is done (the core loss and taps worked).
- The rays' **brightness and falloff along the ray are right**. The cost is the shape **across** the ray.
- Across the ray (16–48 px): odd rays rms width 0.42 px (lens) vs 0.63 px (model), light within 0.7 px 93 % vs 75 %; even rays 0.67 vs 0.72 px. Peak : nearby glow 489 (lens) vs 3715 (model): the model's line is too wide and has nothing around it.
- Between the rays the model is often exactly 0 where the lens has 1e-10–1e-7 of the source. Since 1 mip there is no wide term.

## Step 0: ray cross-section oracle (`ceiling.py`)

What class of profile across the ray is enough, and is the centre bin a *line* problem or a *skirt* problem? Design and pre-registered questions in the decision log (2026-11-26).

- [x] Prototype on 3 sources (scratch). Found that the floor needs colour per channel and per 1 px of radius, and that widths must vary with r (power law) and carry an offset
- [x] Code in `ceiling.py`: `xs_*` oracles, `separable_rays` run in a process pool; smoke test passes (energy to 1e-14)
- [x] Full run: `uv run python experiments/03_train_network/ceiling.py --run default`
- [x] Result row in the decision log (2026-11-26): **the first fix is the line, in every bin**
- [x] Split the line gap (scratch `xs_grey.py`): colour across the ray 0.0016 / 0.0027 / 0.0040, width / position 0.0157 / 0.0204 / 0.0318. **A grey cross filter is enough for now**
- [x] The streak's own cross width (scratch `streak_width.py`, cross filter off, point at the centre): see the table below. **Only the diagonal odd rays are too wide**; pass 1 adds about half the blur
- [x] Options 1–3 for the odd rays, geometry only (scratch `streak_options.py`, the streak in NumPy, matches Slang on all 14 rays): **none reaches 0.43 px cleanly** (table below)
- [ ] Measure the structural options the same way: rays at finer resolution across (option 4), or pass 1 as a precomputed line-coverage kernel
- [ ] Pick and pre-register the odd rays' change

Odd rays 1 / 3 / 5, rms width at 16–48 px (lens 0.43), and what each option costs along the ray:

| Option | Width (px) | Side effect |
|---|---|---|
| baseline | 0.60 / 0.67 / 0.58 | none |
| (1) sharpening cross filter, ε = 0.1 | 0.51 / 0.60 / 0.50 | 6–7 % of the light negative |
| (1) ε = 0.3 | 0.45 / 0.53 / 0.46 | 17–18 % negative, min −0.11 to −0.16 of peak |
| (2) nearest-texel pass 1 | 0.52 / 0.61 / 0.53 | 10–29 % ripple along the ray, more wobble |
| (3) per-ray lengths, passes 2, 3 | 0.48 / 0.42 / 0.54 | 17–40 % ripple; ray 3 reaches 70 px |
| (2) + (3) | 0.37 / 0.33 / 0.49 | 34–43 % ripple, twice the wobble |
| (3′) one common scale per ray | 0.55 / 0.51 / 0.57 | ray 3 at the bound, 32 % ripple |

Why: a gather of bilinear taps trades sharpness across a diagonal line for smoothness along it. Removing the interpolation shows the pixel grid as beads along the ray. Passes 2–3 alone leave ≈ 0.42–0.45 px, so fixing pass 1 can't reach the target either.

Streak cross-section, rms width across the ray at 16–48 px (pixel level, luminance):

| Ray k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Family | even | odd | even | odd | even | odd | even | odd | even | odd | even | odd | even | odd |
| Model streak | 0.00 | 0.60 | 0.60 | 0.67 | 0.68 | 0.58 | 0.62 | 0.00 | 0.62 | 0.58 | 0.68 | 0.67 | 0.60 | 0.60 |
| Lens (H ≈ 0) | 0.72 | 0.43 | 0.69 | 0.43 | 0.68 | 0.43 | 0.69 | 0.33 | 0.69 | 0.43 | 0.68 | 0.43 | 0.69 | 0.43 |

By pass (rms after pass 1 / 2 / 3): 0.38–0.51 / 0.52–0.59 / 0.58–0.68 px.

Full run (35 test PSFs, median FLIP):

| Oracle | centre | mid | edge |
|---|---|---|---|
| `xs_exact` (floor) | 0.0023 | 0.0023 | 0.0025 |
| `xs_line` | 0.0144 | 0.0153 | 0.0301 |
| `xs_line_bg` | 0.0129 | 0.0142 | 0.0262 |
| `xs_line_skirt` | 0.0125 | 0.0136 | 0.0204 |
| `xs_line_cskirt` | 0.0118 | 0.0131 | 0.0202 |
| `xs_line_cskirt_bg` | 0.0125 | 0.0136 | 0.0189 |
| `ray_bright` (the model) | 0.0317 | 0.0384 | 0.0659 |

Fitted at 16 px: line σ 0.39 / 0.42 / 0.39 px (width constant along the ray on axis, ∝ r^0.25 at the edge); Lorentzian wings γ 0.57–0.71 px at 11 / 11 / 44 % of the line; flat glow ≈ 8e-6 per px (negligible).

The prototype table below was 3 sources and overstated the edge skirt's value (its edge source: `xs_line` 0.047 vs the 0.030 median).

Prototype (3 sources, H = 0.00 / 0.55 / 0.88; indicative, not the 35-source medians):

| Oracle | H = 0.00 | H = 0.55 | H = 0.88 |
|---|---|---|---|
| `xs_exact` (floor) | 0.0023 | 0.0022 | 0.0025 |
| `xs_line` | 0.0145 | 0.0151 | 0.0469 |
| `xs_line_bg` | 0.0129 | 0.0139 | 0.0341 |
| `xs_line_skirt` | 0.0123 | 0.0135 | 0.0234 |
| `xs_line_cskirt` | 0.0117 | 0.0130 | 0.0234 |
| `xs_line_cskirt_bg` | 0.0123 | 0.0135 | 0.0201 |

## Step 1: candidate changes (after the oracle)

Ordered by the oracle (decision log 2026-11-26, result row).

- **A sharper ray line, first, in every bin** (≤ 0.017 / 0.023 / 0.036). The lens's line is σ ≈ 0.4 px; the streak's bilinear taps at fractional positions blur it by up to ≈ 1 px per pass, depending on the ray's angle. `RayMLP`'s weights are a softmax (positive), so the cross filter can only widen, never sharpen: the streak itself has to stop blurring. Options: taps placed so the offset across the ray is a whole number of pixels, interpolation along one axis only, or the rays at a finer sub-pixel resolution across the ray. Per-channel cross weights if the grey-line split says colour matters.
- **The line's wings** (≤ 0.002 centre, 0.011 edge). A narrow heavy-tailed skirt (γ ≈ 0.6–0.7 px), mostly at the edge: probably a wider cross filter with field-dependent weights once the line is sharp. Needed for criterion (2) (`xs_line` alone: edge/centre 2.09×).
- ~~A faint wide glow~~: the fitted flat glow is ≈ 8e-6 per px and worth ≤ 0.002; not pursued for now.

Accuracy rule as in Step 2 of the plan (δ_coma = 0.000218); each change also gets a timing against the efficiency budget (`26-11-23_Efficiency-Improvment.md`), since the rays are already 65 % of the frame.
