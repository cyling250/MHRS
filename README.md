# MHRS — Marker-guided Homography RANSAC Stabilization

Reference implementation of **MHRS**, a method that removes camera-induced vibration from
vision-based displacement measurements of vibrating structures.

A camera on a tripod, or on any vibrating platform, is itself excited by ambient motion. On the
image plane this ego-motion is added to the true motion of the structure, so the measured
displacement is contaminated and can even mask the structural response. Homography-based
compensation removes it, but its accuracy depends on the image points that define the homography
belonging to the static background. Existing methods select those points manually, or screen them
spatially within single frames, and both routes break down when the background is defocused at
long focal lengths.

MHRS needs no manual reference region. Candidates are deployed automatically on a
texture-adaptive grid and tracked over the whole sequence; each trajectory is classified by its
difference from the trajectory of a printed marker attached to the structure, which cancels the
camera motion common to both; a robust estimation chain then returns the frame-wise camera motion
and the corrected structural displacement, together with a self-check that bounds when the estimate
is valid.

## Method

Three cascaded modules, implemented in `src/core/`.

**Module A — background point extraction** (`stabilization.select_and_track_background_candidates`,
`stabilization.classify_by_marker_differential`)

- Candidates are deployed on a texture-adaptive grid: the frame is split into 80 px cells and the
  strongest-texture 41 px block inside each cell is seeded as a candidate (2 per cell by default).
- Every candidate is tracked over the full sequence by NCC block matching.
- Each trajectory is compared with the marker trajectory that carries the same camera motion.
  Points rigidly attached to the structure have a vanishing differential and are rejected
  (`rel_thresh = 0.03`). The test is scale-free and does not assume the background is the majority.

**Module B — full-sequence tracking** (`stabilization.track_ncc_all_frames`)

NCC block matching with a 41 px block, a ±24 px search margin sized to the inter-frame
displacement, a first-frame template, and parabolic sub-pixel refinement. Tracking stops below
`ncc_min = 0.5`; only points valid over the whole sequence are kept. Optical flow (LK) is kept only
as an ablation arm.

**Module C — robust estimation and failure self-check** (`stabilization.estimate_camera_motion`)

1. Temporal inlier consistency voting (`vote_thresh = 0.75`) followed by a RANSAC homography fit
   (`ransac_thresh = 2.0` px).
2. Removal of points whose residual still correlates with the marker motion (`corr_thresh = 0.5`).
3. Guards computed on the final inlier set: coverage margin ≥ 0, extrapolation p95 ≤ 1.0 px,
   leave-one-out p95 ≤ 1.5 px.
4. If the guards fail, the estimate degrades to a translation found from the largest consistent
   cluster (`resid_rms_px = 3.0`, measurement axis only).
5. Fewer than 4 consistent points at any stage marks the frame series as `failed`; the code does
   not fall back silently to an identity transform.

Structural displacement comes from an ArUco marker printed on the structure
(`DICT_4X4_50`, id = 2, 66.7 mm black square) through PnP; the pixel scale is the median PnP depth
divided by the focal length of the measurement axis. Correction is applied on the marker
displacement, which is numerically equivalent to warping every frame. Input frames are optionally
pre-processed with CLAHE (`--clahe`, on by default for the paper configuration).

## Repository layout

```
.
├── src/
│   ├── core/            aruco.py, stabilization.py — the pipeline itself
│   ├── utils/           camera, calibrate, metrics, plot, mock,
│   │                    sensor_calibrate, sensor_eval, cam_spectrum,
│   │                    shift_estimator, traj_cache, est_cache
│   ├── experiment*_*.py experiment drivers (see the table below)
│   └── generate_aruco_board.py
├── scripts/             calibration, time-alignment and verification CLIs
├── tests/               smoke tests, no experiment data required
├── requirements.txt
└── pyproject.toml
```

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

## Data layout

Videos, calibration results and experiment outputs are **not** part of this repository. The
scripts expect the following local tree; substitute your own recordings and keep the naming.

| Path | Content |
|---|---|
| `res/cut/<segment>.mov` | Video segments (calibration / static / vibrating parts of one take) |
| `res/cut/manifest.json` | Segment bookkeeping: slice boundaries, event times, zero-baseline windows |
| `res/acc/processed/<key>_prep.csv` | Accelerometer reference, 200 Hz, voltage (mV), `t_s, acc_mV_prep` |
| `out/calib/<segment>_calib.json` | Intrinsics and distortion from `scripts/calibrate_cli.py` |
| `out/<segment>/shift_estimate/shift_params.json` | Time alignment and axis sign from `scripts/align_theta.py` |
| `out/<segment>/cam_spectrum/cam_spectrum.npz` | Measured camera-motion spectrum, carrier for the synthetic experiments |
| `out/` | Every experiment output (CSV, JSON, figures) |

Segment names encode the focal length used, for example `24mm`, `50mm`, `70mm`, `135mm`,
`200mm`, with `_calib`, `_static` and `_motion` suffixes for the three parts of a take.

## Running the pipeline

Calibrate the camera, then align video time with the accelerometer, then run the pipeline. The
analysis window is chosen before looking at the results and is not tuned afterwards.

```bash
# 1. Camera calibration (square size in mm; add --fix-pp when pose coverage is poor)
python scripts/calibrate_cli.py res/cut/135mm_calib.mov --square-size 30 --out out/calib

# 2. Time alignment: theta from the static anchor, two-stage cross-correlation
python scripts/align_theta.py --name 135mm_motion --raw res/raw/<take>.mov \
    --accel res/acc/processed/135_prep.csv --static-window 12.0,20.0 --acc-lead 0.0

# 3. Main pipeline: camera motion estimate, diagnostics and dy_series
python src/utils/shift_estimator.py --name 135mm_motion \
    --video res/cut/135mm_motion.mov --calib out/calib/135mm_calib.json \
    --accel res/acc/processed/135_prep.csv --frames 5994 --start 697 \
    --assume-aligned --vib-axis 0
```

`shift_estimator.py` accepts `--clahe/--no-clahe` (default on), `--refine` and `--target-id`. The
alignment flags of `align_theta.py` describe your own recording; `--static-window` takes the
start and end of the stationary anchor in seconds and `--acc-lead` the accelerometer lead.

## Experiments

Each driver is a standalone script; `--list` prints the plan without running anything, and
`--fresh` ignores cached runs.

| Script | What it produces |
|---|---|
| `src/experiment2_ablation.py --name 135mm` | Real-vibration results and the ablation arms (module A/B/C, guard controls) |
| `src/experiment3_parameter_sensitivity.py` | One-at-a-time sensitivity over the ten pipeline parameters |
| `src/experiment4_cliff_refine.py` | Dense scan around the sensitivity cliffs |
| `src/experiment8_robustness.py` | Perturbation envelope: illumination, noise, amplitude, blur |
| `src/experiment9_thinning.py` | Usable-background sweep by thinning the candidate set |
| `src/experiment10_method_comparison.py --scenario 135mm` | Comparison against representative published methods |
| `scripts/focal_motion_verify.py --name 135mm_motion` | Cross-focal-length verification metrics |
| `scripts/compare_real_motion_methods.py --scenario 135mm_motion` | The same comparison on real camera-motion video |
| `scripts/zero_baseline_real.py --seg 135mm` | Zero-baseline check on a stationary window (camera truth = 0) |
| `scripts/robustness_sixseed_analysis.py` | Aggregates multi-seed robustness runs into mean ± SD and k/n |

`src/utils/cam_spectrum.py` builds the synthetic carrier used by the sensitivity, robustness and
thinning experiments from a measured camera-motion series:

```bash
python src/utils/cam_spectrum.py --dy-series out/135mm_motion/shift_estimate/dy_series.npz \
    --out out/135mm_motion/cam_spectrum
```

## Tests and lint

```bash
python -m pytest -q                 # 10 smoke tests, synthetic data only
ruff check src scripts tests
```

The smoke tests cover module imports, NCC recovery of a known shift, the marker-differential
classifier, the guard/fallback chain and an end-to-end synthetic two-layer motion, so they run
without any video.

## Notes

- Parameters live in `PIPELINE_PARAMS` (`src/utils/shift_estimator.py`) and in the `DEFAULT_CFG`
  of `src/core/stabilization.py`; the experiment drivers import them instead of duplicating values.
- The accelerometer channel is a voltage record, not engineering units. A sensitivity
  `k = 0.002045 m/s² per mV` is used after calibration against a reference accelerometer; refine it
  for your own sensor chain (`src/utils/sensor_calibrate.py`).
- The homography model assumes a roughly planar background and camera motion dominated by
  rotation. When the camera translates and the background is much farther than the structure, the
  background estimate cannot compensate the parallax of the structure.
- The reference displacement is reconstructed from the accelerometer with a single-frequency model
  (−a/ω₀²), which is valid inside the structural damping band.

## Citation

If you use this code, please cite the accompanying paper. The reference will be completed once the
paper is published.

## License

MIT, see [LICENSE](LICENSE).
