# SHARD with LoRE-SD responses: motion correction for sparse multidimensional dMRI

`dwimotioncorrect_lore` corrects motion, susceptibility distortion and signal dropout in diffusion MRI that samples
many combinations of b-value, b-tensor shape (b<sub>Δ</sub>) and echo time with only a few volumes each. It is SHARD's
scattered-slice reconstruction ([Christiaens et al., NeuroImage 2021](https://doi.org/10.1016/j.neuroimage.2020.117437)),
with the per-shell signal model replaced by voxel-wise **LoRE-SD** responses: one fibre ODF per voxel, shared by
all shells, with each shell's signal set by that voxel's response.

![Pipeline overview](pipeline.svg)

- [Why a different signal model](#why-a-different-signal-model)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Simulation examples](#simulation-examples)
- [In vivo](#in-vivo)
- [Options](#options) · [Outputs](#outputs)
- [Practical notes and limitations](#practical-notes-and-limitations)
- [Reproducing the validation](#reproducing-the-validation)

---

## Why a different signal model

SHARD reconstructs every slice of every volume into one motion-free 4-D representation, then registers each
slice (or multiband group) to it. That representation has to predict the signal of every acquired encoding from
the others. SHARD's default uses a separate spherical-harmonic (SH) series per shell. Each shell's order is
limited by its number of volumes (at least 30 % oversampling), and the shells are tied together by a brain-wide
basis estimated from the data (`msshsvd`).

On a sparse multidimensional protocol, this breaks down:

| | SHARD default | LoRE-SD response (this pipeline) |
|---|---|---|
| Unknowns per voxel | one SH series per shell; on the 62-volume protocol 11 of 13 shells get only l = 0 | one ODF (l ≤ 6: 28 coefficients) for all shells |
| Angular information | only in the 2 shells with l = 2 | every anisotropic shell contributes to one ODF |
| Coupling between shells | global: every voxel mixes the same brain-wide shell profiles | per voxel: each voxel's own response R(x, shell, l) |
| Shells | grouped by b only | one placeholder b-value per (b, b<sub>Δ</sub>, TE) |

The figure below shows the per-voxel side of this. WM, GM and CSF have very different profiles over the shells
(top left). The best fit of a voxel's response by SHARD's global basis misses about 40 % at l = 4 (top right). The
sparse protocol leaves SHARD with almost no anisotropic components (bottom left).

![Global vs per-voxel shell coupling](img/coupling.png)

---

## Quick start

Requirements: this branch built (`./build`; `bin/` on `PATH` or call the script by its path), MRtrix3,
[LoRE-SD](https://github.com/SiebeLeysen/LoRE-SD), and python 3 with numpy and scipy.

```bash
# 1. LoRE-SD on the uncorrected data (sparse multidimensional settings)
lore_dwi2fod dwi.mif lore/odf.mif lore/fracs.mif lore/rf.mif -grad grad.txt -mask mask.mif \
             -grid_da 7 -grid_dr 7 -grid_t2 7 -reg 0

# 2. motion, distortion and outlier correction
dwimotioncorrect_lore dwi.mif grad.txt mask.mif out --lore-rf lore/rf.mif --joint \
                      --mb 2 --sorder 2,1 [--field fieldmap.nii.gz --fidx 1] [--sigma 3.5]

# 3. downstream analysis on the corrected data, with the true gradient table
lore_dwi2fod out/dwi_shard.mif corrected/odf.mif corrected/fracs.mif corrected/rf.mif \
             -grad out/grad_shard_true.txt -mask mask.mif -grid_da 7 -grid_dr 7 -grid_t2 7 -reg 0
```

**Inputs.**
- `dwi.mif`: the *original* data. Denoising is fine, but use data that is not yet motion-corrected or resampled:
  slice-level correction needs the acquired slice geometry. If the data were already resampled, add `--volume-only`.
- `grad.txt`: six columns, `x y z b b_delta TE`. For a 4-column table (single TE, linear encoding only), add the two
  columns: `awk '{print $1, $2, $3, $4, 1, 80}' grad4.txt > grad6.txt` (any constant TE).
- `mask.mif`: brain mask in the data's frame; dilate it by 1–2 voxels (`maskfilter mask.mif dilate -npass 2 …`).
- `--mb`, `--sorder`: multiband factor and slice order (`2,1` is interleaved odd/even) of the acquisition.

**Variants.**

```bash
# large motion (e.g. fetal): keep SHARD's spatial regularisation, otherwise poorly covered regions streak
dwimotioncorrect_lore dwi.mif grad.txt mask.mif out --lore-rf lore/rf.mif --joint --mb 2 --sorder 2,1 \
                      --rec-reg 0.005 --rec-zreg 0.001

# SHARD's own per-shell model through the same driver (comparison)
dwimotioncorrect_lore dwi.mif grad.txt mask.mif out_shard --basis shard --lmax 8 --outliers gmm --mb 2 --sorder 2,1

# quick look (3 instead of 6 epochs)
dwimotioncorrect_lore … --epochs short
```

On 8 cores, the 62-volume simulated brain (96 × 96 × 60 voxels) took 20–30 minutes with `--joint`; a small fetal grid took about 2 minutes.

---

## How it works

### Signal model

For voxel **x**, shell s (one (b, b<sub>Δ</sub>, TE) combination) and direction **u**:

$$S(\mathbf{x}, s, \mathbf{u}) \;=\; \sum_{l} R(\mathbf{x}, s, l)\, \sum_{m} c_{lm}(\mathbf{x})\, Y_{lm}(\mathbf{u})$$

- c(**x**): one ODF per voxel (SH up to l = 6, 28 coefficients) for all shells.
- R(**x**, s, l): the voxel's response, which is zonal per shell and order. Orders l > 0 are zero for isotropic
  encodings (b = 0, spherical tensors).
- The response is a non-negative mixture of LoRE-SD's 163 Gaussian atoms over axial diffusivity, radial
  diffusivity and T2: $R(\mathbf{x}) = \sum_k w_k(\mathbf{x})\, A_k$, with $w_k \ge 0$.

SHARD's forward model is unchanged: rigid motion per slice group, slice profile, multiband and, optionally, the
field map. It maps this 4-D representation to each acquired slice, so the reconstruction is a linear least-squares
problem in c for a fixed R, and in w for a fixed c.

### The epoch loop

The default schedule has six epochs. The first five each run steps A to E: two at the volume level, then three per
multiband group. The sixth only reconstructs. The registration target gets sharper each epoch (FWHM 3 → 1.2
voxels).

| Step | What happens | Changed from SHARD because |
|---|---|---|
| **Set-up** | Each (b, b<sub>Δ</sub>, TE) gets a placeholder b-value (200, 500, 800, …); `rf.mif` is reordered to those shells and scaled to max R(s, 0) = 1; `loreatoms` writes the atom matrix | SHARD groups shells by b only, which would merge shapes and echo times |
| **A. Reconstruct** | `dwirecon -response -atoms`: conjugate gradients on the slice-weighted misfit for c (warm start from the previous epoch). With `--joint` (from epoch 2), alternate with a response step: per voxel NNLS on the atom weights (an approximate Newton step on the exact gradient, then a line search on the true objective), then rescale so that max R(s, 0) = 1 | Per-shell SH is under-determined on sparse data; a fixed response from the uncorrected data carries the motion blur into the result |
| **B. Registration target** | Smooth, then project on a low-rank SH basis (`msshsvd`, orders 4 / 2 / 0, capped at what the reconstruction holds) | unchanged |
| **C. Slice weights** | Model the log of each slice's prediction error as *slice position + shell + residual* (median polish). A slice whose residual exceeds 3 robust SDs is down-weighted: w = exp(−(z − 3)² / 2) | SHARD's two-class mixture splits the slices into two classes even when there are few outliers, flagging 15–38 % of clean slices in simulation |
| **D. Register** | `dwislicealign`: rigid, per volume (epochs 1–2), then per multiband group | unchanged |
| **E. Filter motion** | `motionfilter`: median filter over time, aware of the slice order | unchanged |
| **Output** | `mssh2amp` evaluates the final reconstruction for every acquired encoding, on the input grid | the true gradient table is restored for downstream fitting |

![Stage-by-stage comparison with SHARD](img/pipeline_compare.png)

### Why joint response estimation matters

The response that starts the loop comes from LoRE-SD on the *uncorrected* data, so it carries the motion blur of
that data. With the response fixed, the ODF absorbs everything. Re-estimating R from the scattered,
motion-corrected slices removes most of that bias. Within each voxel, the split between R and c has one scale
ambiguity, which the normalisation fixes.

---

## Simulation examples

### Set-up

The truth is a full brain built from a dense in vivo acquisition: Standard Model parameters (microfit) and the
LoRE-SD ODF, scaled per voxel to the measured signal. From it, two protocols are simulated with the same truth,
motion statistics and noise:

| | Sparse | Dense |
|---|---|---|
| Volumes | 62 | 311 |
| Shells (b, b<sub>Δ</sub>, TE) | 13 | 13 |
| Acquisition | 60 slices, multiband 2, interleaved | same |
| Motion | slow drift ≤ 1 mm / 1°, plus 4 transient events (1–2 mm / 1–2°, starting inside a volume) | drift, plus 20 events |
| Dropout | 1 % of shots at 40 % signal | same |
| Noise | Rician σ = 3.5, MP-PCA, Rician floor correction | same |

Every shot (multiband slice pair) is simulated with its own rotated encoding and moved into place.

![Simulated motion](img/motion_traces.png)

Accuracy is measured against the noise-free, motion-free truth:
- signal error (relative RMSE);
- residual motion per shot, after removing the global frame offset;
- ODF angular correlation (ACC) and anisotropy in white matter;
- response error;
- clean slices wrongly down-weighted.

### Results: sparse protocol (62 volumes)

| Method | Signal error | Residual motion median / 95th (mm) | ODF ACC (WM) | Clean slices flagged |
|---|---|---|---|---|
| Static data (no motion) | 3.2 % | – | 0.818 | – |
| Uncorrected | 21.2 % | 0.46 / 2.50 | 0.583 | – |
| SHARD default | 18.5 % | 0.29 / 1.03 | **0.334** | 15.0 % |
| LoRE-SD, fixed response | 12.1 % | 0.30 / 0.78 | 0.763 | 9.8 % |
| LoRE-SD, joint response | 9.4 % | 0.27 / 0.59 | 0.781 | 14.3 % |
| **Joint + robust outliers (default)** | **9.6 %** | **0.27 / 0.61** | **0.786** | **9.0 %** |
| Ceiling (response from motion-free data) | 5.6 % | 0.18 / 0.41 | 0.760 | 8.2 % |

On the sparse protocol, SHARD's default ODFs are *worse than not correcting at all* (ACC 0.33 vs 0.58): with 11 of
13 shells at l = 0, its reconstruction has almost no angular detail. The LoRE-SD pipeline halves the signal error
and brings the ODF close to that of motion-free data (0.79 vs 0.82). All methods found every simulated dropout.

![Sparse simulation: slices](img/slices_sparse.png)

The uncorrected sagittal view shows the slice-to-slice jumps of the transient events. SHARD default removes them
but blurs the b = 2000 images; the joint LoRE-SD response keeps more detail.

### Results: dense protocol (311 volumes)

| Method | Signal error | Residual motion median / 95th (mm) | ODF ACC (WM) | Clean slices flagged |
|---|---|---|---|---|
| Static data (no motion) | 2.3 % | – | 0.926 | – |
| Uncorrected | 19.0 % | 0.49 / 2.26 | 0.807 | – |
| SHARD default | 10.7 % | 0.24 / 0.54 | 0.878 | 38.4 % |
| LoRE-SD, fixed response | 9.5 % | 0.22 / 0.55 | 0.883 | 16.4 % |
| LoRE-SD, joint response | 6.5 % | 0.17 / 0.35 | 0.903 | 33.0 % |
| **Joint + robust outliers (default)** | **6.3 %** | **0.18 / 0.35** | **0.908** | **12.6 %** |

With enough volumes, SHARD default works, but the LoRE-SD pipeline is still more accurate on every measure except
ODF sharpness: its WM |l<sub>4</sub>|/c<sub>00</sub> is 0.38, against 0.48 for SHARD and 0.54 for the truth.

![Dense simulation: slices](img/slices_dense.png)

### All metrics at a glance

![Summary of all metrics](img/summary.png)

![Residual motion over time](img/residual_motion.png)

### Outlier weights

SHARD's two-class mixture (left) down-weights whole blocks of clean slices, many of them at the edge of the brain. The robust rule (right) finds the same simulated dropouts (orange squares) and flags far fewer
clean slices.

![Slice weights](img/outliers.png)

---

## In vivo

On the 62-volume in vivo subset (multiband 2, field map), the final method keeps every shell's mean signal within
−3 % to +4 % of the input and down-weights 1.4 % of slices. Its motion estimates are small (95th percentile
≤ 0.91 mm and ≤ 0.48°). The ODF anisotropy map (right) stays anatomically plausible.

![In vivo slices](img/invivo_slices.png)

![In vivo: per-shell signal ratio](img/invivo_shells.png)

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `--lore-rf rf.mif` | – | LoRE-SD response of the uncorrected data (required with `--basis response`) |
| `--lore-grad table` | `grad` | gradient table of the LoRE-SD fit, if it differs (defines its shell order) |
| `--joint` | off | estimate the response jointly with the ODF (recommended) |
| `--joint-from` / `--joint-alternate` / `--joint-final` / `--joint-steps` | 1 / 1 / 2 / 2 | first epoch (0-based) with response estimation; alternations per epoch and in the last epoch; Newton steps per update |
| `--grid Da,Dr,T2` | `7,7,7` | atom grid; must match the LoRE-SD run |
| `--mb`, `--sorder` | 1, none | multiband factor; slice order (`2,1` = interleaved) |
| `--ssp` | 1 | slice sensitivity profile (Gaussian width or file) |
| `--volume-only` | off | volume-level correction only (for data that were already resampled) |
| `--field map --fidx i` | none | B0 field map (Hz) on the DWI grid and the volume it is aligned to; phase encoding must be in the header |
| `--sigma noise` | none | raw noise level (number or map): correct the Rician floor first |
| `--rec-reg`, `--rec-zreg` | 0, 0 (response), 0.005, 0.001 (shard) | spatial regularisation of the reconstruction |
| `--outliers robust\|gmm\|none`, `--outlier-threshold` | robust, 3 | slice outlier rule and its threshold (robust SDs) |
| `--reg-target smooth\|raw`, `--reg-iter` | smooth, 10 | registration target and iterations |
| `--epochs default\|long\|short` | default | 6, 8 or 3 epochs |
| `--lmax` | 6 | ODF order (and SHARD's maximum per-shell order with `--basis shard`) |
| `--zpad` | 4 | padding of the reconstruction grid in z |
| `--basis response\|shard` | response | LoRE-SD responses, or SHARD's per-shell model |
| `--cold-start` | off | solve every reconstruction from zero (SHARD's behaviour) |
| `--shard-bin`, `--python`, `--nthreads` | this folder, current, all | where the commands are, the python to run helpers, threads |

## Outputs

| File | Content |
|---|---|
| `dwi_shard.mif` | corrected DWI: every acquired encoding, on the input grid |
| `grad_shard_true.txt` | the true gradient table for `dwi_shard.mif` |
| `motion.txt` | rigid motion per slice group (6 parameters per row) |
| `sliceweights.txt` | weight per slice (slices × volumes) |
| `slice_error.txt` | prediction error per slice (input of the outlier rule) |
| `odf_shard.mif` | reconstructed per-voxel spherical function (the ODF up to scale) |
| `response_shard.mif` | (`--joint`) estimated response per voxel, shell and order |
| `shells.json` | placeholder b-value ↔ (b, b<sub>Δ</sub>, TE) and volumes per shell |

---

## Practical notes and limitations

- **Mask.** Use a brain mask in the data's frame, dilated by 1–2 voxels. Maternal or other non-brain tissue that
  moves differently pulls the registration towards its own motion.
- **Large motion.** Without spatial regularisation, grid regions covered by few slices show streaks along the
  slice planes. Use `--rec-reg 0.005 --rec-zreg 0.001`.
- **ODF sharpness.** The joint response trades some high-order sharpness for accuracy: |l<sub>4</sub>| is about 30 %
  below the truth. For tractography, LoRE-SD's own response regularisation on the corrected data sharpens the ODFs,
  but overshoots the truth by about 40 %. Use `-reg 0` for microstructure.
- **Simulation caveats.** The simulation uses the same Gaussian compartments that LoRE-SD assumes, and each
  condition is a single motion and noise realisation. Eddy currents are not modelled.
- **Atom grid.** Keep `--grid` equal to the LoRE-SD run. With a single echo time, keep the T2 grid at 7: the T2
  dimension is then redundant but harmless. A T2 grid of 1 leaves only the free-water atom.

## Reproducing the validation

The simulation, every run above, the scores and the figures are produced by the scripts in microfit:
- `scripts/sim/make_truth.py`, `make_shard_sim.py`, `evaluate_runs.py`;
- `scripts/sim/run_report.sh`, which runs everything;
- `report/`, which makes the figures and the full PDF report.

`rician_correct`, `mifio.py` and `src/dwi/micro/atoms.h` are copies of the microfit versions; keep them in sync.
The overview figure is drawn by [`make_pipeline_svg.py`](make_pipeline_svg.py).
