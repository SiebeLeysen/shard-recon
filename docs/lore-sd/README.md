# SHARD with LoRE-SD responses: motion correction for sparse multidimensional dMRI

`dwimotioncorrect_lore` corrects motion, susceptibility distortion and signal dropout in diffusion MRI that samples
many combinations of b-value, b-tensor shape (b<sub>Δ</sub>) and echo time with only a few volumes each. It is SHARD's
scattered-slice reconstruction ([Christiaens et al., NeuroImage 2021](https://doi.org/10.1016/j.neuroimage.2020.117437)),
with the per-shell signal model replaced by voxel-wise **LoRE-SD** responses: one fibre ODF per voxel, shared by
all shells, with each shell's signal set by that voxel's response.

![Pipeline overview](pipeline.svg)

- [Why a different signal model](#why-a-different-signal-model)
- [Quick start](#quick-start)
- [How it works](#how-it-works): [signal model](#signal-model) · [what is optimised](#what-is-optimised) ·
  [the epoch loop](#the-epoch-loop) · [the joint model](#the-joint-model)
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
- `grad.txt`: six columns, `x y z b b_delta TE`, or a conventional four-column `x y z b` table (linear encoding,
  one echo time), which is used as is.
- `mask.mif`: brain mask in the data's frame; dilate it by 1–2 voxels (`maskfilter mask.mif dilate -npass 2 …`).
- `--mb`, `--sorder`: multiband factor and slice order (`2,1` is interleaved odd/even) of the acquisition.

**Variants.**

```bash
# large motion (e.g. fetal): keep SHARD's spatial regularisation, otherwise poorly covered regions streak,
# and smooth the response as well, otherwise it rings at sharp tissue boundaries (see "Response smoothing")
dwimotioncorrect_lore dwi.mif grad.txt mask.mif out --lore-rf lore/rf.mif --joint --mb 2 --sorder 2,1 \
                      --rec-reg 0.005 --rec-zreg 0.001 --resp-reg 0.1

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

### What is optimised

![The objective and how it is minimised](objective.svg)

There is **one objective**, and the slice motion is one of its unknowns:

$$\min_{\theta,\; c,\; w \ge 0}\; \sum_i \omega_i \Big(y_i - \big[P(\theta_{g(i)})\, S(c, w)\big]_i\Big)^2$$

- **y<sub>i</sub>:** one measured sample, a voxel of one slice of one volume.
- **θ<sub>g</sub>:** the rigid motion of slice group g (the slices of one multiband shot). It sits *inside* the forward
  operator P: it decides where in the brain the slice cut, and how its encoding direction is rotated relative to the
  tissue.
- **S(c, w):** the single motion-free brain, ODF × response, defined above.
- **ω<sub>i</sub>:** the slice weights.

In words: find one brain and one set of slice positions such that re-cutting the brain at those positions reproduces
what the scanner measured.

**How does it know a slice was moved correctly?** Through redundancy and a restrictive model. Every part of the
brain is measured many times: by different volumes, at different times and slice positions, in different encodings.
All these measurements must be explained by *one* brain, with one ODF and one response per voxel for all shells.
- If every slice is placed where it was really acquired, the measurements agree with each other, one brain explains
  them all, and the misfit drops to the noise level.
- If a slice is placed wrongly, it shows anatomy that disagrees with the slices around it. No single brain fits both,
  and that slice's misfit grows. Moving it back lowers the misfit.

Nothing in the objective defines "correct" explicitly: the correct motion is simply the one at which all data are
mutually consistent. This only works because the model is *restrictive*. If every volume could have its own image,
any motion would fit perfectly and the data would say nothing about motion. SHARD's per-shell model on sparse data
comes close to that: with 11 of 13 shells at l = 0, a misplaced slice is easily absorbed. One ODF per voxel for all
62 volumes leaves little room to absorb it, which is also why the registration itself improves. Panel d of the
figure in [Simulation examples](#what-motion-does-to-the-data) shows the misfit of a real slice as a function of
its assumed position.

**Why the steps alternate.** Alternating changes nothing about *what* is optimised; it is how the objective is
minimised. Jointly, the problem is hard:
- it is non-convex in θ, because the slice position enters through image interpolation;
- it is bilinear in c and w, because R × c has a scale ambiguity;
- the unknowns are badly scaled against each other (millimetres, ODF coefficients, atom weights).

With all blocks but one held fixed, though, every sub-problem is easy and has a reliable solver:

| Block | Held fixed | Sub-problem | Solver |
|---|---|---|---|
| θ motion | brain | 6 parameters per slice group, all groups independent | Gauss-Newton registration (step D) |
| c ODF | θ, w, ω | linear least squares over the whole brain (convex) | conjugate gradients (step A) |
| w response | θ, c, ω | a small non-negative least-squares problem per voxel (convex) | approximate Newton + line search (step A, `--joint`) |
| ω weights | everything | not optimised: the minimum would be all weights 0 | robust outlier rule (step C) |

This is block-coordinate descent. Each step lowers (or keeps) the same objective, and it also breaks the
chicken-and-egg problem: placing a slice needs the brain, and building the brain needs the slice positions. There
are two nested loops:
- **outer (the epochs):** brain ⇄ motion. This is how the motion gets corrected.
- **inner (inside step A, only with `--joint`):** ODF ⇄ response, with the motion held fixed.

Two deliberate deviations keep this robust:
- **Registration uses a smoothed, low-rank copy of the brain** rather than the reconstruction itself. With a sharp
  target, the misfit has many local minima in θ. Smoothing widens the basin of attraction. The smoothing shrinks
  over the epochs (FWHM 3 → 1.2 voxels), and the first two rounds move only whole volumes (coarse to fine).
  Registering to the unsmoothed reconstruction (`--reg-target raw`) was worse in simulation.
- **The weights are a rule, not a free unknown**, so a corrupted slice (e.g. with signal dropout) cannot pull the
  brain or the motion towards itself.

**What the objective cannot determine.** Shifting all slices and the brain together leaves the objective unchanged,
so motion is defined relative to a reference frame. Initialisation fixes that frame: the first volume, or the volume
the field map is aligned to. There is also no guarantee of the global minimum. With very large or fast motion, a
slice can lock onto a wrong but locally consistent position.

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

### The joint model

`--joint` is the default recommendation and the best variant in every simulation. It differs from the fixed
variant only in step A.

**Fixed response.** R comes from LoRE-SD on the *uncorrected* data and never changes; step A solves only for c.
That response is blurred by the motion it was fitted through. With R fixed:
- the reconstruction can only be "this R × some ODF", so the motion bias in R appears in every predicted shell, and
  the ODF has to absorb the mismatch;
- the registration target inherits the same bias, so slices are aligned to a slightly wrong reference, and the
  "most consistent" positions it steers towards are slightly wrong too.

**Joint response.** From the second epoch on, step A alternates between two convex steps with the motion held fixed:
1. **ODF step (R fixed):** linear least squares for c over the whole brain, solved by conjugate gradients and
   warm-started from the previous solution.
2. **Response step (c fixed):** the exact gradient with respect to R comes from the adjoint of the forward operator.
   It uses a second mapping, in which R is the unknown and the ODF is held fixed. Each voxel then gets a local
   quadratic model from the volumes it contributes to, which turns the update into a small NNLS problem in its 163
   atom weights (all voxels in parallel). The update is accepted only after a line search on the true objective, so
   the misfit cannot increase.
3. **Fix the scale:** R × c is unchanged when R doubles and c halves, so each voxel is rescaled to
   max<sub>s</sub> R(s, 0) = 1, and c carries the magnitude.

By default, this runs 1 alternation of 2 Newton steps per epoch, and 2 alternations in the final reconstruction.
The response is carried from epoch to epoch. It starts after the first registration, so it does not learn from badly
misaligned data. As the slices line up, the response sharpens; as the response sharpens, the registration target
improves.

**Effect** (sparse simulation, fixed → joint):

| | Signal error | Residual motion, 95th (mm) | Response error, l = 0 |
|---|---|---|---|
| Fixed response | 12.1 % | 0.78 | 14.4 % |
| Joint response | 9.4 % | 0.59 | 11.5 % |
| Ceiling: response from motion-free data | 5.6 % | 0.41 | 7.5 % |

The joint estimate closes about half of the gap between the fixed response and the ceiling. The robust outlier rule
adds no further accuracy, but cuts the share of clean slices that are wrongly down-weighted (14 → 9 % sparse,
33 → 13 % dense).

**Response smoothing (`--resp-reg λ`).** With `--rec-reg`, SHARD's Laplacian smooths the ODF coefficients c,
but the per-voxel response R stays free. At a sharp boundary (ventricle next to corpus callosum) the smoothed c can
no longer follow the edge, so R takes up the difference voxel by voxel. It overshoots on both sides, which shows as
thin bright/dark bands parallel to the boundary in the corrected diffusion-weighted volumes. `--resp-reg` adds a
penalty that pulls each voxel's response towards the mean of its 6 neighbours:

&nbsp;&nbsp;&nbsp;&nbsp;(λ<sub>a</sub> / 2) · ‖ R<sub>v</sub> − mean<sub>u∈N(v)</sub> R<sub>u</sub> ‖²,
&nbsp;&nbsp;λ<sub>a</sub> = λ · trace(H<sub>v</sub>) / trace(K K<sup>T</sup>)

where H<sub>v</sub> is the voxel's local quadratic model of the data term and K maps its atom weights to the
response. λ is therefore relative: λ = 1 weighs smoothness as much as the voxel's own data. The penalty is added
to each voxel's NNLS problem with the neighbours' responses held at their current values (one Jacobi sweep per
Newton step), and the line search accepts a step only if data misfit plus penalty decreases. The default, 0,
leaves the method unchanged. Use it together with `--rec-reg`; λ = 0.1 is the recommended value (see
[In vivo](#in-vivo)).

**What it cannot do.**
- **Identifiability:** each voxel has 163 atom weights but only 62 measurements over 13 shells. NNLS keeps the
  weights sparse and non-negative, so the broad shape of the response is identified, not fine distinctions between
  similar atoms.
- **ODF sharpness:** response and ODF can trade sharpness, and the joint solution ends up slightly too isotropic at
  high orders (WM |l<sub>4</sub>| 0.38 against 0.54 in the truth).
- **Cost:** each response step adds a forward and adjoint pass plus the per-voxel NNLS, so it runs a few steps per
  epoch rather than to convergence.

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

### What motion does to the data

![What motion does to the data, and the misfit of a displaced slice](img/doc_motion.png)

- **a, b.** A sagittal view of the truth and of the measured data. Every row of the image is one acquired slice.
  Slices acquired while the head was displaced show the wrong anatomy, so smooth structures break into steps (most
  visible at the top of the brain and around the corpus callosum).
- **c.** The b = 0 signal along the dashed line. The uncorrected data (grey) jump away from the truth (black) where
  slices were displaced. SHARD default (blue) removes most jumps but stays off around the corpus callosum
  (z ≈ 20–27). The LoRE-SD pipeline (yellow) follows the truth closely.
- **d.** The registration misfit of one slice that was acquired 3 slices above its nominal position, as a function of
  where it is assumed to be. The misfit is lowest where the slice was really acquired. Against a sharp target, the
  curve has small local minima; against the smoothed target used in the early epochs, it is smooth, so the search
  slides into the right minimum. This panel is computed on the simulated truth, as a stand-in for the reconstruction.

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

![Sparse simulation: images and error maps](img/doc_sparse.png)

Sagittal views of two encodings, each with its absolute error against the noise-free truth (white = no error). The
percentage in each error map is the relative error *in this slice*, so it differs from the whole-brain numbers in
the table.
- **Uncorrected:** the slice jumps show up as horizontal streaks in the error map.
- **SHARD default:** the jumps are gone, but the b = 0 error barely drops (59 → 56 %). Its model cannot represent
  this protocol, so the misfit is dominated by model error, mostly in the ventricles and cortex.
- **Fixed response:** halves the error.
- **Joint response:** halves it again. Only the ventricle edge and the cortex keep visible error.
- **Ceiling:** a response from motion-free data leaves almost no structure in the error.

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

![Dense simulation: images and error maps](img/doc_dense.png)

With 311 volumes, SHARD default recovers most of the anatomy (b = 0 error 40 → 16 % in this slice). The joint
LoRE-SD response still removes about a third of what is left (10 %). The fixed response is worse than SHARD at
b = 0 here (20 %), with its error concentrated at the ventricle edge.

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

### Injected motion (validation without ground truth)

Real data have no ground truth, so motion was *added* to the sub-01 data: every multiband shot was moved by a
smooth rigid trajectory plus a few abrupt jumps (`inject_motion.py`, median 0.97 mm, 95th percentile 3.2 mm,
plus slice dropouts). Each method is run on the original and on the moved data and scored against **its own**
result on the original data, so the data's own motion, distortion and the method's model cancel. A second check
leaves volumes out: on a 62-volume subset of the 311-volume acquisition, each final reconstruction predicts the
249 volumes it never saw (held-out error, relative RMSE in the brain). No noise-floor correction was applied.

| Sparse subset (62 volumes) | Consistency moved vs orig | ODF ACC | Motion error med / 95th (mm) | Slices wrongly down-weighted | Held-out error orig / moved |
|---|---|---|---|---|---|
| uncorrected | 17.4 % | 0.733 | 0.97 / 3.16 | – | – |
| SHARD (per-shell, GMM outliers) | 6.7 % | 0.938 | 0.17 / 0.68 | 13.0 % | 13.3 / 15.1 % |
| LoRE-SD joint | 7.0 % | 0.963 | 0.16 / 0.32 | 1.5 % | **9.6 / 10.9 %** |
| + ODF smoothing (`--rec-reg`) | 6.2 % | 0.988 | 0.11 / 0.29 | 1.9 % | 11.1 / 12.1 % |
| + response smoothing λ = 0.1 | **5.9 %** | 0.989 | **0.11 / 0.29** | 1.9 % | 10.9 / 12.1 % |
| + response smoothing λ = 1 | 6.3 % | 0.991 | 0.13 / 0.29 | 2.7 % | 12.0 / 12.7 % |

- Every LoRE-SD variant halves SHARD's 95th-percentile motion error and down-weights far fewer clean slices.
- The unregularised joint model predicts unseen encodings best; spatial smoothing trades about 1.5 points of
  held-out error for steadier motion estimates. For data with small motion, leave the smoothing off.
- ODF smoothing alone leaves bands at sharp boundaries (below, 4th column). Response smoothing at λ = 0.1 removes
  most of them, gives the most consistent result, and costs nothing in held-out error. λ = 1 over-smooths: blurrier
  edges, worse held-out error, more slices down-weighted.

![Ventricle bands](img/invivo_bands.png)

*Sagittal crop around the lateral ventricle and corpus callosum, moved data. Top: b = 0; bottom: linear b = 2000.*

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
| `--rec-reg`, `--rec-zreg` | 0, 0 (response), 0.005, 0.001 (shard) | spatial regularisation of the reconstruction (ODF / SH coefficients) |
| `--resp-reg λ` | 0 | (`--joint`) smoothing of the per-voxel response towards its neighbours, relative to the data term; 0.1 with `--rec-reg` for large motion |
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
  slice planes. Use `--rec-reg 0.005 --rec-zreg 0.001 --resp-reg 0.1`; the last option prevents bands at sharp
  tissue boundaries that ODF smoothing alone causes. With small motion, no smoothing predicts unseen data best.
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
- in vivo injection: `scripts/sim/inject_motion.py`, `run_invivo_motion.sh` (`RREG="0.1 1"` adds the response-smoothing runs, `KEEP_RECON=1` keeps the reconstruction), `evaluate_invivo_motion.py`, `predict_heldout.py`.

`rician_correct`, `mifio.py` and `src/dwi/micro/atoms.h` are copies of the microfit versions; keep them in sync.
The two diagrams are drawn by [`make_pipeline_svg.py`](make_pipeline_svg.py) and
[`make_objective_svg.py`](make_objective_svg.py); the `doc_*` figures come from microfit's `report/doc_figures.py`.
