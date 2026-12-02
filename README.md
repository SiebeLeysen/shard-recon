# MRtrix3 module for motion and distortion correction.

This module contains the SHARD reconstruction software for slice-level motion 
correction in multi-shell diffusion MRI, as described in

Daan Christiaens, Lucilio Cordero-Grande, Maximilian Pietsch, Jana Hutter, Anthony N. Price, Emer J. Hughes, Katy Vecchiato, Maria Deprez, A. David Edwards, Joseph V.Hajnal, and J-Donald Tournier, *Scattered slice SHARD reconstruction for motion correction in multi-shell diffusion MRI*, NeuroImage 117437 (2020). doi:[10.1016/j.neuroimage.2020.117437](https://doi.org/10.1016/j.neuroimage.2020.117437)


## Setup & build

Prerequisites: MRtrix 3.0, Eigen 3.3.3, and python 3.x with numpy and scipy.

The code is built like any other [MRtrix3](https://github.com/MRtrix3/mrtrix3) 
module, i.e., by setting up a symbolic link to the core build script:

```
$ git clone https://github.com/dchristiaens/shard-recon.git
$ cd shard-recon
$ ln -s /path/to/mrtrix3/build
$ ln -s /path/to/mrtrix3/bin/mrtrix3.py bin/
$ ./build
```

This will compile the code into `shard-recon/bin`, which then needs to be added 
to the `PATH`.


## LoRE-SD responses for sparse multidimensional data (branch `lore-basis`)

`dwimotioncorrect_lore` runs SHARD's motion, distortion and outlier correction with voxel-wise
LoRE-SD responses inside the forward model, so that data with many (b, b_delta, TE) shells and few
volumes per shell can be corrected. **How it works, simulation results and all options:
[docs/lore-sd](docs/lore-sd/README.md).** It starts from a LoRE-SD fit to the uncorrected data:

```
lore_dwi2fod dwi.mif odf.mif fracs.mif rf.mif -grad grad.txt -mask mask.mif \
             -grid_da 7 -grid_dr 7 -grid_t2 7 -reg 0
dwimotioncorrect_lore dwi.mif grad.txt mask.mif outdir --lore-rf rf.mif --joint \
                      --mb 2 --sorder 2,1 [--field fieldmap.nii.gz --fidx 1] [--sigma noise]
```

- `grad.txt` has six columns (x y z b b_delta TE). Every (b, b_delta, TE) combination gets its own
  placeholder b-value inside SHARD. The output `outdir/dwi_shard.mif` is the corrected DWI, on the
  input grid, with the true table in `outdir/grad_shard_true.txt`.
- `--joint` estimates the response jointly with the ODF (`dwirecon -atoms`, atoms from `loreatoms`).
  Slice weights use a robust one-sided outlier rule (`--outliers robust`, default).
- For data with large motion (e.g. fetal), keep SHARD's spatial regularisation and smooth the response too:
  `--rec-reg 0.005 --rec-zreg 0.001 --resp-reg 0.1` (`dwirecon -rreg`; without it the response rings at sharp
  tissue boundaries).
- `--basis shard --lmax 8 --outliers gmm` runs SHARD's own per-shell model through the same driver.
- `rician_correct` (used by `--sigma`) and `mifio.py` are copies of the ones in
  microfit, and so is `src/dwi/micro/atoms.h`
  (LoRE-SD's atoms, shared there with `odf2response`): keep them in sync.


## Help & support

Contact daan.christiaens@kcl.ac.uk


