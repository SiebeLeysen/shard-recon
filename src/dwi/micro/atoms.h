/* LoRE-SD's response atoms: zonal Gaussians over a grid of axial and radial diffusivities and T2.
 *
 * Atom k for shell j (b, b_delta, TE) and harmonic order l = 0, 2, ..., lmax is the zonal SH coefficient of an
 * axially symmetric Gaussian with diffusivities (Da, Dr), times exp(-TE/T2), normalised to 1 at order 0 of the
 * reference (first b = 0) shell. Orders l > 0 are zero for isotropic encodings (b = 0 or spherical b-tensors).
 * Grid as in LoRE-SD: Da, Dr in [0, 3.3] um^2/ms (Da >= Dr, Da > 0), T2 in [30, 170] ms plus 1500 ms for free water
 * (only with Da, Dr > 3). Copied from microfit (src/dwi/micro/atoms.h, shared there with odf2response): keep in sync.
 */

#ifndef __dwi_micro_atoms_h__
#define __dwi_micro_atoms_h__

#include <vector>
#include <Eigen/Dense>
#include "dwi/micro/models.h"

namespace MR { namespace DWI { namespace Micro {

  // shells: m x 3 (b in s/mm^2, b_delta, TE in ms); returns one m x (lmax/2+1) matrix per atom
  inline std::vector<Eigen::MatrixXd> lore_atoms (const Eigen::MatrixXd& shells, int lmax, int nda, int ndr, int nt2)
  {
    const int m = shells.rows(), n = lmax/2+1;
    int ref = -1;
    for (int j = 0; j < m && ref < 0; ++j) if (shells(j,0) < 50.0) ref = j;
    if (ref < 0) throw Exception ("the shell table needs a b=0 shell (atom normalisation)");
    std::vector<bool> isotropic (m);
    for (int j = 0; j < m; ++j) isotropic[j] = shells(j,0) < 50.0 || std::abs (shells(j,1)) < 1e-6;
    std::vector<double> da (nda), dr (ndr), t2 (nt2);
    for (int i = 0; i < nda; ++i) da[i] = 3.3 * i / (nda-1);
    for (int i = 0; i < ndr; ++i) dr[i] = 3.3 * i / (ndr-1);
    for (int i = 0; i < nt2-1; ++i) t2[i] = nt2 > 2 ? 30.0 + 140.0 / (nt2-2) * i : 30.0;
    t2[nt2-1] = 1500.0;
    const ZonalGaussian zg (shells.col(0) * 1e-3, shells.col(1), lmax);
    std::vector<Eigen::MatrixXd> atoms;
    Eigen::MatrixXd Gz;
    for (double a : da) for (double r : dr) for (double t : t2) {
      if (a < r || a == 0.0) continue;
      if (t >= 1500.0 && (a <= 3.0 || r <= 3.0)) continue;
      zg.eval (a, r, Gz);
      Eigen::MatrixXd G = Gz.array().colwise() * (-shells.col(2).array() / t).exp();
      G /= G(ref, 0);
      for (int j = 0; j < m; ++j) if (isotropic[j]) G.row(j).tail (n-1).setZero();
      atoms.push_back (G);
    }
    return atoms;
  }

}}}

#endif
