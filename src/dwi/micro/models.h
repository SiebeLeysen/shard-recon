/* Microstructure models for rotation-invariant diffusion MRI features.
 *
 * Features are stored as an (m x n) matrix Z: m shells (b, b_delta, TE) by
 * n = lmax/2+1 even harmonic orders. The model predicts Z ~ H(x) * diag(p),
 * where H is the zonal-harmonic kernel of the tissue model and p are per-order
 * linear amplitudes (S0 and ODF power), which are profiled out (variable projection).
 */

#ifndef __dwi_micro_models_h__
#define __dwi_micro_models_h__

#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <string>
#include <Eigen/Dense>

namespace MR { namespace DWI { namespace Micro {

  // Zonal harmonic coefficients of an axially symmetric Gaussian signal
  //   S(b, x) = exp(-B:D),  x = cos(angle between b-tensor and tensor axes),
  // for every shell, with derivatives w.r.t. the axial and radial diffusivity.
  // LeastSquares: Legendre coefficients from a least-squares fit on a uniform grid (as in LoRE-SD);
  //   this is the fitting model.
  // Quadrature: exact Legendre projection (Gauss-Legendre quadrature); used to synthesise data,
  //   so that simulations are not generated with the exact approximation that is fitted.
  class ZonalGaussian
  {
    public:
      enum Method { LeastSquares, Quadrature };

      ZonalGaussian (const Eigen::VectorXd& bvals, const Eigen::VectorXd& bdelta, int lmax,
                     Method method = LeastSquares)
        : n (lmax/2+1),
          ba (bvals.array() * (1.0 + 2.0*bdelta.array()) / 3.0),
          br (bvals.array() * (1.0 - bdelta.array()) / 3.0),
          scale (n)
      {
        Eigen::VectorXd x, w;
        if (method == LeastSquares)
          x = Eigen::VectorXd::LinSpaced (10*n+1, -1.0, 1.0).head (10*n);
        else
          gauss_legendre (std::max (64, 4*lmax), x, w);
        const int size = x.size();
        x2 = x.array().square();
        // Legendre Vandermonde matrix
        Eigen::MatrixXd P = Eigen::MatrixXd::Ones (size, n);
        Eigen::VectorXd odd = x;
        for (int l = 2; l <= lmax; l += 2) {
          P.col(l/2) = ((2*l-1) * odd.cwiseProduct(x) - (l-1) * P.col(l/2-1)) / l;
          odd = ((2*l+1) * P.col(l/2).cwiseProduct(x) - l * odd) / (l+1);
        }
        if (method == LeastSquares) {
          proj = P.householderQr().solve (Eigen::MatrixXd::Identity (size, size)).transpose(); // size x n
        } else {
          proj.resize (size, n);
          for (int l = 0; l <= lmax; l += 2)
            proj.col(l/2) = (0.5*(2*l+1)) * w.cwiseProduct (P.col(l/2));
        }
        for (int l = 0; l <= lmax; l += 2)
          scale[l/2] = std::sqrt (4.0*M_PI / (2*l+1));
      }

      // G: m x n kernel; dax, drad (optional): derivatives
      void eval (double axial, double radial, Eigen::MatrixXd& G,
                 Eigen::MatrixXd* dax = nullptr, Eigen::MatrixXd* drad = nullptr) const
      {
        const Eigen::ArrayXd db = ba - br;
        const Eigen::ArrayXd e = (-axial*br - radial*(ba+br)).exp();
        const Eigen::MatrixXd Y = (-(axial-radial) * db.matrix() * x2.transpose()).array().exp().matrix(); // m x size
        const Eigen::MatrixXd C = Y * proj;                                          // m x n
        G = (C.array().colwise() * e).rowwise() * scale.transpose().array();
        if (dax || drad) {
          const Eigen::MatrixXd dC = ((Y.array().rowwise() * x2.transpose().array()).colwise() * (-db)).matrix() * proj;
          const Eigen::ArrayXXd dCe = (dC.array().colwise() * e).rowwise() * scale.transpose().array();
          if (dax)  *dax  = dCe - G.array().colwise() * br;
          if (drad) *drad = -dCe - G.array().colwise() * (ba+br);
        }
      }

      int orders () const { return n; }

    private:
      const int n;
      const Eigen::ArrayXd ba, br;
      Eigen::VectorXd scale, x2;
      Eigen::MatrixXd proj;

      // Gauss-Legendre nodes and weights on [-1,1] (Newton iteration on P_N)
      static void gauss_legendre (int N, Eigen::VectorXd& x, Eigen::VectorXd& w)
      {
        x.resize (N);
        w.resize (N);
        for (int i = 0; i < N; ++i) {
          double z = std::cos (M_PI * (i + 0.75) / (N + 0.5)), dp = 0.0;
          for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= N; ++k) {
              const double p2 = ((2*k-1) * z * p1 - (k-1) * p0) / k;
              p0 = p1;
              p1 = p2;
            }
            dp = N * (z*p1 - p0) / (z*z - 1.0);
            const double dz = p1 / dp;
            z -= dz;
            if (std::abs (dz) < 1e-15) break;
          }
          x[i] = z;
          w[i] = 2.0 / ((1.0 - z*z) * dp * dp);
        }
      }
  };



  // Standard Model with optional free water and compartment-wise T2:
  //   H = f e^{-TE/T2i} Stick(Da) + fe e^{-TE/T2e} Zeppelin(Dpar,Dperp) + fw e^{-TE/T2w} Ball(Dw),  fe = 1-f-fw.
  //
  // Physical parameters (output order): f, Da, Dpar, Dperp, fw, T2i, T2e   (D in um^2/ms, T2 in ms).
  // Internal coordinates u, all with simple box bounds (no coupling constraints):
  //   u = [ f, Da, Dpar, r = Dperp/Dpar, s = fw/(1-f), T2i, T2e ]
  class StandardModel
  {
    public:
      static constexpr int NP = 7;
      enum Variant { NoFreeWater = 4, FreeWater = 5, FreeWaterT2 = 7 };
      static constexpr double Dw = 3.0, T2w = 1500.0;

      StandardModel (const Eigen::VectorXd& bvals, const Eigen::VectorXd& bdelta, const Eigen::VectorXd& te,
                     int lmax, Variant variant, ZonalGaussian::Method method = ZonalGaussian::LeastSquares)
        : zg (bvals, bdelta, lmax, method), te (te), nfree (int(variant)), m (bvals.size()), n (lmax/2+1)
      {
        lower << 0.0, 0.1, 0.1, 0.0, 0.0, 30.0, 30.0;
        upper << 1.0, 3.5, 3.5, 1.0, 1.0, 150.0, 150.0;
        fixed << 0.5, 1.5, 1.5, 0.5, 0.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity();
        Eigen::MatrixXd G;
        zg.eval (Dw, Dw, G);
        Gw = G;
      }

      int rows () const { return m; }
      int cols () const { return n; }
      int nparams () const { return nfree; }             // free parameters are the first nfree entries of u
      double lower_bound (int i) const { return lower[i]; }
      double upper_bound (int i) const { return upper[i]; }

      // full internal vector from the free sub-vector
      Eigen::Matrix<double,NP,1> full (const Eigen::VectorXd& ufree) const {
        Eigen::Matrix<double,NP,1> u = fixed;
        u.head (nfree) = ufree;
        return u;
      }

      static Eigen::Matrix<double,NP,1> to_physical (const Eigen::Matrix<double,NP,1>& u) {
        Eigen::Matrix<double,NP,1> x = u;
        x[3] = u[3]*u[2];
        x[4] = u[4]*(1.0-u[0]);
        return x;
      }

      static Eigen::Matrix<double,NP,1> to_internal (const Eigen::Matrix<double,NP,1>& x) {
        Eigen::Matrix<double,NP,1> u = x;
        u[3] = x[2] > 0.0 ? x[3]/x[2] : 0.0;
        u[4] = x[0] < 1.0 ? x[4]/(1.0-x[0]) : 0.0;
        return u;
      }

      // Kernel H(u) (m x n) and, optionally, its derivatives w.r.t. the free internal parameters.
      void kernel (const Eigen::VectorXd& ufree, Eigen::MatrixXd& H, std::vector<Eigen::MatrixXd>* dH = nullptr) const
      {
        const auto u = full (ufree);
        const double f = u[0], Da = u[1], Dpar = u[2], r = u[3], s = u[4];
        const double fe = (1.0-f)*(1.0-s), fw = (1.0-f)*s;
        const Eigen::ArrayXd ai = (-te.array()/u[5]).exp(), ae = (-te.array()/u[6]).exp(),
                             aw = (-te.array()/T2w).exp();
        Eigen::MatrixXd Gi, Ge, dGi, dGe_ax, dGe_rad;
        zg.eval (Da, 0.0, Gi, dH ? &dGi : nullptr);
        zg.eval (Dpar, r*Dpar, Ge, dH ? &dGe_ax : nullptr, dH ? &dGe_rad : nullptr);
        const Eigen::ArrayXXd Ti = Gi.array().colwise() * ai, Te = Ge.array().colwise() * ae;
        Eigen::ArrayXXd Tw = Eigen::ArrayXXd::Zero (m, n);
        if (nfree >= FreeWater)
          Tw = Gw.array().colwise() * aw;
        H = f*Ti + fe*Te + fw*Tw;
        if (!dH) return;
        dH->resize (nfree);
        auto& d = *dH;
        d[0] = Ti - (1.0-s)*Te - s*Tw;
        d[1] = f * (dGi.array().colwise() * ai);
        d[2] = fe * ((dGe_ax + r*dGe_rad).array().colwise() * ae);
        d[3] = fe * Dpar * (dGe_rad.array().colwise() * ae);
        if (nfree >= FreeWater)
          d[4] = (1.0-f) * (Tw - Te);
        if (nfree >= FreeWaterT2) {
          d[5] = f  * (Ti.colwise() * (te.array()/(u[5]*u[5])));
          d[6] = fe * (Te.colwise() * (te.array()/(u[6]*u[6])));
        }
      }

    private:
      const ZonalGaussian zg;
      const Eigen::VectorXd te;
      const int nfree, m, n;
      Eigen::Matrix<double,NP,1> lower, upper, fixed;
      Eigen::MatrixXd Gw;
  };

}}}

#endif
