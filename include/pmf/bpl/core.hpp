// Core numerics and the Library for the C++ port of the BPL character model
// (Lake, Salakhutdinov & Tenenbaum, Science 2015) as used by PMF.
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "pmf/common.hpp"

namespace pmf::bpl {

using Vec2 = std::array<double, 2>;
using Traj = std::vector<Vec2>;  // [n x 2] trajectory
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kLog2Pi = 1.83787706640935;

// Global random stream for the character model (MATLAB rand/randn/randi).
Random& rng();

// Column-major dense matrix (MATLAB layout).
struct Mat {
  int rows = 0, cols = 0;
  std::vector<double> d;
  Mat() = default;
  Mat(int r, int c, double v = 0) : rows(r), cols(c), d(size_t(r) * c, v) {}
  double& operator()(int i, int j) { return d[size_t(j) * rows + i]; }
  double operator()(int i, int j) const { return d[size_t(j) * rows + i]; }
  size_t numel() const { return d.size(); }
};

// [ncpt x 2 x nsub] stack of B-spline control points, column-major.
struct Shapes {
  int ncpt = 0, nsub = 0;
  std::vector<double> d;
  Shapes() = default;
  Shapes(int n, int k, double v = 0)
      : ncpt(n), nsub(k), d(size_t(n) * 2 * k, v) {}
  bool empty() const { return d.empty(); }
  double& at(int i, int j, int b) {
    return d[size_t(i) + size_t(ncpt) * (j + 2 * size_t(b))];
  }
  double at(int i, int j, int b) const {
    return d[size_t(i) + size_t(ncpt) * (j + 2 * size_t(b))];
  }
  std::vector<Vec2> cpts(int b) const {
    std::vector<Vec2> p(ncpt);
    for (int i = 0; i < ncpt; ++i) p[i] = {at(i, 0, b), at(i, 1, b)};
    return p;
  }
  void setCpts(int b, const std::vector<Vec2>& p) {
    for (int i = 0; i < ncpt; ++i) {
      at(i, 0, b) = p[i][0];
      at(i, 1, b) = p[i][1];
    }
  }
  void append(const Shapes& o) {
    if (empty()) {
      *this = o;
      return;
    }
    d.insert(d.end(), o.d.begin(), o.d.end());
    nsub += o.nsub;
  }
  Shapes select(const std::vector<int>& bids) const {
    Shapes s(ncpt, int(bids.size()));
    for (size_t k = 0; k < bids.size(); ++k)
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < ncpt; ++i) s.at(i, j, int(k)) = at(i, j, bids[k]);
    return s;
  }
};

// ---- small numeric helpers (MATLAB equivalents) ----
inline double normLogPdf(double x, double m, double s) {  // mvnormpdfln, d == 1
  double z = (x - m) / s;
  return (-std::log(s) - 0.5 * kLog2Pi) - 0.5 * z * z;
}
inline double normcdf(double x, double m, double s) {
  return 0.5 * std::erfc(-(x - m) / (s * std::sqrt(2.0)));
}
double gampdfLog(double x, double a, double b);  // log(gampdf(x,a,b))
bool aeq(double x, double y, double tol = 2.220446049250313e-06);
std::vector<double> colon(double a, double step, double b);  // a:step:b
std::vector<double> linspace(double a, double b, int n);
double logsumexp(const std::vector<double>& v);
int mnrnd1(const std::vector<double>& p);  // index of the single draw (0-based)
int randDiscrete(
    const std::vector<double>& wts);        // rand_discrete: 0-based index
int randmax(const std::vector<double>& v);  // randmax: random argmax (0-based)
std::vector<int> randsortDescend(
    const std::vector<double>& v);              // randsort(v,'descend') indices
int argmaxFirst(const std::vector<double>& v);  // [~,i] = max(v)
std::vector<std::vector<int>> perms(
    int n);  // perms(1:n), MATLAB row order, 0-based values
std::vector<std::vector<int>> uniqueRows(std::vector<std::vector<int>> rows);
template <class T>
T& lastOf(std::vector<T>& v) {
  require(!v.empty(), "empty vector");
  return v.back();
}

// ---- B-splines (splines/*.m) ----
std::vector<double> bsplineGenS(int nland, int neval, double* lb = nullptr,
                                double* ub = nullptr);
Traj bsplineEval(const std::vector<double>& s, const std::vector<Vec2>& cpts);
std::vector<Vec2> bsplineFit(const std::vector<double>& s, const Traj& X,
                             int L);
Traj getStkFromBspline(const std::vector<Vec2>& P, int neval = -1);
std::vector<Vec2> fitBsplineToTraj(const Traj& stk, int nland);

// Rotation matrix of Modeler.get2DRotateMatrix: [ca -sa tx; sa ca ty]
std::array<double, 6> rotate2D(double angle, const Vec2& pivot);
inline Vec2 applyRot(const std::array<double, 6>& R, const Vec2& p) {
  return {R[0] * p[0] + R[1] * p[1] + R[2], R[3] * p[0] + R[4] * p[1] + R[5]};
}

// ---- Library (classes/Library.m, SpatialHist.m, SpatialModel.m) ----
struct SpatialHist {
  Mat logpYX;  // [ny x nx]
  std::vector<double> xlab, ylab;
  double rg[2];
  double score(const Vec2& p) const;
};

struct Library {
  Mat mu, vsd, theta, logT, pmat_nsub, Sigma_scale;
  std::vector<double> mixprob, logStart, pkappa, rel_mixprob, int_eval_marg,
      prob_eval_marg, mu_scale;
  double newscale = 0, sigma_x = 0, sigma_y = 0, sigma_shape = 0,
         sigma_invscale = 0, sigma_attach = 0;
  double mu_xtranslate = 0, mu_ytranslate = 0, sigma_xtranslate = 0,
         sigma_ytranslate = 0;
  std::vector<SpatialHist> spatial;
  std::vector<std::vector<std::array<int, 2>>> circleMasks;
  int N = 0, ncpt = 0;

  static Library load(const std::string& path);
  double spatialScore(const Vec2& p,
                      int strokeNum) const {  // SpatialModel.score
    int id = std::min<int>(strokeNum, int(spatial.size()));
    return spatial[id - 1].score(p);
  }
  double scoreEvalMarg(double x) const;  // interp1 + log
};

// Model parameters (misc/defaultps.m); mAngle is PMF's added global rotation.
struct Params {
  double ink_ncon = 2;
  int imsize[2] = {105, 105};
  double ink_pp = 2, ink_max_dist = 2, ink_a = 0.5, ink_b = 6;
  int spline_max_neval = 200, spline_min_neval = 10;
  double spline_grain = 1.5;
  double max_blur_sigma = 16, min_blur_sigma = 0.5, max_epsilon = 0.5,
         min_epsilon = 1e-4;
  bool hasMAngle = false;
  double mAngle = 0;
};

}  // namespace pmf::bpl
