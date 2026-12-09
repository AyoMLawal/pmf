// Common utilities for the C++ port of PMF (procedural model fitting).
// Port of: Zhang et al., "Robust procedural model fitting with a new geometric
// similarity estimator", Pattern Recognition 85 (2019). Original MATLAB code:
// https://github.com/zhangzongliang/pmf (MIT license).
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace pmf {

using Vec3 = std::array<double, 3>;
using Cloud = std::vector<Vec3>;

// Thrown where the MATLAB code would hit a failed assert() or an index error.
// The MATLAB run would abort; the port treats it as an invalid candidate.
struct ModelError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline void require(bool cond, const char* what) {
  if (!cond) throw ModelError(what);
}

// MATLAB mod(): result has the sign of the divisor.
inline double matlabMod(double a, double m) {
  if (m == 0) return a;
  double r = std::fmod(a, m);
  if (r != 0 && ((r < 0) != (m < 0))) r += m;
  return r;
}

// MATLAB cosd/sind are exact at multiples of 90 degrees.
inline double cosd(double deg) {
  double r = matlabMod(deg, 360.0);
  if (r == 0) return 1;
  if (r == 90 || r == 270) return 0;
  if (r == 180) return -1;
  return std::cos(deg * M_PI / 180.0);
}
inline double sind(double deg) {
  double r = matlabMod(deg, 360.0);
  if (r == 0 || r == 180) return 0;
  if (r == 90) return 1;
  if (r == 270) return -1;
  return std::sin(deg * M_PI / 180.0);
}

// Process CPU time in seconds, like MATLAB cputime. With OpenMP this sums
// all threads, so it is no longer a usable search budget.
inline double cpuTime() { return double(std::clock()) / CLOCKS_PER_SEC; }

// Monotonic wall-clock time in seconds: the search budget under OpenMP.
inline double wallTime() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// The MATLAB sampling grid (1/2^(L+1) : 1/2^L : 1): 2^L midpoints in (0,1).
inline std::vector<double> midpoints(int level) {
  const long n = 1L << level;
  std::vector<double> v(n);
  const double step = 1.0 / double(n);
  for (long k = 0; k < n; ++k) v[k] = (double(k) + 0.5) * step;
  return v;
}

// Random numbers (MATLAB rand / randn / randperm equivalents).
class Random {
 public:
  explicit Random(uint64_t seed = std::random_device{}()) : gen_(seed) {}
  void seed(uint64_t s) { gen_.seed(s); }
  double rand() { return uni_(gen_); }
  double randn() { return nrm_(gen_); }
  int randi(int n) { return std::uniform_int_distribution<int>(1, n)(gen_); }
  std::vector<int> randperm(int n) {
    std::vector<int> p(n);
    for (int i = 0; i < n; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), gen_);
    return p;
  }
  std::mt19937_64& engine() { return gen_; }

 private:
  std::mt19937_64 gen_;
  std::uniform_real_distribution<double> uni_{0.0, 1.0};
  std::normal_distribution<double> nrm_{0.0, 1.0};
};

}  // namespace pmf
