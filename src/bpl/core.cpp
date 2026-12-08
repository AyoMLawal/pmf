#include "pmf/bpl/core.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>

namespace pmf::bpl {

Random& rng() {
    static Random r(12345);
    return r;
}

double gampdfLog(double x, double a, double b) {
    // log(gampdf(x,a,b)) including MATLAB's underflow to 0 (-> -Inf)
    if (x < 0) return -kInf;
    if (x == 0) {
        if (a < 1) return kInf;
        if (a == 1) return -std::log(b);
        return -kInf;
    }
    double lp = (a - 1) * std::log(x) - x / b - std::lgamma(a) - a * std::log(b);
    double p = std::exp(lp);
    if (p == 0) return -kInf;
    if (std::isinf(p)) return kInf;
    return lp;
}

bool aeq(double x, double y, double tol) { return std::abs(x - y) < tol; }

std::vector<double> colon(double a, double step, double b) {
    std::vector<double> v;
    if (std::isinf(step)) { if (a <= b) v.push_back(a); return v; }
    double q = (b - a) / step;
    if (q < 0 || std::isnan(q)) return v;
    long n = long(std::floor(q + 1e-10 * std::max(1.0, std::abs(q))));
    double e = a + double(n) * step;
    if (std::abs(e - b) < 1e-10 * std::max(1.0, std::abs(b))) e = b;
    v.resize(n + 1);
    for (long k = 0; k <= n; ++k) v[k] = (2 * k < n) ? a + double(k) * step : e - double(n - k) * step;
    return v;
}

std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> v(std::max(n, 0));
    if (n == 1) { v[0] = b; return v; }
    for (int i = 0; i < n; ++i) v[i] = a + (b - a) * double(i) / double(n - 1);
    if (n > 0) v[n - 1] = b;
    return v;
}

double logsumexp(const std::vector<double>& v) {
    if (v.empty()) return -kInf;
    double y = *std::max_element(v.begin(), v.end());
    if (!std::isfinite(y)) return y;
    double s = 0;
    for (double x : v) s += std::exp(x - y);
    return y + std::log(s);
}

int mnrnd1(const std::vector<double>& p) {
    double r = rng().rand(), c = 0;
    int last = -1;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0) last = int(i);
        c += p[i];
        if (r < c) return int(i);
    }
    require(last >= 0, "mnrnd: no probability mass");
    return last;
}

int randDiscrete(const std::vector<double>& wts) {
    double s = std::accumulate(wts.begin(), wts.end(), 0.0);
    std::vector<double> p(wts.size());
    for (size_t i = 0; i < p.size(); ++i) p[i] = wts[i] / s;
    return mnrnd1(p);
}

int randmax(const std::vector<double>& v) {
    if (v.empty()) return -1;
    double C = -kInf;
    bool any = false;
    for (double x : v)
        if (!std::isnan(x) && (!any || x > C)) { C = x; any = true; }
    std::vector<int> idx;
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i] == C) idx.push_back(int(i));
    if (idx.empty()) return 0;
    return idx[randDiscrete(std::vector<double>(idx.size(), 1.0))];
}

std::vector<int> randsortDescend(const std::vector<double>& v) {
    int n = int(v.size());
    std::vector<int> perm = rng().randperm(n);
    std::vector<int> ix2(n);
    std::iota(ix2.begin(), ix2.end(), 0);
    std::stable_sort(ix2.begin(), ix2.end(), [&](int a, int b) {
        double x = v[perm[a]], y = v[perm[b]];
        if (std::isnan(x)) return !std::isnan(y);  // NaN first when descending
        if (std::isnan(y)) return false;
        return x > y;
    });
    std::vector<int> out(n);
    for (int i = 0; i < n; ++i) out[i] = perm[ix2[i]];
    return out;
}

int argmaxFirst(const std::vector<double>& v) {
    int k = -1;
    for (size_t i = 0; i < v.size(); ++i)
        if (!std::isnan(v[i]) && (k < 0 || v[i] > v[k])) k = int(i);
    return k < 0 ? 0 : k;
}

std::vector<std::vector<int>> perms(int n) {
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    std::vector<std::vector<int>> out;
    do out.push_back(p);
    while (std::next_permutation(p.begin(), p.end()));
    std::reverse(out.begin(), out.end());  // MATLAB lists them in reverse lexicographic order
    return out;
}

std::vector<std::vector<int>> uniqueRows(std::vector<std::vector<int>> rows) {
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

// ---------------- B-splines ----------------
std::vector<double> bsplineGenS(int nland, int neval, double* lb, double* ub) {
    const double l = 2, u = nland + 1;
    if (lb) *lb = l;
    if (ub) *ub = u;
    double step = (u - l) / double(neval - 1);
    return colon(l, step, u);
}

static inline double bcoef(double i, double s) {  // vectorized_bspline_coeff.m
    double t = s - i;
    if (t >= 0 && t < 1) return (1.0 / 6) * t * t * t;
    if (t >= 1 && t < 2) { double z = t - 1; return (1.0 / 6) * (-3 * z * z * z + 3 * z * z + 3 * z + 1); }
    if (t >= 2 && t < 3) { double z = t - 2; return (1.0 / 6) * (3 * z * z * z - 6 * z * z + 4); }
    if (t >= 3 && t < 4) { double z = t - 3; return (1.0 / 6) * std::pow(1 - z, 3); }
    return 0;
}

Traj bsplineEval(const std::vector<double>& s, const std::vector<Vec2>& cpts) {
    const int L = int(cpts.size());
    Traj y(s.size());
    std::vector<double> C(L);
    for (size_t k = 0; k < s.size(); ++k) {
        double sum = 0;
        for (int i = 0; i < L; ++i) { C[i] = bcoef(i, s[k]); sum += C[i]; }
        double x0 = 0, x1 = 0;
        for (int i = 0; i < L; ++i) { double c = C[i] / sum; x0 += c * cpts[i][0]; x1 += c * cpts[i][1]; }
        require(!std::isnan(x0) && !std::isnan(x1), "bspline_eval: NaN");
        y[k] = {x0, x1};
    }
    return y;
}

// Solve the small SPD system A x = b (A: n x n row-major) for two right-hand sides.
static std::vector<Vec2> solveSmall(std::vector<double> A, std::vector<Vec2> b, int n) {
    // Gaussian elimination with partial pivoting
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r)
            if (std::abs(A[r * n + c]) > std::abs(A[piv * n + c])) piv = r;
        if (piv != c) {
            for (int k = 0; k < n; ++k) std::swap(A[c * n + k], A[piv * n + k]);
            std::swap(b[c], b[piv]);
        }
        double d = A[c * n + c];
        for (int r = c + 1; r < n; ++r) {
            double f = A[r * n + c] / d;
            if (f == 0) continue;
            for (int k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
            b[r][0] -= f * b[c][0];
            b[r][1] -= f * b[c][1];
        }
    }
    std::vector<Vec2> x(n);
    for (int r = n - 1; r >= 0; --r) {
        Vec2 s = b[r];
        for (int k = r + 1; k < n; ++k) { s[0] -= A[r * n + k] * x[k][0]; s[1] -= A[r * n + k] * x[k][1]; }
        x[r] = {s[0] / A[r * n + r], s[1] / A[r * n + r]};
    }
    return x;
}

std::vector<Vec2> bsplineFit(const std::vector<double>& s, const Traj& X, int L) {
    require(s.size() == X.size(), "bspline_fit: size mismatch");
    const size_t ns = s.size();
    std::vector<double> Cof(ns * L);
    for (size_t k = 0; k < ns; ++k) {
        double sum = 0;
        for (int i = 0; i < L; ++i) { Cof[k * L + i] = bcoef(i, s[k]); sum += Cof[k * L + i]; }
        for (int i = 0; i < L; ++i) Cof[k * L + i] /= sum;
    }
    std::vector<double> A(L * L, 0.0);
    std::vector<Vec2> b(L, Vec2{0, 0});
    for (size_t k = 0; k < ns; ++k)
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) A[i * L + j] += Cof[k * L + i] * Cof[k * L + j];
            b[i][0] += Cof[k * L + i] * X[k][0];
            b[i][1] += Cof[k * L + i] * X[k][1];
        }
    return solveSmall(A, b, L);
}

Traj getStkFromBspline(const std::vector<Vec2>& P, int neval) {
    const int nland = int(P.size());
    if (neval < 0) {
        Params PM;
        neval = PM.spline_min_neval;
        Traj stk = bsplineEval(bsplineGenS(nland, neval), P);
        double sumdist = 0;
        for (size_t i = 1; i < stk.size(); ++i) sumdist += std::hypot(stk[i][0] - stk[i - 1][0], stk[i][1] - stk[i - 1][1]);
        neval = std::max(neval, int(std::ceil(sumdist / PM.spline_grain)));
        neval = std::min(neval, PM.spline_max_neval);
    }
    return bsplineEval(bsplineGenS(nland, neval), P);
}

std::vector<Vec2> fitBsplineToTraj(const Traj& stk, int nland) {
    return bsplineFit(bsplineGenS(nland, int(stk.size())), stk, nland);
}

std::array<double, 6> rotate2D(double angle, const Vec2& pivot) {
    double ca = std::cos(angle), sa = std::sin(angle);
    return {ca, -sa, (1.0 - ca) * pivot[0] + pivot[1] * sa, sa, ca, (1.0 - ca) * pivot[1] - pivot[0] * sa};
}

// ---------------- Library ----------------
double SpatialHist::score(const Vec2& p) const {
    auto bin = [](const std::vector<double>& e, double v) -> int {
        int nb = int(e.size()) - 1;
        if (!(v >= e[0]) || v > e[nb]) return -1;
        if (v == e[nb]) return nb - 1;  // hist3 counts x == last edge in an extra bin, merged into the last
        int k = int(std::upper_bound(e.begin(), e.end(), v) - e.begin()) - 1;
        return std::min(k, nb - 1);
    };
    int kx = bin(xlab, p[0]), ky = bin(ylab, p[1]);
    if (kx < 0 || ky < 0) return -kInf;
    return logpYX(ky, kx) - std::log(rg[0]) - std::log(rg[1]);
}

double Library::scoreEvalMarg(double x) const {
    const auto& X = int_eval_marg;
    const auto& Y = prob_eval_marg;
    if (x < X.front() || x > X.back()) return std::log(kNaN);
    size_t k = std::upper_bound(X.begin(), X.end(), x) - X.begin();
    if (k == 0) k = 1;
    if (k >= X.size()) k = X.size() - 1;
    double t = (x - X[k - 1]) / (X[k] - X[k - 1]);
    return std::log(Y[k - 1] + t * (Y[k] - Y[k - 1]));
}

Library Library::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open library " + path);
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "PMFLIB1", 7) != 0) throw std::runtime_error("bad library file");
    uint32_t count;
    in.read((char*)&count, 4);
    std::map<std::string, Mat> m;
    for (uint32_t r = 0; r < count; ++r) {
        uint32_t nl, nd;
        in.read((char*)&nl, 4);
        std::string name(nl, '\0');
        in.read(name.data(), nl);
        in.read((char*)&nd, 4);
        std::vector<uint32_t> dims(nd);
        in.read((char*)dims.data(), 4 * nd);
        size_t n = 1;
        for (auto x : dims) n *= x;
        Mat a(int(dims[0]), int(n / std::max<uint32_t>(dims[0], 1)));
        in.read((char*)a.d.data(), 8 * n);
        m[name] = a;
    }
    if (!in) throw std::runtime_error("truncated library file");
    auto get = [&](const std::string& k) -> Mat& {
        auto it = m.find(k);
        if (it == m.end()) throw std::runtime_error("library field missing: " + k);
        return it->second;
    };
    auto vec = [&](const std::string& k) { return get(k).d; };
    auto sc = [&](const std::string& k) { return get(k).d.at(0); };
    Library L;
    L.mu = get("shape.mu");
    L.vsd = get("shape.vsd");
    L.mixprob = vec("shape.mixprob");
    L.theta = get("scale.theta");
    L.logT = get("logT");
    L.logStart = vec("logStart");
    L.pkappa = vec("pkappa");
    L.pmat_nsub = get("pmat_nsub");
    L.newscale = sc("newscale");
    L.sigma_x = sc("rel.sigma_x");
    L.sigma_y = sc("rel.sigma_y");
    L.rel_mixprob = vec("rel.mixprob");
    L.sigma_shape = sc("tokenvar.sigma_shape");
    L.sigma_invscale = sc("tokenvar.sigma_invscale");
    L.sigma_attach = sc("tokenvar.sigma_attach");
    L.mu_scale = vec("affine.mu_scale");
    L.Sigma_scale = get("affine.Sigma_scale");
    L.mu_xtranslate = sc("affine.mu_xtranslate");
    L.mu_ytranslate = sc("affine.mu_ytranslate");
    L.sigma_xtranslate = sc("affine.sigma_xtranslate");
    L.sigma_ytranslate = sc("affine.sigma_ytranslate");
    L.int_eval_marg = vec("int_eval_marg");
    L.prob_eval_marg = vec("prob_eval_marg");
    int ns = int(sc("spatial.count"));
    for (int i = 1; i <= ns; ++i) {
        std::string p = "spatial." + std::to_string(i) + ".";
        SpatialHist h;
        h.logpYX = get(p + "logpYX");
        h.xlab = vec(p + "xlab");
        h.ylab = vec(p + "ylab");
        auto rg = vec(p + "rg_bin");
        h.rg[0] = rg[0];
        h.rg[1] = rg[1];
        L.spatial.push_back(h);
    }
    int nm = int(sc("mask.count"));
    for (int i = 1; i <= nm; ++i) {
        Mat& a = get("mask." + std::to_string(i));
        std::vector<std::array<int, 2>> pts(a.rows);
        for (int r = 0; r < a.rows; ++r) pts[r] = {int(a(r, 0)), int(a(r, 1))};
        L.circleMasks.push_back(pts);
    }
    L.N = L.mu.rows;
    L.ncpt = L.mu.cols / 2;
    return L;
}

}  // namespace pmf::bpl
