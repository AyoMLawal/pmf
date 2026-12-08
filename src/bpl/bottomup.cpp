// Ports of bottomup/initialize/{Walker,WalkerStroke,RandomWalker,ProcessParses,
// fit_smooth_stk,smooth_walk,walk_to_canonical,isequal_walk,SearchSubStk,
// classify_traj_as_subid,sequence_to_MP,parses_to_MPs,optimize_order_MP}.m,
// misc/normalize_dataset.m, stroke_util/expand_small_strokes.m and
// bottomup/generate_random_parses.m
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "pmf/bpl/parse.hpp"

namespace pmf::bpl {

extern int gSkeletonDeadEnds;

static double pdist(const Vec2& a, const Vec2& b) { return std::hypot(a[0] - b[0], a[1] - b[1]); }
static Traj imgToMotor(const Traj& t) { Traj o; for (auto& p : t) o.push_back({p[1] - 1, -(p[0] - 1)}); return o; }
static Traj motorToImg(const Traj& t) { Traj o; for (auto& p : t) o.push_back({-p[1] + 1, p[0] + 1}); return o; }

// ---------------- csaps (cubic smoothing spline at the data sites, x = 1..n) ----------------
Traj csaps(const Traj& y, double p) {
    const int n = int(y.size());
    if (n <= 2) return y;
    const int m = n - 2;
    // A = 6(1-p) Qt Qt' + p R, with Qt rows [1 -2 1] and R = tridiag(1, 4, 1): pentadiagonal SPD
    const double a = 6 * (1 - p);
    std::vector<double> d0(m), d1(m, 0), d2(m, 0);  // diagonal, first and second super-diagonals
    for (int i = 0; i < m; ++i) {
        d0[i] = a * 6 + p * 4;
        if (i + 1 < m) d1[i] = a * -4 + p * 1;
        if (i + 2 < m) d2[i] = a * 1;
    }
    std::vector<Vec2> rhs(m);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < 2; ++k) rhs[i][k] = y[i + 2][k] - 2 * y[i + 1][k] + y[i][k];
    // banded Gaussian elimination (SPD, no pivoting needed)
    std::vector<std::array<double, 5>> B(m);  // columns i-2..i+2
    for (int i = 0; i < m; ++i) {
        B[i] = {0, 0, d0[i], 0, 0};
        if (i + 1 < m) B[i][3] = d1[i];
        if (i + 2 < m) B[i][4] = d2[i];
        if (i >= 1) B[i][1] = d1[i - 1];
        if (i >= 2) B[i][0] = d2[i - 2];
    }
    auto at = [&](int r, int c) -> double& { return B[r][c - r + 2]; };
    for (int k = 0; k < m; ++k) {
        double piv = at(k, k);
        for (int r = k + 1; r <= std::min(k + 2, m - 1); ++r) {
            double f = at(r, k) / piv;
            if (f == 0) continue;
            for (int c = k; c <= std::min(k + 2, m - 1); ++c) at(r, c) -= f * at(k, c);
            rhs[r][0] -= f * rhs[k][0];
            rhs[r][1] -= f * rhs[k][1];
        }
    }
    std::vector<Vec2> u(m);
    for (int r = m - 1; r >= 0; --r) {
        Vec2 s = rhs[r];
        for (int c = r + 1; c <= std::min(r + 2, m - 1); ++c) { s[0] -= at(r, c) * u[c][0]; s[1] -= at(r, c) * u[c][1]; }
        u[r] = {s[0] / at(r, r), s[1] / at(r, r)};
    }
    // values = y - 6(1-p) Qt' u
    Traj out = y;
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < 2; ++k) {
            out[i][k] -= a * u[i][k];
            out[i + 1][k] -= a * -2 * u[i][k];
            out[i + 2][k] -= a * u[i][k];
        }
    return out;
}

static bool stkInImg(const Traj& stk, const BImg& I) {
    for (auto& p : stk) {
        double xs[2] = {std::floor(p[0]), std::ceil(p[0])}, ys[2] = {std::floor(p[1]), std::ceil(p[1])};
        for (double x : xs)
            for (double y : ys) {
                if (x <= 0 || x > I.rows || y <= 0 || y > I.cols) continue;
                if (!I(int(x) - 1, int(y) - 1)) return false;
            }
    }
    return true;
}

static double maxPointDist(const Traj& a, const Traj& b) {
    require(a.size() == b.size(), "compute_dist: size");
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, pdist(a[i], b[i]));
    return m;
}

Traj fitSmoothStk(const Traj& stk, const BImg& I, const BottomUpPS& ps) {
    if (stk.size() == 1) return stk;
    size_t count = 0;
    Traj yy = csaps(stk, ps.int_rho[count]);
    while (!stkInImg(yy, I) || !(maxPointDist(yy, stk) <= ps.traj_abs_error_lim)) {
        ++count;
        if (count >= ps.int_rho.size()) return stk;
        yy = csaps(stk, ps.int_rho[count]);
    }
    return yy;
}

// ---------------- random walks on the skeleton ----------------
struct WalkerStroke {
    const UGraph* T;
    Vec2 start{kNaN, kNaN};
    std::vector<int> ei;  // 1-based
    std::vector<bool> flip;

    Traj edge(size_t k) const {
        Traj t = T->S[ei[k] - 1];
        if (flip[k]) std::reverse(t.begin(), t.end());
        return t;
    }
    Vec2 currPt() const { return ei.empty() ? start : edge(ei.size() - 1).back(); }
    Traj stk() const {
        if (ei.empty()) return {start};
        Traj v = edge(0);
        for (size_t s = 1; s < ei.size(); ++s) {
            Traj t = edge(s);
            require(v.back() == t.front(), "walker: discontinuous path");
            v.insert(v.end(), t.begin() + 1, t.end());
        }
        return v;
    }
    void moves(std::vector<Traj>& trajs, std::vector<int>& vei, std::vector<bool>& vflip) const {
        T->getBranches(currPt(), vei, vflip);
        trajs.clear();
        for (size_t i = 0; i < vei.size(); ++i) {
            Traj t = T->S[vei[i] - 1];
            if (vflip[i]) std::reverse(t.begin(), t.end());
            trajs.push_back(t);
        }
    }
    void select(int sel) {  // 0-based
        std::vector<int> vei;
        std::vector<bool> vflip;
        T->getBranches(currPt(), vei, vflip);
        require(sel >= 0 && sel < int(vei.size()), "walker: bad move");
        ei.push_back(vei[sel]);
        flip.push_back(vflip[sel]);
    }
};

class RandomWalker {
public:
    RandomWalker(const UGraph& T, const BottomUpPS& ps) : T_(T), ps_(ps) {}

    Walk detWalk() { expWt_ = 1000; lambda_ = 1000; return make(); }
    Walk sample() {
        expWt_ = ps_.int_exp_wt[randDiscrete(std::vector<double>(ps_.int_exp_wt.size(), 1.0))];
        lambda_ = ps_.int_lambda_soft[randDiscrete(std::vector<double>(ps_.int_lambda_soft.size(), 1.0))];
        Walk w;
        do w = make(); while (int(w.size()) > ps_.max_len);
        return w;
    }

private:
    std::vector<bool> edgesVisited() const {
        std::vector<bool> v(T_.S.size(), false);
        for (auto& ws : list_)
            for (int e : ws.ei) v[e - 1] = true;
        return v;
    }
    bool complete() const {
        auto v = edgesVisited();
        return std::all_of(v.begin(), v.end(), [](bool b) { return b; });
    }
    Walk make() {
        list_.clear();
        for (int i = 0; i < T_.n(); ++i) {  // add_singletons
            bool any = false;
            for (int j = 0; j < T_.n(); ++j) any = any || T_.E[i][j];
            if (!any) list_.push_back(WalkerStroke{&T_, T_.G[i], {}, {}});
        }
        if (!complete()) penUpDown();
        while (!complete()) penAngleStep();
        Walk w;
        for (auto& ws : list_) w.push_back(ws.stk());
        return w;
    }
    void penUpDown() {
        auto vis = edgesVisited();
        std::vector<Vec2> pts;
        for (size_t e = 0; e < vis.size(); ++e)
            if (!vis[e]) { pts.push_back(T_.S[e].front()); pts.push_back(T_.S[e].back()); }
        std::vector<double> logw(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            std::vector<int> vei;
            std::vector<bool> fl;
            T_.getBranches(pts[i], vei, fl);
            int deg = 0;
            for (int e : vei) deg += !vis[e - 1];
            logw[i] = expWt_ * std::log(1.0 / deg);
        }
        double lse = logsumexp(logw);
        std::vector<double> w(logw.size());
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::exp(logw[i] - lse);
        int r = randDiscrete(w);
        list_.push_back(WalkerStroke{&T_, pts[r], {}, {}});
        if (!complete()) penSimpleStep();
    }
    void penSimpleStep() {
        std::vector<Traj> trajs;
        std::vector<int> vei;
        std::vector<bool> fl;
        list_.back().moves(trajs, vei, fl);
        auto vis = edgesVisited();
        std::vector<int> fresh;
        for (size_t i = 0; i < vei.size(); ++i) if (!vis[vei[i] - 1]) fresh.push_back(int(i));
        if (fresh.empty()) { penUpDown(); return; }
        int sel = rng().randi(int(fresh.size())) - 1;
        list_.back().select(fresh[sel]);
    }
    void penAngleStep() {
        std::vector<Traj> trajs;
        std::vector<int> vei;
        std::vector<bool> fl;
        list_.back().moves(trajs, vei, fl);
        if (vei.empty()) { penUpDown(); return; }
        auto vis = edgesVisited();
        const size_t n = vei.size();
        std::vector<double> angles(n, ps_.faux_angle_repeat);
        const Vec2 junct = list_.back().currPt();
        const Traj last = list_.back().stk();
        for (size_t i = 0; i < n; ++i) {
            if (vis[vei[i] - 1]) continue;
            Traj prop = last;
            prop.insert(prop.end(), trajs[i].begin() + 1, trajs[i].end());
            Traj sm = fitSmoothStk(prop, T_.I, ps_);
            angles[i] = splitAngle(junct, sm);
        }
        angles.push_back(ps_.faux_angle_lift);
        std::vector<double> net(angles.size());
        for (size_t i = 0; i < net.size(); ++i) net[i] = -lambda_ * angles[i] / 180;
        double lse = logsumexp(net);
        std::vector<double> p(net.size());
        for (size_t i = 0; i < p.size(); ++i) p[i] = std::exp(net[i] - lse);
        int r = randDiscrete(p);
        if (r == int(angles.size()) - 1) penUpDown();
        else list_.back().select(r);
    }
    double splitAngle(const Vec2& junct, const Traj& traj) const {
        // split_by_junction + compute_angle
        std::vector<double> d(traj.size());
        std::vector<bool> sel(traj.size());
        int last = -1;
        for (size_t i = 0; i < traj.size(); ++i) {
            d[i] = pdist(junct, traj[i]);
            sel[i] = d[i] < ps_.rad_junction;
            if (sel[i]) last = int(i);
        }
        if (last < 0) return ps_.faux_angle_too_short;  // MATLAB would index an empty array here
        for (int i = last - 1; i >= 0; --i)
            if (!sel[i + 1]) sel[i] = false;
        Traj nt;
        std::vector<double> dd;
        for (size_t i = 0; i < traj.size(); ++i) if (sel[i]) { nt.push_back(traj[i]); dd.push_back(d[i]); }
        size_t b = std::min_element(dd.begin(), dd.end()) - dd.begin();
        Traj first(nt.begin(), nt.begin() + b + 1), second(nt.begin() + b, nt.end());
        if (second.size() < 2 || first.size() < 2) return ps_.faux_angle_too_short;
        Vec2 ve{second.back()[0] - second.front()[0], second.back()[1] - second.front()[1]};
        Vec2 vp{first.back()[0] - first.front()[0], first.back()[1] - first.front()[1]};
        double denom = std::hypot(ve[0], ve[1]) * std::hypot(vp[0], vp[1]);
        if (aeq(denom, 0)) denom = 1;
        double val = (ve[0] * vp[0] + ve[1] * vp[1]) / denom;
        val = std::clamp(val, -1.0, 1.0);
        return std::acos(val) * 180 / M_PI;
    }

    const UGraph& T_;
    const BottomUpPS& ps_;
    std::vector<WalkerStroke> list_;
    double expWt_ = 1, lambda_ = 1;
};

// walk_to_canonical.m
static Walk walkToCanonical(Walk S) {
    for (auto& s : S) s = imgToMotor(s);
    auto dTL = [](const Vec2& p) { return std::hypot(p[0], p[1]); };
    for (auto& stk : S) {
        bool circle = stk.size() >= 4 && stk.front() == stk.back();
        if (dTL(stk.back()) < dTL(stk.front())) std::reverse(stk.begin(), stk.end());
        else if (circle && dTL(stk[stk.size() - 2]) < dTL(stk[1])) std::reverse(stk.begin(), stk.end());
    }
    const size_t ns = S.size();
    std::vector<double> ds(ns);
    for (size_t i = 0; i < ns; ++i) ds[i] = dTL(S[i].front());
    for (size_t i = 0; i < ns; ++i) {
        std::vector<int> sel;
        for (size_t k = 0; k < ns; ++k) if (ds[k] == ds[i]) sel.push_back(int(k));
        if (sel.size() > 1) {
            std::vector<int> ord(sel.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return S[sel[a]].back()[1] < S[sel[b]].back()[1]; });
            for (size_t k = 0; k < sel.size(); ++k) ds[sel[k]] += ord[k] / 10.0;  // (sort index - 1)/10
        }
    }
    std::vector<int> idx(ns);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return ds[a] < ds[b]; });
    Walk out;
    for (int i : idx) out.push_back(motorToImg(S[i]));
    return out;
}

static bool isequalWalk(const Walk& a, const Walk& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        for (size_t k = 0; k < a[i].size(); ++k)
            if (!aeq(a[i][k][0], b[i][k][0]) || !aeq(a[i][k][1], b[i][k][1])) return false;
    }
    return true;
}

// ---------------- normalisation & primitive classification ----------------
struct Normed { Traj shape; Vec2 com; double scale; };
static Normed normalizeStk(const Traj& stk, double newscale) {
    Vec2 com{0, 0};
    for (auto& p : stk) { com[0] += p[0]; com[1] += p[1]; }
    com[0] /= stk.size();
    com[1] /= stk.size();
    double mn[2] = {kInf, kInf}, mx[2] = {-kInf, -kInf};
    Traj z;
    for (auto& p : stk) {
        Vec2 q{p[0] - com[0], p[1] - com[1]};
        z.push_back(q);
        for (int k = 0; k < 2; ++k) { mn[k] = std::min(mn[k], q[k]); mx[k] = std::max(mx[k], q[k]); }
    }
    double scale = newscale / std::max(1.0, std::max(mx[0] - mn[0], mx[1] - mn[1]));
    for (auto& q : z) { q[0] *= scale; q[1] *= scale; }
    return {z, com, scale};
}

ClassifyResult classifyTrajAsSubid(const Traj& trajIn, double scale, const Library& L) {
    const int minlen = L.ncpt * 2;
    Traj traj = trajIn;
    const int len = int(traj.size());
    if (len < minlen) {  // expand_small_strokes, deterministic
        int mc = minlen / len, rem = minlen - mc * len;
        std::vector<int> idx;
        for (int k = 0; k < mc; ++k) for (int i = 0; i < len; ++i) idx.push_back(i);
        for (int i = 0; i < rem; ++i) idx.push_back(i);
        std::sort(idx.begin(), idx.end());
        Traj t;
        for (int i : idx) t.push_back(trajIn[i]);
        traj = t;
    }
    ClassifyResult r;
    r.bspline = fitBsplineToTraj(traj, L.ncpt);
    auto shape = cpd::scoreShapeAllIds(L, r.bspline, true);
    auto sc = cpd::scoreInvscaleAllIds(L, 1.0 / scale);
    std::vector<double> score(L.N);
    for (int i = 0; i < L.N; ++i) score[i] = shape[i] + sc[i] + std::log(L.mixprob[i]);
    int w = argmaxFirst(score);
    r.indx = w + 1;
    r.score = score[w];
    return r;
}

// ---------------- SearchSubStk.m ----------------
class SearchSubStk {
public:
    SearchSubStk(Traj traj, const Library& L) : traj_(std::move(traj)), L_(L) {
        hyp_.assign(traj_.size(), false);
        hyp_.front() = hyp_.back() = true;
    }
    std::vector<Traj> run() {
        if (traj_.size() == 1) return {traj_};
        findFeasible();
        if (std::isinf(score(hyp_).score)) return {traj_};
        hist_ = {hyp_};
        optimizeDirection();
        while (true) {
            std::vector<Hyp> prop = proposeSplits(ps_.ntry_split);
            for (auto& h : proposeReplace()) prop.push_back(h);
            for (auto& h : proposeMerges()) prop.push_back(h);
            for (auto& h : proposeWiggles()) prop.push_back(h);
            prop = removeTried(prop);
            if (prop.empty()) break;
            std::vector<double> ll(prop.size());
            for (size_t i = 0; i < prop.size(); ++i) ll[i] = score(prop[i]).score;
            int w = randmax(ll);
            if (ll[w] > score(hyp_).score + 1) {
                hyp_ = prop[w];
                hist_.push_back(hyp_);
                optimizeDirection();
            } else {
                break;
            }
        }
        return makeParse(hyp_).first;
    }

private:
    using Hyp = std::vector<bool>;
    struct Scored { double score; int problemBid; };

    std::pair<std::vector<Traj>, std::vector<std::vector<int>>> makeParse(const Hyp& h) const {
        std::vector<int> b;
        for (size_t i = 0; i < h.size(); ++i) if (h[i]) b.push_back(int(i));
        std::vector<Traj> S;
        std::vector<std::vector<int>> IDX;
        for (size_t k = 0; k + 1 < b.size(); ++k) {
            Traj t;
            std::vector<int> ix;
            for (int i = b[k]; i <= b[k + 1]; ++i) { t.push_back(traj_[i]); ix.push_back(i); }
            S.push_back(t);
            IDX.push_back(ix);
        }
        return {S, IDX};
    }

    Scored score(const Hyp& h) const {
        require(h.front() && h.back(), "SearchSubStk: unbounded hypothesis");
        auto S = makeParse(h).first;
        const int nsub = int(S.size());
        std::vector<int> ids(nsub);
        std::vector<double> inv(nsub);
        Shapes shapes(L_.ncpt, nsub);
        std::vector<Vec2> com(nsub);
        for (int b = 0; b < nsub; ++b) {
            Normed nd = normalizeStk(S[b], L_.newscale);
            ClassifyResult c = classifyTrajAsSubid(nd.shape, nd.scale, L_);
            ids[b] = c.indx;
            inv[b] = 1.0 / nd.scale;
            shapes.setCpts(b, c.bspline);
            com[b] = nd.com;
        }
        double ll = cpd::scoreSequence(L_, -1, ids);
        for (double v : cpd::scoreInvscaleType(L_, inv, ids)) ll += v;
        for (double v : cpd::scoreInvscaleToken(L_, inv, inv)) ll += v;
        for (double v : cpd::scoreShapeMarginalize(L_, shapes, ids)) ll += v;
        // reconstruct_parse + compute_parse_dist
        double maxErr = -kInf;
        int prob = 0;
        for (int b = 0; b < nsub; ++b) {
            auto X = shapes.cpts(b);
            for (auto& p : X) { p[0] = p[0] * inv[b] + com[b][0]; p[1] = p[1] * inv[b] + com[b][1]; }
            Traj rec = getStkFromBspline(X, int(S[b].size()));
            double e = maxPointDist(S[b], rec);
            if (e > maxErr) { maxErr = e; prob = b; }
        }
        return {maxErr > ps_.traj_abs_error_lim ? -kInf : ll, prob};
    }

    int sampleSplit(const Traj& m, int buffer) const {
        const int n = int(m.size());
        std::vector<double> th(n, 0);
        for (int i = 2; i < n - 2; ++i) {
            Vec2 v1{m[i][0] - m[i - 2][0], m[i][1] - m[i - 2][1]}, v2{m[i + 2][0] - m[i][0], m[i + 2][1] - m[i][1]};
            double c = (v1[0] * v2[0] + v1[1] * v2[1]) /
                       (std::max(std::hypot(v1[0], v1[1]), 1.0) * std::max(std::hypot(v2[0], v2[1]), 1.0));
            th[i] = std::acos(std::clamp(c, -1.0, 1.0)) * 180 / M_PI;
        }
        std::vector<double> p(n);
        for (int i = 0; i < n; ++i) p[i] = th[i] * th[i] + 1e-4;
        for (int i = 0; i < buffer - 1 && i < n; ++i) p[i] = 0;
        for (int i = std::max(0, n - buffer); i < n; ++i) p[i] = 0;
        double s = std::accumulate(p.begin(), p.end(), 0.0);
        for (auto& v : p) v /= s;
        return mnrnd1(p);
    }

    Hyp proposeSplitAt(int bid) const {  // helper_propose_split (bid 0-based, -1 = random)
        Hyp prop = hyp_;
        auto [S, IDX] = makeParse(hyp_);
        if (bid < 0) bid = rng().randi(int(S.size())) - 1;
        const int buffer = int(std::lround(L_.ncpt / 2.0));
        if (int(S[bid].size()) < 2 * buffer) return prop;
        prop[IDX[bid][sampleSplit(S[bid], buffer)]] = true;
        return prop;
    }
    void findFeasible() {
        int count = 0;
        while (std::isinf(score(hyp_).score)) {
            hyp_ = proposeSplitAt(score(hyp_).problemBid);
            if (++count > 100) return;
        }
    }
    std::vector<int> interior() const {
        std::vector<int> b;
        for (size_t i = 0; i < hyp_.size(); ++i) if (hyp_[i]) b.push_back(int(i));
        return std::vector<int>(b.begin() + 1, b.end() - 1);
    }
    std::vector<Hyp> proposeSplits(int nsamp) const {
        std::vector<Hyp> v;
        for (int i = 0; i < nsamp; ++i) v.push_back(proposeSplitAt(-1));
        std::sort(v.begin(), v.end());  // unique(...,'rows')
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    }
    std::vector<Hyp> proposeMerges() const {
        std::vector<Hyp> v;
        for (int b : interior()) { Hyp h = hyp_; h[b] = false; v.push_back(h); }
        return v;
    }
    std::vector<Hyp> proposeWiggles() const {
        std::vector<Hyp> v;
        const int sd = int(std::lround(ps_.sigma_wiggle));
        std::vector<int> xs;
        for (int x = -3 * sd; x <= -1; ++x) xs.push_back(x);
        for (int x = 1; x <= 3 * sd; ++x) xs.push_back(x);
        std::vector<double> ly(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) ly[i] = normLogPdf(xs[i], 0, sd);
        double lse = logsumexp(ly);
        std::vector<double> py(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) py[i] = std::exp(ly[i] - lse);
        for (int b : interior()) {
            int nl = b + xs[mnrnd1(py)];
            Hyp h = hyp_;
            if (nl >= 0 && nl < int(hyp_.size())) { h[b] = false; h[nl] = true; }
            v.push_back(h);
        }
        return v;
    }
    std::vector<Hyp> proposeReplace() const {
        std::vector<Hyp> v;
        auto in = interior();
        const int buffer = int(std::lround(L_.ncpt / 2.0));
        for (size_t k = 0; k < in.size(); ++k) {
            Hyp h = hyp_;
            h[in[k]] = false;
            auto [S, IDX] = makeParse(h);
            if (int(S[k].size()) >= 2 * buffer) h[IDX[k][sampleSplit(S[k], buffer)]] = true;
            v.push_back(h);
        }
        return v;
    }
    std::vector<Hyp> removeTried(std::vector<Hyp> prop) const {
        // intersect(prop, hist, 'rows') removes the first occurrence of each tried row
        std::vector<Hyp> tried = hist_;
        std::sort(tried.begin(), tried.end());
        tried.erase(std::unique(tried.begin(), tried.end()), tried.end());
        std::vector<bool> drop(prop.size(), false);
        for (auto& t : tried)
            for (size_t i = 0; i < prop.size(); ++i)
                if (prop[i] == t) { drop[i] = true; break; }
        std::vector<Hyp> out;
        for (size_t i = 0; i < prop.size(); ++i) if (!drop[i]) out.push_back(prop[i]);
        return out;
    }
    void flipDir() {
        std::reverse(hyp_.begin(), hyp_.end());
        for (auto& h : hist_) std::reverse(h.begin(), h.end());
        std::reverse(traj_.begin(), traj_.end());
    }
    void optimizeDirection() {
        double cur = score(hyp_).score;
        flipDir();
        double fl = score(hyp_).score;
        if (aeq(fl, cur) || (std::isinf(fl) && fl == cur)) {
            if (rng().rand() > 0.5) flipDir();
        } else if (fl > cur) {
        } else {
            flipDir();
        }
    }

    Traj traj_;
    const Library& L_;
    BottomUpPS ps_;
    Hyp hyp_;
    std::vector<Hyp> hist_;
};

std::vector<Traj> searchSubStk(Traj traj, const Library& L) { return SearchSubStk(std::move(traj), L).run(); }

// ---------------- sequence_to_MP / parses_to_MPs ----------------
MotorProgram sequenceToMP(const Parse& S, const BImg& I, const Library& L) {
    BottomUpPS ps;
    MotorProgram M;
    M.I = I;
    M.parameters = Params();
    M.S.resize(S.size());
    for (size_t sid = 0; sid < S.size(); ++sid) {
        const int nsub = int(S[sid].size());
        Stroke& st = M.S[sid];
        st.shapes_token = Shapes(L.ncpt, nsub);
        for (int b = 0; b < nsub; ++b) {
            Normed nd = normalizeStk(S[sid][b], L.newscale);
            ClassifyResult c = classifyTrajAsSubid(nd.shape, nd.scale, L);
            st.ids.push_back(c.indx);
            st.invscales_token.push_back(1.0 / nd.scale);
            st.angles_token.push_back(0.0);
            st.shapes_token.setCpts(b, c.bspline);
        }
        st.invscales_type = st.invscales_token;
        st.pos_token = S[sid][0][0];
        st.hasPos = true;
    }
    M.epsilon = ps.init_epsilon;
    M.blur_sigma = ps.init_blur_sigma;
    return M;
}

void optimizeOrderMP(MotorProgram& Q, const Library& L) {
    BottomUpPS ps;
    std::vector<std::vector<int>> P;
    if (Q.ns() <= ps.max_ns_all_perm) P = perms(Q.ns());
    else {
        for (int i = 0; i < 120; ++i) P.push_back(rng().randperm(Q.ns()));
        P = uniqueRows(P);
    }
    std::vector<double> scores(P.size());
    ScoreOpts o;
    o.image = false;
    for (size_t i = 0; i < P.size(); ++i) {
        MotorProgram QQ = Q;
        for (int k = 0; k < Q.ns(); ++k) QQ.S[k] = Q.S[P[i][k]];
        scores[i] = scoreMPNoRel(QQ, L, o);
    }
    int w = randmax(scores);
    std::vector<Stroke> S2(Q.ns());
    for (int k = 0; k < Q.ns(); ++k) S2[k] = Q.S[P[w][k]];
    Q.S = S2;
}

static std::vector<MotorProgram> pickKBest(const std::vector<MotorProgram>& list, const Library& L, int K) {
    std::vector<double> scores(list.size(), -kInf);
    ScoreOpts o;
    o.image = false;
    for (size_t i = 0; i < list.size(); ++i) scores[i] = scoreMPNoRel(list[i], L, o);
    auto idx = randsortDescend(scores);
    std::vector<MotorProgram> out;
    for (int i = 0; i < std::min<int>(K, int(list.size())); ++i) out.push_back(list[idx[i]]);
    return out;
}

std::vector<MotorProgram> generateRandomParses(const BImg& I, const Library& L, int ninit, ParseStats* st) {
    require(I.count() < I.d.size() - I.count(), "image must have fewer ink pixels than background");
    if (I.count() == 0) return {};
    const int dead0 = gSkeletonDeadEnds;
    UGraph G = extractSkeleton(I, L);
    BottomUpPS ps;
    RandomWalker RW(G, ps);
    // ProcessParses
    std::vector<Walk> walks;
    std::vector<Traj> stks;
    auto addParse = [&](const Walk& wNew) {
        Walk w = walkToCanonical(wNew);
        for (auto& o : walks) if (isequalWalk(w, o)) return;
        walks.push_back(w);
        for (auto& s : w) {
            bool seen = false;
            for (auto& t : stks) if (t == s) { seen = true; break; }
            if (!seen) stks.push_back(s);
        }
    };
    for (int i = 0; i < ps.nwalk_det; ++i) addParse(RW.detWalk());
    int walkCount = int(walks.size());
    while (int(stks.size()) < ps.max_nstroke && walkCount < ps.max_nwalk) {
        addParse(RW.sample());
        ++walkCount;
    }
    // freeze: index, smooth and sub-parse the unique strokes
    std::vector<std::vector<int>> indx(walks.size());
    for (size_t i = 0; i < walks.size(); ++i)
        for (auto& s : walks[i]) {
            int k = int(std::find(stks.begin(), stks.end(), s) - stks.begin());
            require(k < int(stks.size()), "stroke not found");
            indx[i].push_back(k);
        }
    std::vector<std::vector<Traj>> sub(stks.size());
    for (size_t i = 0; i < stks.size(); ++i) {
        Traj sm = fitSmoothStk(stks[i], I, ps);
        sub[i] = searchSubStk(imgToMotor(sm), L);
    }
    std::vector<MotorProgram> MP;
    for (size_t i = 0; i < walks.size(); ++i) {
        Parse P;
        for (int k : indx[i]) P.push_back(sub[k]);
        MP.push_back(sequenceToMP(P, I, L));
    }
    if (std::getenv("PMF_DEBUG")) {
        for (size_t i = 0; i < walks.size() && i < 6; ++i) {
            std::fprintf(stderr, "walk %zu:", i);
            for (int k : indx[i]) {
                std::fprintf(stderr, " stroke(%zu pts ->", stks[k].size());
                for (auto& t : sub[k]) std::fprintf(stderr, " %zu", t.size());
                std::fprintf(stderr, ")");
            }
            std::fprintf(stderr, " score=%.2f\n", scoreMPNoRel(MP[i], L, [] { ScoreOpts o; o.image = false; return o; }()));
        }
    }
    auto pass1 = pickKBest(MP, L, ninit * ps.nwalk_order_mult);
    for (auto& m : pass1) optimizeOrderMP(m, L);
    auto pass2 = pickKBest(pass1, L, ninit);
    if (st) {
        st->walks = int(walks.size());
        st->uniqueStrokes = int(stks.size());
        st->nodes = G.n();
        st->edges = int(G.S.size());
        st->deadEnds = gSkeletonDeadEnds - dead0;
    }
    return pass2;
}

}  // namespace pmf::bpl
