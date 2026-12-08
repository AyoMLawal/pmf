// Ports of search/{SearchForParse,SearchMoves,SearchSplitMerge}.m,
// optimization/{argmax_fit_type,model_to_vec_fit_type,vec_to_model_fit_type,
// cache_enum_all_relations}.m and fit_motorprograms.m.
#include <algorithm>
#include <functional>
#include <numeric>

#include "pmf/bpl/parse.hpp"

namespace pmf::bpl {

static std::vector<int> allSid(const MotorProgram& M) {
    std::vector<int> l(M.ns());
    std::iota(l.begin(), l.end(), 0);
    return l;
}

// ---------------- argmax_fit_type ----------------
static void modelToVecFitType(const MotorProgram& M, const std::vector<int>& list, std::vector<double>& th,
                              std::vector<double>& lb, std::vector<double>& ub) {
    const double ee = 1e-4;
    th = {M.epsilon, M.blur_sigma};
    lb = {M.parameters.min_epsilon, M.parameters.min_blur_sigma};
    ub = {M.parameters.max_epsilon, M.parameters.max_blur_sigma};
    for (int i : list) {
        const Stroke& s = M.S[i];
        require(s.shapes_type.empty(), "model_to_vec_fit_type: shapes_type must be empty");
        th.push_back(s.pos_token[0]); lb.push_back(0 + ee); ub.push_back(M.parameters.imsize[0] - ee);
        th.push_back(s.pos_token[1]); lb.push_back(-M.parameters.imsize[1] + ee); ub.push_back(0 - ee);
        for (double v : s.shapes_token.d) { th.push_back(v); lb.push_back(-kInf); ub.push_back(kInf); }
        for (double v : s.invscales_type) { th.push_back(v); lb.push_back(ee); ub.push_back(1 - ee); }
        for (double v : s.invscales_token) { th.push_back(v); lb.push_back(ee); ub.push_back(1 - ee); }
    }
}

static void vecToModelFitType(const std::vector<double>& th, MotorProgram& M, const std::vector<int>& list) {
    size_t c = 0;
    M.epsilon = th[c++];
    M.blur_sigma = th[c++];
    for (int i : list) {
        Stroke& s = M.S[i];
        s.pos_token = {th[c], th[c + 1]};
        c += 2;
        for (auto& v : s.shapes_token.d) v = th[c++];
        for (auto& v : s.invscales_type) v = th[c++];
        for (auto& v : s.invscales_token) v = th[c++];
    }
}

// Bound-constrained minimisation standing in for fmincon (active-set): projected
// BFGS with forward-difference gradients, TolFun 1e-4, MaxFunEvals 100*n.
static std::vector<double> minimizeBounded(const std::function<double(const std::vector<double>&)>& f,
                                           std::vector<double> x, const std::vector<double>& lb,
                                           const std::vector<double>& ub) {
    const size_t n = x.size();
    for (size_t i = 0; i < n; ++i) x[i] = std::clamp(x[i], lb[i], ub[i]);
    long evals = 0;
    const long maxEvals = 100 * long(n);
    auto F = [&](const std::vector<double>& z) { ++evals; return f(z); };
    double fx = F(x);
    if (!std::isfinite(fx)) return x;
    auto grad = [&](const std::vector<double>& z, double fz) {
        std::vector<double> g(n);
        for (size_t i = 0; i < n; ++i) {
            double h = 1.4901161193847656e-08 * std::max(std::abs(z[i]), 1.0);
            std::vector<double> y = z;
            if (y[i] + h > ub[i]) h = -h;
            y[i] += h;
            double fy = F(y);
            g[i] = std::isfinite(fy) ? (fy - fz) / h : 0;
        }
        return g;
    };
    std::vector<double> H(n * n, 0);
    for (size_t i = 0; i < n; ++i) H[i * n + i] = 1;
    std::vector<double> g = grad(x, fx);
    for (int iter = 0; iter < 400 && evals < maxEvals; ++iter) {
        std::vector<bool> active(n);
        for (size_t i = 0; i < n; ++i)
            active[i] = (x[i] <= lb[i] && g[i] > 0) || (x[i] >= ub[i] && g[i] < 0);
        std::vector<double> d(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (active[i]) continue;
            double s = 0;
            for (size_t j = 0; j < n; ++j) if (!active[j]) s -= H[i * n + j] * g[j];
            d[i] = s;
        }
        double slope = 0;
        for (size_t i = 0; i < n; ++i) slope += d[i] * g[i];
        if (slope >= 0) {  // not a descent direction: reset to steepest descent
            std::fill(H.begin(), H.end(), 0);
            for (size_t i = 0; i < n; ++i) { H[i * n + i] = 1; d[i] = active[i] ? 0 : -g[i]; }
            slope = 0;
            for (size_t i = 0; i < n; ++i) slope += d[i] * g[i];
            if (slope >= 0) break;
        }
        double t = 1, fnew = kInf;
        std::vector<double> xn(n);
        bool ok = false;
        for (int ls = 0; ls < 30 && evals < maxEvals; ++ls) {
            for (size_t i = 0; i < n; ++i) xn[i] = std::clamp(x[i] + t * d[i], lb[i], ub[i]);
            fnew = F(xn);
            if (std::isfinite(fnew) && fnew <= fx + 1e-4 * t * slope) { ok = true; break; }
            t *= 0.5;
        }
        if (!ok) break;
        double df = fx - fnew;
        std::vector<double> gn = grad(xn, fnew);
        std::vector<double> s(n), y(n);
        double sy = 0;
        for (size_t i = 0; i < n; ++i) { s[i] = xn[i] - x[i]; y[i] = gn[i] - g[i]; sy += s[i] * y[i]; }
        x = xn;
        fx = fnew;
        g = gn;
        if (std::abs(df) < 1e-4 * (1 + std::abs(fx))) break;
        if (sy > 1e-12) {  // BFGS update of the inverse Hessian
            std::vector<double> Hy(n, 0);
            for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < n; ++j) Hy[i] += H[i * n + j] * y[j];
            double yHy = 0;
            for (size_t i = 0; i < n; ++i) yHy += y[i] * Hy[i];
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    H[i * n + j] += ((sy + yHy) * s[i] * s[j]) / (sy * sy) - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
        }
    }
    return x;
}

double argmaxFitType(MotorProgram& Minit, const Library& L, std::vector<int> list) {
    if (list.empty()) list = allSid(Minit);
    MotorProgram M = Minit;
    const bool hasRel = M.hasRelations(list);
    std::vector<RelList> allR;
    if (!hasRel)
        for (int s = 0; s < M.ns(); ++s)
            allR.push_back(enumAllRelations(std::vector<Stroke>(M.S.begin(), M.S.begin() + s), L));
    ScoreOpts o;
    o.strokes = list;
    auto fmin = [&](const std::vector<double>& th) {
        MotorProgram Q = M;
        vecToModelFitType(th, Q, list);
        try {
            if (!hasRel) argmaxRelations(L, Q, &allR, list);
            return -scoreMP(Q, L, o);
        } catch (const ModelError&) {
            return kInf;
        }
    };
    std::vector<double> th0, lb, ub;
    modelToVecFitType(M, list, th0, lb, ub);
    std::vector<double> thF = minimizeBounded(fmin, th0, lb, ub);
    double scoreF = -fmin(thF);
    vecToModelFitType(thF, Minit, list);
    return scoreF;
}

// ---------------- SearchMoves ----------------
struct SearchPM { const Library* lib; bool fast; int maxAllPerm; };

static void optimizeGrad(const SearchPM& sp, MotorProgram& Q, std::vector<int> list = {}) {
    if (!sp.fast) argmaxFitType(Q, *sp.lib, list);  // fast mode skips the gradient step
}

static void optimizeSubids(const SearchPM& sp, MotorProgram& Q, std::vector<int> list = {}) {
    if (list.empty()) list = allSid(Q);
    for (int sid : list) optimizeThisSubid(Q, sid, *sp.lib);
}

static void flipDirection(const SearchPM& sp, MotorProgram& Q, int sid) {
    flipStroke(Q.S[sid]);
    optimizeSubids(sp, Q, {sid});
    optimizeGrad(sp, Q, {sid});
}

static double optimizeRelations(const SearchPM& sp, MotorProgram& Q) {
    auto ll = argmaxRelations(*sp.lib, Q);
    return std::accumulate(ll.begin(), ll.end(), 0.0);
}

static void optimizeOrder(const SearchPM& sp, MotorProgram& Q) {
    std::vector<std::vector<int>> P;
    if (Q.ns() <= sp.maxAllPerm) P = perms(Q.ns());
    else {
        long np = 1;
        for (int k = 2; k <= sp.maxAllPerm; ++k) np *= k;
        for (long i = 0; i < np; ++i) P.push_back(rng().randperm(Q.ns()));
        P = uniqueRows(P);
    }
    std::vector<double> scores(P.size());
    for (size_t i = 0; i < P.size(); ++i) {
        MotorProgram QQ = Q;
        for (int k = 0; k < Q.ns(); ++k) QQ.S[k] = Q.S[P[i][k]];
        scores[i] = optimizeRelations(sp, QQ);
    }
    int w = randmax(scores);
    std::vector<Stroke> S2(Q.ns());
    for (int k = 0; k < Q.ns(); ++k) S2[k] = Q.S[P[w][k]];
    Q.S = S2;
}

static void moveOptDirOrderRel(const SearchPM& sp, MotorProgram& M) {
    std::vector<MotorProgram> Qflip(M.ns(), M);
    for (int sid = 0; sid < M.ns(); ++sid) flipDirection(sp, Qflip[sid], sid);
    std::vector<std::vector<bool>> bin;
    if (M.ns() <= sp.maxAllPerm) {
        bin = {{true}, {false}};  // all_binary_strings
        for (int i = 2; i <= M.ns(); ++i) {
            std::vector<std::vector<bool>> nb;
            for (bool lead : {true, false})
                for (auto& r : bin) { auto x = r; x.insert(x.begin(), lead); nb.push_back(x); }
            bin = nb;
        }
    } else {
        for (int i = 0; i < (1 << sp.maxAllPerm); ++i) {
            std::vector<bool> r(M.ns());
            for (auto&& b : r) b = rng().rand() > .5;
            bin.push_back(r);
        }
        std::sort(bin.begin(), bin.end());
        bin.erase(std::unique(bin.begin(), bin.end()), bin.end());
    }
    std::vector<double> scores(bin.size());
    std::vector<MotorProgram> store(bin.size());
    for (size_t i = 0; i < bin.size(); ++i) {
        MotorProgram Q = M;
        for (int sid = 0; sid < M.ns(); ++sid)
            if (bin[i][sid]) Q.S[sid] = Qflip[sid].S[sid];
        optimizeOrder(sp, Q);
        optimizeRelations(sp, Q);
        scores[i] = scoreMP(Q, *sp.lib);
        store[i] = Q;
    }
    M = store[randmax(scores)];
}

// ---------------- SearchSplitMerge.m ----------------
static MotorProgram searchSplitMerge(MotorProgram M, const Library& L) {
    require(M.hasRelations(), "split/merge needs relations");
    struct Move { bool split; int a, b; bool operator==(const Move& o) const { return split == o.split && a == o.a && b == o.b; } };
    std::optional<Move> tabu;
    double scoreM = scoreMP(M, L);
    bool accept = true;
    while (accept) {
        accept = false;
        std::vector<Move> moves, rev;
        for (int sid = 0; sid + 1 < M.ns(); ++sid) {  // all_merge_moves (valid_merge)
            const auto& R2 = M.S[sid + 1].R;
            require(R2.has_value(), "split/merge: missing relation");
            if (R2->type == RType::End && R2->attach_spot == sid + 1) {
                moves.push_back({false, sid, sid + 1});
                rev.push_back({true, sid, M.S[sid].nsub() + 1});
            }
        }
        for (int sid = 0; sid < M.ns(); ++sid)  // all_split_moves
            for (int bid = 2; bid <= M.S[sid].nsub(); ++bid) {
                moves.push_back({true, sid, bid});
                rev.push_back({false, sid, sid + 1});
            }
        for (size_t i = 0; i < moves.size(); ++i) {
            if (tabu && moves[i] == *tabu) continue;
            MotorProgram Q = M;
            try {
                if (moves[i].split) {
                    Stroke S1, S2;
                    splitStroke(M.S[moves[i].a], moves[i].b, S1, S2);
                    Q.S.erase(Q.S.begin() + moves[i].a);
                    Q.S.insert(Q.S.begin() + moves[i].a, {S1, S2});
                    Q.clearRelations();
                    argmaxRelations(L, Q);
                    optimizeThisSubid(Q, moves[i].a, L);
                    optimizeThisSubid(Q, moves[i].a + 1, L);
                } else {
                    Stroke Z = mergeStrokes(M.S[moves[i].a], M.S[moves[i].a + 1]);
                    Q.S[moves[i].a] = Z;
                    Q.S.erase(Q.S.begin() + moves[i].a + 1);
                    Q.clearRelations();
                    argmaxRelations(L, Q);
                    optimizeThisSubid(Q, moves[i].a, L);
                    argmaxFitType(Q, L, {moves[i].a});
                    optimizeThisSubid(Q, moves[i].a, L);
                }
                double sQ = scoreMP(Q, L);
                if (sQ > scoreM) {
                    M = Q;
                    scoreM = sQ;
                    tabu = rev[i];
                    accept = true;
                    break;
                }
            } catch (const ModelError&) {
            }
        }
    }
    return M;
}

MotorProgram searchForParse(MotorProgram M, const Library& L, bool fastMode) {
    SearchPM sp{&L, fastMode, fastMode ? 4 : 6};  // MAX_NS_ALL_PERM (minus 2 in fast mode)
    require(!M.hasRelations(), "SearchForParse: relations already present");
    optimizeGrad(sp, M);
    optimizeSubids(sp, M);
    optimizeGrad(sp, M);
    moveOptDirOrderRel(sp, M);
    if (!fastMode) M = searchSplitMerge(M, L);
    return M;
}

FitResult fitMotorPrograms(const BImg& I, const Library& L, int K, bool fastMode) {
    FitResult r;
    auto init = generateRandomParses(I, L, K, &r.stats);
    std::vector<MotorProgram> fin;
    for (auto& m : init) fin.push_back(searchForParse(m, L, fastMode));
    std::vector<double> sc;
    for (auto& m : fin) sc.push_back(scoreMP(m, L));
    std::vector<int> idx(fin.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    for (int i : idx) { r.models.push_back(fin[i]); r.scores.push_back(sc[i]); }
    // The type-level MCMC of fit_motorprograms (RunMCMCType) only resamples
    // type-level variables; PMF reads only token-level parameters of its first
    // sample, which that chain never changes, so it is not run here.
    return r;
}

}  // namespace pmf::bpl
