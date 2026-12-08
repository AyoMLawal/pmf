// Ports of bottomup/skeleton/{extract_skeleton,extract_junctions,trace_graph,UGraph}.m
// and bottomup/initialize/expand_unif_interp.m
#include <algorithm>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <set>

#include "pmf/bpl/parse.hpp"

namespace pmf::bpl {

int gSkeletonDeadEnds = 0;

// expand_unif_interp.m
static Traj expandUnifInterp(const Traj& traj, double desired) {
    const size_t n = traj.size();
    Traj out;
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {
            double d = std::hypot(traj[i][0] - traj[i - 1][0], traj[i][1] - traj[i - 1][1]);
            double rough = d / desired;
            double fl = std::max(std::floor(rough), 1.0), ce = std::max(std::ceil(rough), 1.0);
            double fe = fl * std::abs(desired - d / fl), cerr = ce * std::abs(desired - d / ce);
            int div = int(fe <= cerr ? fl : ce);
            auto xi = linspace(0, 1, div + 1);
            for (int k = 1; k < div; ++k)
                out.push_back({traj[i - 1][0] + (traj[i][0] - traj[i - 1][0]) * xi[k],
                               traj[i - 1][1] + (traj[i][1] - traj[i - 1][1]) * xi[k]});
        }
        out.push_back(traj[i]);
    }
    return out;
}

// extract_junctions.m: end points, plus pixels with crossing number >= 3 or >= 4 neighbours
static BImg extractJunctions(const BImg& T) {
    BImg SN = bwEndpoints(T);
    // ring N, NE, E, SE, S, SW, W, NW (fIP)
    const int dr[8] = {-1, -1, 0, 1, 1, 1, 0, -1}, dc[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    for (int c = 0; c < T.cols; ++c)
        for (int r = 0; r < T.rows; ++r) {
            if (!T(r, c)) continue;
            int x[8], nb = 0;
            for (int k = 0; k < 8; ++k) { x[k] = T.get(r + dr[k], c + dc[k], 0) ? 1 : 0; nb += x[k]; }
            int trans = 0;
            for (int k = 0; k < 8; ++k) trans += std::abs(x[(k + 1) % 8] - x[k]);
            double NC = trans / 2.0;
            if (NC >= 3 - 2.220446049250313e-16 || nb >= 4 - 2.220446049250313e-16) SN(r, c) = 1;
        }
    for (const auto& pid : bwConnComp(T, 8)) {
        bool any = false;
        for (int p : pid) any = any || SN.d[p];
        if (!any) {
            int best = pid[0];
            for (int p : pid)
                if (p % T.rows < best % T.rows) best = p;  // first pixel of minimum row
            SN.d[best] = 1;
        }
    }
    return SN;
}

// trace_graph.m
static UGraph traceGraph(const BImg& T, BImg J, const BImg& I, const Library& lib) {
    const int R = T.rows;
    auto lind = [&](int r, int c) { return c * R + r; };
    BImg U(T.rows, T.cols, 0);
    std::vector<int> jx, jy;  // 0-based
    for (int c = 0; c < T.cols; ++c)
        for (int r = 0; r < T.rows; ++r)
            if (J(r, c)) { jx.push_back(r); jy.push_back(c); }
    auto neighbors = [&](int r, int c, auto pred) {
        std::vector<std::array<int, 2>> nb;
        for (int cc = std::max(c - 1, 0); cc <= std::min(c + 1, T.cols - 1); ++cc)
            for (int rr = std::max(r - 1, 0); rr <= std::min(r + 1, T.rows - 1); ++rr)
                if (!(rr == r && cc == c) && pred(rr, cc)) nb.push_back({rr, cc});
        return nb;
    };
    std::vector<std::vector<std::array<int, 2>>> NF;
    for (size_t i = 0; i < jx.size(); ++i) NF.push_back(neighbors(jx[i], jy[i], [&](int a, int b) { return T(a, b) != 0; }));

    std::vector<std::vector<std::array<int, 2>>> paths;
    std::map<std::pair<int, int>, std::vector<int>> EI;
    auto nodeOf = [&](int r, int c) -> int {
        for (size_t k = 0; k < jx.size(); ++k)
            if (jx[k] == r && jy[k] == c) return int(k);
        return -1;
    };
    const size_t nInitial = jx.size();
    for (size_t i = 0; i < nInitial; ++i) {
        std::array<int, 2> start{jx[i], jy[i]};
        auto blist = NF[i];
        for (auto br : blist) {
            if (U(br[0], br[1])) continue;
            std::vector<std::array<int, 2>> path{start, br};
            if (J(br[0], br[1])) {
                if (lind(br[0], br[1]) > lind(start[0], start[1])) continue;
            } else {
                U(br[0], br[1]) = 1;
                BImg tabu(T.rows, T.cols, 0);
                for (auto& b : blist) tabu(b[0], b[1]) = 1;
                tabu(start[0], start[1]) = 1;
                // continuepath / pathstep
                std::array<int, 2> next = br;
                while (!J(next[0], next[1])) {
                    auto cand = neighbors(next[0], next[1], [&](int a, int b) { return T(a, b) && !U(a, b) && !tabu(a, b); });
                    if (cand.empty()) {
                        // MATLAB stops with "no neighbors to continue path"; treat the
                        // dead end as a new end point instead.
                        J(next[0], next[1]) = 1;
                        jx.push_back(next[0]);
                        jy.push_back(next[1]);
                        ++gSkeletonDeadEnds;
                        break;
                    }
                    if (cand.size() > 1) {
                        std::vector<std::array<int, 2>> js;
                        for (auto& q : cand) if (J(q[0], q[1])) js.push_back(q);
                        if (!js.empty()) cand = js;
                        size_t w = 0;
                        int bestd = 1 << 30;
                        for (size_t k = 0; k < cand.size(); ++k) {
                            int d = std::abs(cand[k][0] - next[0]) + std::abs(cand[k][1] - next[1]);
                            if (d < bestd) { bestd = d; w = k; }
                        }
                        cand = {cand[w]};
                    }
                    next = cand[0];
                    U(next[0], next[1]) = 1;
                    path.push_back(next);
                    tabu = BImg(T.rows, T.cols, 0);
                }
                for (size_t k = 0; k < J.d.size(); ++k) if (J.d[k]) U.d[k] = 0;
            }
            paths.push_back(path);
            auto fin = path.back();
            int s = int(i), f = nodeOf(fin[0], fin[1]);
            auto& v = EI[{s, f}];
            v.push_back(int(paths.size()));
            EI[{f, s}] = v;
        }
    }
    UGraph g;
    g.lib = &lib;
    g.I = I;
    const int n = int(jx.size());
    for (int k = 0; k < n; ++k) g.G.push_back({double(jx[k] + 1), double(jy[k] + 1)});
    g.E.assign(n, std::vector<char>(n, 0));
    g.EI.assign(n, std::vector<std::vector<int>>(n));
    for (auto& kv : EI) {
        g.E[kv.first.first][kv.first.second] = 1;
        g.EI[kv.first.first][kv.first.second] = kv.second;
    }
    for (auto& p : paths) {
        Traj t;
        for (auto& q : p) t.push_back({double(q[0] + 1), double(q[1] + 1)});
        g.S.push_back(t);
    }
    return g;
}

UGraph extractSkeleton(const BImg& I, const Library& lib) {
    BImg T = bwThin(bwFill(I));
    BImg J = extractJunctions(T);
    UGraph U = traceGraph(T, J, I, lib);
    if (std::getenv("PMF_DEBUG")) {
        std::fprintf(stderr, "raw graph: %d nodes, %zu edges\n", U.n(), U.S.size());
        for (int k = 0; k < U.n(); ++k) std::fprintf(stderr, "  raw node %d (%g,%g)\n", k, U.G[k][0], U.G[k][1]);
    }
    U.cleanSkeleton();
    return U;
}

// ---------------- UGraph ----------------
int UGraph::mapPtToNi(const Vec2& p) const {
    int w = -1;
    double best = kInf;
    for (int i = 0; i < n(); ++i) {
        double d = std::hypot(p[0] - G[i][0], p[1] - G[i][1]);
        if (d < best) { best = d; w = i; }
    }
    require(w >= 0 && aeq(best, 0), "UGraph: point is not a node");
    return w;
}

std::vector<std::array<int, 2>> UGraph::linkEiToNi() const {
    std::vector<std::array<int, 2>> y(S.size());
    for (size_t i = 0; i < S.size(); ++i) y[i] = {mapPtToNi(S[i].front()), mapPtToNi(S[i].back())};
    return y;
}

void UGraph::getBranches(const Vec2& pt, std::vector<int>& vei, std::vector<bool>& flip) const {
    int ni = mapPtToNi(pt);
    vei.clear();
    flip.clear();
    for (int j = 0; j < n(); ++j)
        for (int e : EI[ni][j]) vei.push_back(e);
    for (int e : vei) {
        const Traj& t = S[e - 1];
        if (pt == t.front()) flip.push_back(false);
        else if (pt == t.back()) flip.push_back(true);
        else throw ModelError("cannot map point to its paths");
    }
}

BImg UGraph::maxCircleMask() const {
    BImg mask(I.rows, I.cols, 0);
    for (int k = 0; k < n(); ++k) {
        int pr = int(std::lround(G[k][0])), pc = int(std::lround(G[k][1]));
        for (const auto& m : lib->circleMasks) {
            std::vector<int> lin;
            for (auto& q : m) {
                int r = q[0] + pr, c = q[1] + pc;
                if (r <= 0 || r > I.rows || c <= 0 || c > I.cols) continue;
                lin.push_back((c - 1) * I.rows + (r - 1));
            }
            bool fit = true;
            for (int p : lin) fit = fit && I.d[p];
            if (!fit) break;
            for (int p : lin) mask.d[p] = 1;
        }
    }
    return mask;
}

std::vector<int> UGraph::clusterG(const BImg& mask) const {
    Img<int> L = bwLabel(mask, 4);
    std::vector<int> C(n());
    for (int k = 0; k < n(); ++k) C[k] = L(int(std::lround(G[k][0])) - 1, int(std::lround(G[k][1])) - 1);
    return C;
}

void UGraph::cleanSkeleton() {
    BImg mask = maxCircleMask();
    std::vector<int> C = clusterG(mask);
    auto hasRmv = [](const std::vector<int>& c, int& maxc) {
        std::vector<int> nz;
        for (int v : c) if (v != 0) nz.push_back(v);
        maxc = nz.empty() ? 0 : *std::max_element(nz.begin(), nz.end());
        std::set<int> u(nz.begin(), nz.end());
        return u.size() != nz.size();
    };
    int nc;
    while (hasRmv(C, nc)) {
        for (int i = 1; i <= nc; ++i) {
            std::vector<bool> sel(n());
            int cnt = 0;
            for (int k = 0; k < n(); ++k) { sel[k] = C[k] == i; cnt += sel[k]; }
            if (cnt > 1) {
                merge(sel, mask);
                C = clusterG(mask);
                break;
            }
        }
    }
}

void UGraph::merge(const std::vector<bool>& sel, const BImg& mask) {
    std::vector<int> si, ni;
    for (int k = 0; k < n(); ++k) (sel[k] ? si : ni).push_back(k);
    const int nn = int(ni.size());
    std::vector<char> newRowE(nn, 0);
    std::vector<std::vector<int>> newRowEI(nn);
    for (int j = 0; j < nn; ++j)
        for (int s : si) {
            if (E[s][ni[j]]) newRowE[j] = 1;
            for (int e : EI[s][ni[j]]) newRowEI[j].push_back(e);
        }
    std::vector<int> ss;
    for (int b : si)        // tovec over EI(sel,sel) in column-major order, then unique
        for (int a : si)
            for (int e : EI[a][b]) ss.push_back(e);
    std::sort(ss.begin(), ss.end());
    ss.erase(std::unique(ss.begin(), ss.end()), ss.end());
    std::vector<int> keep, rmv;
    for (int e : ss) {
        bool all = true;
        for (auto& p : S[e - 1]) {
            int r = int(std::lround(p[0])) - 1, c = int(std::lround(p[1])) - 1;
            all = all && mask.get(r, c, 0);
        }
        (all ? rmv : keep).push_back(e);
    }
    Vec2 nw{0, 0};
    for (int s : si) { nw[0] += G[s][0]; nw[1] += G[s][1]; }
    nw[0] /= si.size();
    nw[1] /= si.size();
    std::vector<Vec2> Grmv;
    for (int s : si) Grmv.push_back(G[s]);

    std::vector<Vec2> G2;
    for (int k : ni) G2.push_back(G[k]);
    G2.push_back(nw);
    std::vector<std::vector<char>> E2(nn + 1, std::vector<char>(nn + 1, 0));
    std::vector<std::vector<std::vector<int>>> EI2(nn + 1, std::vector<std::vector<int>>(nn + 1));
    for (int a = 0; a < nn; ++a)
        for (int b = 0; b < nn; ++b) { E2[a][b] = E[ni[a]][ni[b]]; EI2[a][b] = EI[ni[a]][ni[b]]; }
    for (int j = 0; j < nn; ++j) {
        E2[nn][j] = E2[j][nn] = newRowE[j];
        EI2[nn][j] = EI2[j][nn] = newRowEI[j];
    }
    E2[nn][nn] = !keep.empty();
    EI2[nn][nn] = keep;
    // remove edges fully inside the merged region and renumber
    std::vector<Traj> S2;
    for (size_t e = 1; e <= S.size(); ++e)
        if (std::find(rmv.begin(), rmv.end(), int(e)) == rmv.end()) S2.push_back(S[e - 1]);
    for (auto& row : EI2)
        for (auto& cell : row)
            for (auto& el : cell) {
                int below = 0;
                for (int r : rmv) below += r < el;
                el -= below;
            }
    for (auto& path : S2) {
        for (auto& g : Grmv)
            for (auto& p : path)
                if (std::hypot(p[0] - g[0], p[1] - g[1]) < .001) p = nw;
        path = expandUnifInterp(path, 1);
    }
    G = G2;
    E = E2;
    EI = EI2;
    S = S2;
}

}  // namespace pmf::bpl
