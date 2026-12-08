// Port of models/building/*.m: the facade grammar used for the SCSC D11 building.
#pragma once
#include "pmf/rule.hpp"

namespace pmf::building {

using S = std::vector<std::string>;

struct BoxRule : RuleT<BoxRule, Kind::Box> {
    BoxRule(Resource* r, const Scope& s) : RuleT(r, s) { isTerminal = true; }
};

struct WindowRule : RuleT<WindowRule, Kind::Window> {
    WindowRule(Resource* r, const Scope& s) : RuleT(r, s) { isTerminal = true; }
    void render() override {}  // windows are holes: nothing is sampled
};

// @ArcRule: an arched doorway with a ring, rendered as the wall around it.
struct ArcRule : RuleT<ArcRule, Kind::Arc> {
    std::array<double, 3> params;  // zWinArc, zArc, zWallBottom
    ArcRule(Resource* r, const Scope& s, std::array<double, 3> p) : RuleT(r, s), params(p) { isTerminal = true; }

    static Cloud filter(const Cloud& cloud, double r, double delta, double centerX, double centerZ, double alpha,
                        double extru, double zBottom) {
        require(delta > 0, "ArcRule.filter: delta");
        require(alpha >= 0 && alpha <= M_PI / 2, "ArcRule.filter: alpha");
        const double R = r + delta, x0 = centerX, x1 = centerX + r * std::sin(alpha), x2 = x1 + delta;
        Cloud pts;
        pts.reserve(cloud.size());
        for (const Vec3& p : cloud) {
            double dx = p[0] - centerX, dz = p[2] - centerZ;
            double d = std::sqrt(dx * dx + p[1] * p[1] + dz * dz);
            if (p[0] > x0 && p[0] < x1) {
                if (p[2] < zBottom) {
                    pts.push_back(p);
                } else if (p[2] > centerZ) {
                    if (d < R && d > r) { pts.push_back(p); pts.back()[1] += extru; }
                    else if (d >= R) pts.push_back(p);
                }
            } else if (p[0] > x1 && p[0] < x2) {
                pts.push_back(p);
                if (d < R || p[2] < centerZ) pts.back()[1] += extru;
            }
        }
        size_t n = pts.size();
        for (size_t i = 0; i < n; ++i) {  // mirror about the arc's centre line
            Vec3 q = pts[i];
            q[0] = 2 * centerX - q[0];
            pts.push_back(q);
        }
        return pts;
    }

    static std::vector<Cloud> draw(double r, double delta, double centerX, double centerZ, double alpha,
                                   double extru, double zBottom) {
        const double R = r + delta, x0 = centerX, x1 = centerX + r * std::sin(alpha),
                     x1_ = centerX - r * std::sin(alpha), x2 = x1 + delta, x2_ = centerX - r * std::sin(alpha) - delta;
        double beta = std::acos(std::min(x2 - x0, R) / R);
        auto lin = [](double a, double b, int n) {
            std::vector<double> v(n);
            for (int i = 0; i < n; ++i) v[i] = (i == n - 1) ? b : a + (b - a) * i / double(n - 1);
            return v;
        };
        auto t = lin(M_PI / 2 - alpha, M_PI / 2 + alpha, 20);
        auto T = lin(M_PI - beta, beta, 23);
        double zi = std::sqrt(std::max(R * R - std::pow(r * std::sin(alpha) + delta, 2), 0.0)) + centerZ;
        Cloud ring{{x2, extru, zi}, {x2, extru, 0}, {x1, extru, 0}};
        for (double a : t) ring.push_back({centerX + r * std::cos(a), extru, centerZ + r * std::sin(a)});
        ring.push_back({x1_, extru, 0}); ring.push_back({x2_, extru, 0}); ring.push_back({x2_, extru, zi});
        for (double a : T) ring.push_back({centerX + R * std::cos(a), extru, centerZ + R * std::sin(a)});
        Cloud bottom{{x1, 0, 0}, {x1, 0, zBottom}, {x1_, 0, zBottom}, {x1_, 0, 0}};
        Cloud corner;
        for (double a : T) corner.push_back({centerX + R * std::cos(a), 0, centerZ + R * std::sin(a)});
        corner.push_back({x2, 0, centerZ + R});
        corner.push_back({x2_, 0, centerZ + R});
        return {ring, corner, bottom};
    }

    void render() override {
        const double xWallArc = res->th(15);
        const double arw = res->th(18) * xWallArc;
        const double arcExtru = res->th(17) * scope.reverse;
        const double s0 = scope.S[0] - 2 * arw;
        const double s2 = params[1];
        require(s2 > 0, "ArcRule: zArc");
        auto level = computeDividingLevel();
        double r, alpha, arcArea, centerX, centerZ;
        if (s0 > 2 * s2) {
            r = (s2 * s2 + s0 * s0 / 4) / (2 * s2);
            require(r > 0, "ArcRule: radius");
            alpha = std::asin(s0 / (2 * r));
            arcArea = alpha * r * r - 0.5 * s0 * (r - s2);
        } else {
            r = s0 / 2;
            arcArea = 0.25 * 2 * M_PI * r * r;
            alpha = M_PI / 2;
        }
        centerX = s0 / 2;
        centerZ = s2 - r;
        double windowArea = arcArea + params[0] * s0;
        double area = scope.S[0] * scope.S[2] - windowArea;
        require(area >= 0, "ArcRule: negative area");
        res->measure += area;

        auto xi = midpoints(level[0]);
        auto zi = midpoints(level[1]);
        Cloud grid;
        grid.reserve(xi.size() * zi.size());
        for (double fz : zi)
            for (double fx : xi) grid.push_back({scope.S[0] * fx, 0, scope.S[2] * fz});
        centerX += arw;
        centerZ += params[0] + params[2];
        Cloud pts = filter(grid, r, arw, centerX, centerZ, alpha, -arcExtru, params[2]);
        transform(pts, scope.R, scope.T);
        res->cloud.insert(res->cloud.end(), pts.begin(), pts.end());

        if (res->collectMesh) {
            for (Cloud& poly : draw(r, arw, centerX, centerZ, alpha, -arcExtru, params[2])) {
                transform(poly, scope.R, scope.T);
                std::vector<int> f;
                for (auto& p : poly) { f.push_back(int(res->mesh.vertices.size())); res->mesh.vertices.push_back(p); }
                res->mesh.faces.push_back(f);
                res->mesh.colors.push_back(scope.c);
            }
        }
    }
};

struct WallWindowWallRule : RuleT<WallWindowWallRule, Kind::WallWindowWall> {
    double p0;  // zWin
    WallWindowWallRule(Resource* r, const Scope& s, double p) : RuleT(r, s), p0(p) {}
    void produce() override {
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<WindowRule>(res, scope));
        auto out = splitNoRepeat(3, S{"floating", "absolute"}, {1, p0}, std::move(sym));
        push(out);
    }
};

struct TileRule : RuleT<TileRule, Kind::Tile> {
    double p0, p1;  // xWin, zWin
    TileRule(Resource* r, const Scope& s, double a, double b) : RuleT(r, s), p0(a), p1(b) {}
    void produce() override {
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<WallWindowWallRule>(res, scope, p1));
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        auto out = splitNoRepeat(1, S{"absolute", "floating"}, {p0, 1}, std::move(sym));
        if (out.size() == 2) out[1]->scope.T[1] -= res->th(16) * scope.reverse;
        push(out);
    }
};

struct TileHRule : RuleT<TileHRule, Kind::TileH> {
    double zWinUpper, xWallArc, xArc;
    TileHRule(Resource* r, const Scope& s, double a, double b, double c)
        : RuleT(r, s), zWinUpper(a), xWallArc(b), xArc(c) {}
    void produce() override {
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<WallWindowWallRule>(res, scope, zWinUpper));
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<WallWindowWallRule>(res, scope, zWinUpper));
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        double side = 0.5 * xArc + 0.5 * xWallArc;
        auto out = splitNoRepeat(1, S{"absolute", "absolute", "absolute", "floating"}, {side, xWallArc, side, 1},
                                 std::move(sym));
        if (out.size() == 4) out[3]->scope.T[1] -= res->th(16) * scope.reverse;
        if (scope.floorIndex == 1 && out.size() >= 3) {
            double arw = res->th(18) * res->th(15);
            for (int i = 0; i < 3; ++i) {
                out[i]->scope.S[2] -= arw;
                out[i]->scope.T[2] += arw;
                out[i]->computeTopDividingLevel();
            }
        }
        push(out);
    }
};

struct ArcTileHRule : RuleT<ArcTileHRule, Kind::ArcTileH> {
    std::array<double, 5> p;  // zWinArc, zArc, zWallBottom, xWallArc, xArc
    ArcTileHRule(Resource* r, const Scope& s, std::array<double, 5> q) : RuleT(r, s), p(q) {}
    void produce() override {
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<ArcRule>(res, scope, std::array<double, 3>{p[0], p[1], p[2]}));
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        auto out = splitNoRepeat(1, S{"absolute", "absolute", "absolute", "floating"}, {p[3], p[4], p[3], 1},
                                 std::move(sym));
        if (out.size() == 4) out[3]->scope.T[1] -= res->th(16) * scope.reverse;
        double arw = res->th(18) * res->th(15);
        if (out.size() >= 4) {
            out[0]->scope.S[0] = std::max(out[0]->scope.S[0] - arw, 0.0);
            out[0]->scope.S[2] += arw;
            out[0]->computeTopDividingLevel();
            out[2]->scope.S[0] = std::max(out[2]->scope.S[0] - arw, 0.0);
            out[2]->scope.S[2] += arw;
            out[2]->scope.T[0] += arw;
            out[2]->computeTopDividingLevel();
        }
        require(out.size() >= 2, "ArcTileHRule: arc was not produced");  // MATLAB: index error
        Rule& arc = *out[1];
        arc.scope.S[0] += 2 * arw;
        arc.scope.S[2] += arw;
        arc.scope.T[0] -= arw;
        arc.computeTopDividingLevel();
        push(out);
    }
};

struct FloorRule : RuleT<FloorRule, Kind::Floor> {
    double zWinUpper;
    FloorRule(Resource* r, const Scope& s, double z) : RuleT(r, s), zWinUpper(z) {}
    void produce() override {
        double xWallOuter = res->th(12), xWin = res->th(13), xArc = res->th(14), xWallArc = res->th(15);
        double xTl = xWin + xWallOuter;
        require(xTl > 0, "FloorRule: xTl");
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<TileHRule>(res, scope, zWinUpper, xWallArc, xArc));
        sym.push_back(std::make_unique<TileRule>(res, scope, xWin, zWinUpper));
        auto out = splitRepeat(1, S{"absolute", "absolute", "absolute"},
                               {0.5 * xWallOuter, xArc + 2 * xWallArc + xWallOuter, xTl}, std::move(sym), 3,
                               std::make_unique<BoxRule>(res, scope));
        double extru = res->th(16) * scope.reverse;
        require(!out.empty(), "FloorRule: empty split");
        out[0]->scope.T[1] -= extru;
        if (out.size() >= 3 && out.back()->isa(Kind::Box)) out.back()->scope.T[1] -= extru;
        push(out);
    }
};

struct GroundFloorRule : RuleT<GroundFloorRule, Kind::GroundFloor> {
    double p0, p1, p2;  // zWinArc, zArc, zWallBottom
    GroundFloorRule(Resource* r, const Scope& s, double a, double b, double c) : RuleT(r, s), p0(a), p1(b), p2(c) {}
    void produce() override {
        double xWallOuter = res->th(12), xWin = res->th(13), xArc = res->th(14), xWallArc = res->th(15);
        double xTl = xWin + xWallOuter;
        require(xTl > 0, "GroundFloorRule: xTl");
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<BoxRule>(res, scope));
        sym.push_back(std::make_unique<ArcTileHRule>(res, scope, std::array<double, 5>{p0, p1, p2, xWallArc, xArc}));
        sym.push_back(std::make_unique<TileRule>(res, scope, xWin, p0 + p1));
        auto out = splitRepeat(1, S{"absolute", "absolute", "absolute"},
                               {0.5 * xWallOuter, xArc + 2 * xWallArc + xWallOuter, xTl}, std::move(sym), 3,
                               std::make_unique<BoxRule>(res, scope));
        double extru = res->th(16) * scope.reverse;
        require(!out.empty(), "GroundFloorRule: empty split");
        out[0]->scope.T[1] -= extru;
        if (out.size() >= 3 && out.back()->isa(Kind::Box)) out.back()->scope.T[1] -= extru;
        push(out);
    }
};

struct FacadeRule : RuleT<FacadeRule, Kind::Facade> {
    FacadeRule(Resource* r, const Scope& s) : RuleT(r, s) {}
    void produce() override {
        double zWallBottom = res->th(7), zWinArc = res->th(8), zWallUpper = res->th(9), zWinUpper = res->th(10),
               zArc = res->th(11);
        double zGf = zWallBottom + zWinArc + zArc, zFl = zWinUpper + zWallUpper;
        require(zGf > 0, "FacadeRule: zGf");
        std::vector<RulePtr> sym;
        sym.push_back(std::make_unique<GroundFloorRule>(res, scope, zWinArc, zArc, zWallBottom));
        sym.push_back(std::make_unique<FloorRule>(res, scope, zWinUpper));
        auto out = splitRepeat(3, S{"absolute", "absolute"}, {zGf, zFl}, std::move(sym), 2,
                               std::make_unique<BoxRule>(res, scope));
        if (out.size() >= 2 && out.back()->isa(Kind::Box)) out.back()->scope.T[1] -= res->th(16) * scope.reverse;
        if (out.size() >= 2) {
            if (out[1]->isa(Kind::Box)) {
                double arw = res->th(18) * res->th(15);
                out[1]->scope.S[2] = std::max(out[1]->scope.S[2] - arw, 0.0);
                out[1]->scope.T[2] += arw;
                out[1]->computeTopDividingLevel();
            } else if (out[1]->isa(Kind::Floor)) {
                out[1]->scope.floorIndex = 1;
            } else {
                require(false, "FacadeRule: unexpected second symbol");
            }
        }
        push(out);
    }
};

struct BuildingRule : RuleT<BuildingRule, Kind::Building> {
    BuildingRule(Resource* r, const Scope& s) : RuleT(r, s) {}
    void produce() override {
        auto sc = comp({"front", "back"});
        sc[0].S[0] /= 2;
        sc[0].T[0] += sc[0].S[0];
        sc[1].S[0] /= 2;
        sc[1].T[0] += sc[1].S[0];
        sc[1].T[1] += scope.S[1];
        sc[1].reverse = -1;
        res->nodes.push_back(std::make_unique<FacadeRule>(res, sc[0]));
        res->nodes.push_back(std::make_unique<FacadeRule>(res, sc[1]));
    }
};

struct StartRule : RuleT<StartRule, Kind::Start> {
    StartRule(Resource* r, const Scope& s) : RuleT(r, s) {
        require(r->theta.size() == 18, "building StartRule: theta size");
    }
    void produce() override {
        Scope sc = scope;
        sc.r({0, 0, res->th(1)}).t({res->th(2), res->th(3), res->th(4)}).s({res->th(5), 0, res->th(6)});
        res->nodes.push_back(std::make_unique<BuildingRule>(res, sc));
    }
};

struct Grammar : pmf::Grammar {
    std::string name() const override { return "building"; }
    Prior prior() const override {
        Prior p;
        p.add("rZ", 23.3797, 0, 45);
        p.add("tX", 7.3966, 4, 10);
        p.add("tY", 2.1192, 0, 5);
        p.add("tZ", 1.8905, 0, 5);
        p.add("xBu", 21.6516, 15, 25);
        p.add("zBu", 12.3116, 10, 20);
        p.add("zWallBottom", 0.9618, 0.1, 2.0);
        p.add("zWinArc", 1.7156, 1.0, 3.0);
        p.add("zWallUpper", 2.1663, 1.0, 3.0);
        p.add("zWinUpper", 2.1663, 1.0, 3.0);
        p.add("zArc", 0.8213, 0.1, 2.0);
        p.add("xWallOuter", 1.7175, 0.5, 2.5);
        p.add("xWin", 1.4611, 1.0, 3.0);
        p.add("xArc", 3.2302, 2.0, 4.0);
        p.add("xWallArc", 0.8555, 0.1, 2.0);
        p.add("extru", 0.5, 0, 0.9);
        p.add("arcExtru", 0.2, 0, 0.5);
        p.add("arcRingWidth", 0.5, 0.01, 0.8);
        p.x0 = p.lb;  // StartRule.prior: x0 = lb
        return p;
    }
    RulePtr start(Resource* res, const Scope& sc) const override { return std::make_unique<StartRule>(res, sc); }
};

}  // namespace pmf::building
