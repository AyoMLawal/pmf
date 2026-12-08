// Shape-grammar core: ports of modeler/Rule.m, Resource.m, ShapeScope.m and
// modeler/@CGARule/*.m.
#pragma once

#include <deque>
#include <memory>

#include "pmf/common.hpp"
#include "pmf/ply.hpp"

namespace pmf {

struct Rule;
using RulePtr = std::unique_ptr<Rule>;

// ShapeScope.m (value type: copied whenever a rule is created from a scope).
struct Scope {
    Vec3 R{0, 0, 0};  // rotation, degrees
    Vec3 T{0, 0, 0};  // translation
    Vec3 S{1, 1, 1};  // size
    int reverse = 1;
    int floorIndex = -1;
    Vec3 c{1, 0, 0};  // colour
    int derivationLevel = -1;

    Scope& r(const Vec3& a) { for (int i = 0; i < 3; ++i) R[i] = matlabMod(R[i] + a[i], 360.0); return *this; }
    Scope& t(const Vec3& s) { for (int i = 0; i < 3; ++i) T[i] += s[i]; return *this; }
    Scope& s(const Vec3& z) { S = z; return *this; }
};

// Resource.m: the shared (MATLAB handle) state of a derivation.
struct Resource {
    Cloud cloud;                 // mCloud: rendered model points
    double resolution = 0.1;     // mResolution
    bool topSamplingLevelAllReached = true;
    int currSamplingLevel = -1;
    Vec3 translation{0, 0, 0};   // mTranslation
    std::vector<double> theta;   // mTheta (0-based storage)
    std::deque<RulePtr> nodes;   // mNodes
    std::vector<RulePtr> terminals;
    double measure = 0;
    bool collectMesh = false;    // render faces only when visualising
    Mesh mesh;                   // vertexes / faces / colors

    // MATLAB-style 1-based access: th(16) == mTheta(16)
    double th(int i) const {
        require(i >= 1 && size_t(i) <= theta.size(), "theta index out of range");
        return theta[i - 1];
    }
    void clear() {
        mesh = Mesh{};
        measure = 0;
        cloud.clear();
    }
};

enum class Kind { Start, Cylinder, Building, Facade, GroundFloor, Floor, Tile, TileH, ArcTileH, ArcTile,
                  WallWindowWall, Window, Box, Arc, Other };

// Rule.m + CGARule.m
struct Rule {
    std::array<int, 2> topLevel{0, 0};
    Resource* res = nullptr;
    bool isTerminal = false;
    bool topSamplingLevelAllReached = true;
    Scope scope;

    Rule(Resource* r, const Scope& sc) : res(r), scope(sc) {
        scope.derivationLevel += 1;
        Rule::computeTopDividingLevel();  // CGARule constructor
    }
    virtual ~Rule() = default;
    virtual RulePtr clone() const = 0;
    virtual Kind kind() const = 0;
    bool isa(Kind k) const { return kind() == k; }

    virtual void produce() { require(false, "produce() on terminal"); }

    // CGARule.computeTopDividingLevel
    virtual void computeTopDividingLevel() {
        double l1 = std::log2(1 + scope.S[0] / res->resolution);
        double l3 = std::log2(1 + scope.S[2] / res->resolution);
        require(l1 >= 0 && l3 >= 0, "negative dividing level");
        topLevel = {int(std::floor(l1)), int(std::floor(l3))};
    }

    // Rule.computeDividingLevel
    std::array<int, 2> computeDividingLevel() {
        std::array<int, 2> level = topLevel;
        int sug = res->currSamplingLevel;
        if (sug < 0 || (sug >= topLevel[0] && sug >= topLevel[1])) {
            topSamplingLevelAllReached = true;
        } else {
            for (int i = 0; i < 2; ++i)
                if (sug < topLevel[i]) level[i] = sug;
            topSamplingLevelAllReached = false;
        }
        return level;
    }

    // CGARule/render.m: sample the x-z rectangle of the scope.
    virtual void render();

    // --- static helpers from CGARule.m ---
    // get3DTransformationMatrix + pctransform, applied in place.
    static void transform(Cloud& pts, const Vec3& r, Vec3 t);
    static Cloud getVertexes(int A, int B, const Vec3& S);  // A,B are 1-based axes

    // splitNoRepeat.m / splitRepeat.m / comp.m
    std::vector<RulePtr> splitNoRepeat(int axis, const std::vector<std::string>& prefixes,
                                       const std::vector<double>& sizes, std::vector<RulePtr> symbols);
    std::vector<RulePtr> splitRepeat(int axis, const std::vector<std::string>& prefixes,
                                     const std::vector<double>& sizes, std::vector<RulePtr> symbols,
                                     int repetitousIndex, RulePtr boxSymbol);
    std::vector<Scope> comp(const std::vector<std::string>& faces) const;

    void push(std::vector<RulePtr>& v) {
        for (auto& r : v) res->nodes.push_back(std::move(r));
    }
};

// CRTP helper giving clone() and kind() to concrete rules.
template <class D, Kind K>
struct RuleT : Rule {
    using Rule::Rule;
    RulePtr clone() const override { return std::make_unique<D>(static_cast<const D&>(*this)); }
    Kind kind() const override { return K; }
};

// Prior of a grammar (StartRule.prior in MATLAB).
struct Prior {
    std::vector<double> x0, lb, ub;
    std::vector<std::string> names;
    void add(const std::string& n, double x, double l, double u) {
        names.push_back(n); x0.push_back(x); lb.push_back(l); ub.push_back(u);
    }
};

// A procedural model: its start rule and its prior.
struct Grammar {
    virtual ~Grammar() = default;
    virtual std::string name() const = 0;
    virtual Prior prior() const = 0;
    virtual RulePtr start(Resource* res, const Scope& sc) const = 0;
};

}  // namespace pmf
