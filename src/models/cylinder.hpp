// Port of models/cylinder/{StartRule,CylinderRule}.m
#pragma once
#include "pmf/rule.hpp"

namespace pmf::cylinder {

struct CylinderRule : RuleT<CylinderRule, Kind::Cylinder> {
    double x = 0, y = 0, z = 0, r = 1, s = 0, l = 2 * M_PI, h = 1, measure = 2 * M_PI;

    CylinderRule(Resource* res, const Scope& sc) : RuleT(res, sc) {
        isTerminal = true;
        CylinderRule::computeTopDividingLevel();
        setParameters(res->theta);
    }

    void setParameters(const std::vector<double>& p) {
        require(p.size() == 7, "cylinder: 7 parameters expected");
        x = p[0]; y = p[1]; z = p[2]; r = p[3]; s = p[4]; l = p[5]; h = p[6];
        measure = l * r * h;
        computeTopDividingLevel();
    }

    void computeTopDividingLevel() override {
        double l1 = std::log2(1 + (l * r) / res->resolution);
        double l2 = std::log2(1 + h / res->resolution);
        require(l1 >= 0 && l2 >= 0, "cylinder: negative level");
        topLevel = {int(std::floor(l1)), int(std::floor(l2))};
    }

    void render() override {
        auto level = computeDividingLevel();
        auto ai = midpoints(level[0]);
        auto zi = midpoints(level[1]);
        const Vec3& c = res->translation;
        for (double fz : zi) {
            double pz = z + h * fz + c[2];
            for (double fa : ai) {
                double ang = s + l * fa;
                res->cloud.push_back({x + r * std::cos(ang) + c[0], y + r * std::sin(ang) + c[1], pz});
            }
        }
        res->measure += measure;
    }
};

struct StartRule : RuleT<StartRule, Kind::Start> {
    StartRule(Resource* res, const Scope& sc) : RuleT(res, sc) {
        isTerminal = false;
        require(res->theta.size() == 7, "cylinder StartRule: theta size");
    }
    void produce() override { res->nodes.push_back(std::make_unique<CylinderRule>(res, scope)); }
};

struct Grammar : pmf::Grammar {
    std::string name() const override { return "cylinder"; }
    Prior prior() const override {
        const double maxShift = 30, maxRadius = 10, maxHeight = 20;
        Prior p;
        p.add("locationX", 0, -maxShift, maxShift);
        p.add("locationY", 0, -maxShift, maxShift);
        p.add("locationZ", 0, -maxShift, maxShift);
        p.add("radius", 5, 0.01, maxRadius);
        p.add("start", 0.5 * M_PI, 0, 2 * M_PI);
        p.add("length", 1.5 * M_PI, 0.01, 2 * M_PI);
        p.add("height", 10, 0.2, maxHeight);
        return p;
    }
    RulePtr start(Resource* res, const Scope& sc) const override { return std::make_unique<StartRule>(res, sc); }
};

}  // namespace pmf::cylinder
