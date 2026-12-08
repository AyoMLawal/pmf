// Ports of modeler/@CGARule/{render,splitNoRepeat,splitRepeat,comp}.m and the
// static helpers of CGARule.m.
#include "pmf/rule.hpp"

namespace pmf {

void Rule::transform(Cloud& pts, const Vec3& r, Vec3 t) {
    // CGARule.get3DTransformationMatrix (kept branch-for-branch, including the
    // quadrant logic around atan) followed by pctransform with affine3d's
    // row-vector convention: p' = [p 1] * T.
    double x = t[0], y = t[1], b;
    if (x == 0 && y == 0) {
        b = 0;
    } else if (x >= 0 && y >= 0) {
        b = std::atan(y / x);
    } else if (x <= 0 && y >= 0) {
        b = M_PI + std::atan(y / x);
    } else if (x <= 0 && y <= 0) {
        b = M_PI + std::atan(y / x);
    } else if (x >= 0 && y <= 0) {
        b = 2 * M_PI + std::atan(y / x);
    } else {
        throw ModelError("transform: NaN translation");
    }
    double a = M_PI * r[2] / 180.0 + b;
    double c = std::sqrt(x * x + y * y);
    t[0] = c * std::cos(a);
    t[1] = c * std::sin(a);
    // rotz(-r3)
    const double cz = cosd(-r[2]), sz = sind(-r[2]);
    const double M[3][3] = {{cz, -sz, 0}, {sz, cz, 0}, {0, 0, 1}};
    for (auto& p : pts) {
        Vec3 q;
        for (int j = 0; j < 3; ++j) q[j] = p[0] * M[0][j] + p[1] * M[1][j] + p[2] * M[2][j] + t[j];
        p = q;
    }
}

Cloud Rule::getVertexes(int A, int B, const Vec3& S) {
    Cloud v(4, Vec3{0, 0, 0});
    v[1][B - 1] = S[B - 1];
    v[2][A - 1] = S[A - 1];
    v[2][B - 1] = S[B - 1];
    v[3][A - 1] = S[A - 1];
    return v;
}

void Rule::render() {
    // CGARule/render.m. Axis 1 (y): the scope is sampled in its x-z plane.
    std::array<int, 2> level = computeDividingLevel();
    std::vector<double> xi = midpoints(level[0]);
    std::vector<double> zi = midpoints(level[1]);
    Cloud pts;
    pts.reserve(xi.size() * zi.size());
    for (double fz : zi)
        for (double fx : xi) pts.push_back({scope.S[0] * fx, 0.0, scope.S[2] * fz});
    transform(pts, scope.R, scope.T);
    res->cloud.insert(res->cloud.end(), pts.begin(), pts.end());
    res->measure += scope.S[0] * scope.S[2];

    if (res->collectMesh) {
        Cloud v = getVertexes(3, 1, scope.S);
        transform(v, scope.R, scope.T);
        std::vector<int> f;
        for (auto& p : v) { f.push_back(int(res->mesh.vertices.size())); res->mesh.vertices.push_back(p); }
        res->mesh.faces.push_back(f);
        res->mesh.colors.push_back(scope.c);
    }
}

std::vector<RulePtr> Rule::splitNoRepeat(int axis, const std::vector<std::string>& prefixes,
                                         const std::vector<double>& sizes, std::vector<RulePtr> symbols) {
    require(prefixes.size() == sizes.size(), "splitNoRepeat: size mismatch");
    const int a = axis - 1;
    const double length = scope.S[a];
    std::vector<double> abs(sizes.size(), 0.0);
    double theRest = length, floatingSum = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (prefixes[i] == "absolute") {
            double backup = theRest;
            theRest -= sizes[i];
            if (theRest > 0) abs[i] = sizes[i];
            else { abs[i] = backup; theRest = 0; }
        } else if (prefixes[i] == "relative") {
            double backup = theRest, s = length * sizes[i];
            theRest -= s;
            if (theRest > 0) abs[i] = s;
            else { abs[i] = backup; theRest = 0; }
        } else {
            floatingSum += sizes[i];
        }
    }
    for (size_t i = 0; i < sizes.size(); ++i)
        if (prefixes[i] == "floating") {
            require(floatingSum > 0, "splitNoRepeat: floatingSum");
            abs[i] = theRest * sizes[i] / floatingSum;
        }
    double translate = 0;
    std::vector<RulePtr> out;
    for (size_t i = 0; i < sizes.size(); ++i) {
        RulePtr sym = std::move(symbols[i]);
        Scope sc = sym->scope;
        sc.T[a] += translate;
        if (translate + abs[i] > scope.S[a]) {
            sc.S[a] = scope.S[a] - translate;
            sym->scope = sc;
            sym->computeTopDividingLevel();
            out.push_back(std::move(sym));
            break;
        }
        sc.S[a] = abs[i];
        sym->scope = sc;
        sym->computeTopDividingLevel();
        out.push_back(std::move(sym));
        translate += abs[i];
    }
    return out;
}

std::vector<RulePtr> Rule::splitRepeat(int axis, const std::vector<std::string>& prefixes,
                                       const std::vector<double>& sizes, std::vector<RulePtr> symbols,
                                       int repIndex, RulePtr box) {
    require(prefixes.size() == sizes.size(), "splitRepeat: size mismatch");
    const int a = axis - 1;
    const int rep = repIndex - 1;
    const double length = scope.S[a];
    std::vector<double> abs(sizes.size(), 0.0);
    double theRest = length;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (int(i) == rep) continue;
        if (prefixes[i] == "absolute") {
            double backup = theRest;
            theRest -= sizes[i];
            if (theRest > 0) abs[i] = sizes[i];
            else { abs[i] = backup; theRest = 0; }
        } else if (prefixes[i] == "relative") {
            double backup = theRest, s = length * sizes[i];
            theRest -= s;
            if (theRest > 0) abs[i] = s;
            else { abs[i] = backup; theRest = 0; }
        } else {
            require(false, "splitRepeat: floating prefix");
        }
    }
    if (prefixes[rep] == "absolute") abs[rep] = sizes[rep];
    else if (prefixes[rep] == "relative") abs[rep] = length * sizes[rep];
    else require(false, "splitRepeat: repeated prefix");
    require(abs[rep] > 0, "splitRepeat: zero repeat size");

    double translate = 0;
    std::vector<RulePtr> out;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (int(i) == rep) {
            long n = long(std::floor(theRest / abs[i]));
            for (long j = 0; j < n; ++j) {
                RulePtr r = symbols[i]->clone();
                r->scope.T[a] += translate;
                r->scope.S[a] = abs[i];
                r->computeTopDividingLevel();
                out.push_back(std::move(r));
                translate += abs[i];
            }
            double boxSize = matlabMod(theRest, abs[i]);
            if (boxSize > 0) {
                box->scope.T[a] += translate;
                box->scope.S[a] = boxSize;
                box->computeTopDividingLevel();
                out.push_back(std::move(box));
                translate += boxSize;
            }
        } else {
            RulePtr& r = symbols[i];
            r->scope.T[a] += translate;
            r->scope.S[a] = abs[i];
            r->computeTopDividingLevel();
            out.push_back(std::move(r));
            translate += abs[i];
        }
    }
    return out;
}

std::vector<Scope> Rule::comp(const std::vector<std::string>& faces) const {
    std::vector<Scope> out;
    for (auto& f : faces) {
        Scope s = scope;
        if (f == "front") {
            s.S[1] = 0;
        } else if (f == "back") {
            s.R[2] = scope.R[2] + 180;
            s.S[1] = 0;
            s.T[0] = -scope.T[0] - scope.S[0];
            s.T[1] = -scope.T[1] - scope.S[1];
        } else {
            require(false, "comp: unsupported face");
        }
        out.push_back(s);
    }
    return out;
}

}  // namespace pmf
