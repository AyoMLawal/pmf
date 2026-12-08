#include "pmf/bpl/motor.hpp"

#include <algorithm>
#include <numeric>

namespace pmf::bpl {

// ---------------- Stroke / MotorProgram ----------------
void Stroke::motor(std::vector<Traj>& traj, Shapes* spline) const {
    traj.clear();
    if (shapes_token.empty() || invscales_token.empty() || !hasPos) {
        if (spline) *spline = Shapes();
        return;
    }
    const int n = shapes_token.nsub, ncpt = shapes_token.ncpt;
    require(int(invscales_token.size()) >= n, "stroke: invscales size");
    Shapes vs = shapes_token;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < ncpt; ++k) vs.at(k, j, i) *= invscales_token[i];
    traj.resize(n);
    for (int i = 0; i < n; ++i) traj[i] = getStkFromBspline(vs.cpts(i));
    for (int i = 0; i < n; ++i) {
        Vec2 offset = (i == 0) ? Vec2{traj[0][0][0] - pos_token[0], traj[0][0][1] - pos_token[1]}
                               : Vec2{traj[i][0][0] - traj[i - 1].back()[0], traj[i][0][1] - traj[i - 1].back()[1]};
        for (auto& p : traj[i]) { p[0] -= offset[0]; p[1] -= offset[1]; }
        double ang = i < int(angles_token.size()) ? angles_token[i] : 0.0;
        auto R = rotate2D(ang, traj[i][0]);
        for (auto& p : traj[i]) p = applyRot(R, p);
        for (int k = 0; k < ncpt; ++k) {
            Vec2 c = applyRot(R, {vs.at(k, 0, i), vs.at(k, 1, i)});
            vs.at(k, 0, i) = c[0] - offset[0];
            vs.at(k, 1, i) = c[1] - offset[1];
        }
    }
    if (spline) *spline = vs;
}

bool MotorProgram::hasRelations(const std::vector<int>& list) const {
    int present = 0;
    for (int s : list) present += S[s].R.has_value();
    if (present != 0 && present != int(list.size())) throw ModelError("all relations should be present or not");
    return present == int(list.size()) && !list.empty();
}
bool MotorProgram::hasRelations() const {
    std::vector<int> l(ns());
    std::iota(l.begin(), l.end(), 0);
    return hasRelations(l);
}

std::vector<Traj> MotorProgram::flatWarped() const {
    std::vector<Traj> flat;
    for (const auto& s : S) {
        std::vector<Traj> m;
        s.motor(m);
        for (auto& t : m) {
            if (A.size() == 4)
                for (auto& p : t) { p[0] = p[0] * A[0] + A[2]; p[1] = p[1] * A[1] + A[3]; }
            else require(A.empty(), "invalid affine warp");
            flat.push_back(std::move(t));
        }
    }
    return flat;
}

DImg MotorProgram::pimg(bool* off) const { return renderImage(flatWarped(), epsilon, blur_sigma, parameters, off); }

// ---------------- render_image.m ----------------
static DImg filterSame(const DImg& in, const std::vector<double>& H, int hs) {
    // imfilter(...,'conv') with zero padding; H is symmetric so conv == corr
    const int h = hs / 2;
    DImg out(in.rows, in.cols, 0.0);
    struct Tap { int dr, dc; double w; };
    std::vector<Tap> taps;
    for (int b = 0; b < hs; ++b)
        for (int a = 0; a < hs; ++a)
            if (H[b * hs + a] != 0) taps.push_back({a - h, b - h, H[b * hs + a]});
    for (int c = 0; c < in.cols; ++c)
        for (int r = 0; r < in.rows; ++r) {
            double s = 0;
            for (const Tap& t : taps) {
                int rr = r - t.dr, cc = c - t.dc;  // convolution flips the kernel
                if (rr < 0 || cc < 0 || rr >= in.rows || cc >= in.cols) continue;
                s += t.w * in(rr, cc);
            }
            out(r, c) = s;
        }
    return out;
}

static const std::vector<double>& gaussKernel(double sigma) {
    static thread_local double lastSigma = -1;
    static thread_local std::vector<double> h;
    if (sigma == lastSigma) return h;
    const int n = 11, half = 5;
    h.assign(n * n, 0);
    double mx = 0;
    for (int b = 0; b < n; ++b)
        for (int a = 0; a < n; ++a) {
            double x = a - half, y = b - half;
            h[b * n + a] = std::exp(-(x * x + y * y) / (2 * sigma * sigma));
            mx = std::max(mx, h[b * n + a]);
        }
    double s = 0;
    for (auto& v : h) { if (v < 2.220446049250313e-16 * mx) v = 0; s += v; }
    if (s != 0) for (auto& v : h) v /= s;
    lastSigma = sigma;
    return h;
}

DImg renderImage(const std::vector<Traj>& cellTraj, double epsilon, double blurSigma, const Params& PM, bool* off) {
    const int R = PM.imsize[0], C = PM.imsize[1];
    DImg tmpl(R, C, 0.0);
    bool inkOff = false;
    if (!cellTraj.empty() && !cellTraj[0].empty()) {
        double rotAngle = PM.hasMAngle ? PM.mAngle : 0;
        // space_motor_to_img: [-y x] + 1
        auto toImg = [](const Vec2& p) { return Vec2{-p[1] + 1, p[0] + 1}; };
        Vec2 pivot = toImg(cellTraj[0][0]);
        auto rot = rotate2D(rotAngle, pivot);
        for (const Traj& t : cellTraj) {
            Traj myt;
            myt.reserve(t.size());
            for (const auto& p : t) {
                Vec2 q = applyRot(rot, toImg(p));
                bool out = std::floor(q[0]) < 1 || std::ceil(q[0]) > R || std::floor(q[1]) < 1 || std::ceil(q[1]) > C;
                if (out) { inkOff = true; continue; }
                myt.push_back(q);
            }
            if (myt.empty()) continue;
            const double ink = PM.ink_pp, maxd = PM.ink_max_dist;
            std::vector<double> myink;
            if (myt.size() == 1) {
                myink = {ink};
            } else {
                std::vector<double> dist(myt.size() - 1);
                for (size_t i = 1; i < myt.size(); ++i)
                    dist[i - 1] = std::min(std::hypot(myt[i][0] - myt[i - 1][0], myt[i][1] - myt[i - 1][1]), maxd);
                dist.insert(dist.begin(), dist[0]);
                myink.resize(dist.size());
                for (size_t i = 0; i < dist.size(); ++i) myink[i] = ink * dist[i] / maxd;
            }
            double sumink = std::accumulate(myink.begin(), myink.end(), 0.0);
            if (aeq(sumink, 0)) {
                for (auto& v : myink) v = ink / double(myink.size());
            } else if (sumink < ink) {
                for (auto& v : myink) v *= ink / sumink;
            }
            if (std::accumulate(myink.begin(), myink.end(), 0.0) <= ink - 1e-4) continue;
            bool hasNaN = false;  // seqadd skips a sub-stroke with any NaN index
            for (const auto& q : myt) hasNaN = hasNaN || std::isnan(q[0]) || std::isnan(q[1]);
            if (hasNaN) continue;
            for (size_t i = 0; i < myt.size(); ++i) {
                double x = myt[i][0], y = myt[i][1];
                int xf = int(std::floor(x)), yf = int(std::floor(y)), xc = int(std::ceil(x)), yc = int(std::ceil(y));
                double xcr = x - xf, ycr = y - yf, xfr = 1 - xcr, yfr = 1 - ycr;
                double w = myink[i];
                tmpl(xf - 1, yf - 1) += w * xfr * yfr;
                tmpl(xc - 1, yf - 1) += w * xcr * yfr;
                tmpl(xf - 1, yc - 1) += w * xfr * ycr;
                tmpl(xc - 1, yc - 1) += w * xcr * ycr;
            }
        }
    }
    const double a = PM.ink_a, b = PM.ink_b;
    std::vector<double> Hb = {a / 12, a / 6, a / 12, a / 6, 1 - a, a / 6, a / 12, a / 6, a / 12};
    for (auto& v : Hb) v *= b;
    DImg widen = tmpl;
    for (int i = 1; double(i) <= PM.ink_ncon; ++i) widen = filterSame(widen, Hb, 3);  // for i=1:ink_ncon
    for (auto& v : widen.d) v = std::min(v, 1.0);
    DImg pblur = widen;
    if (blurSigma > 0) {
        const auto& Hg = gaussKernel(blurSigma);
        pblur = filterSame(pblur, Hg, 11);
        pblur = filterSame(pblur, Hg, 11);
    }
    for (auto& v : pblur.d) {
        v = std::clamp(v, 0.0, 1.0);
        v = (1 - epsilon) * v + epsilon * (1 - v);
    }
    if (off) *off = inkOff;
    return pblur;
}

// ---------------- CPD.m ----------------
namespace cpd {

double scoreNumber(const Library& L, int ns) {
    if (ns > int(L.pkappa.size())) return -kInf;
    return std::log(L.pkappa[ns - 1]);
}

double scoreSequence(const Library& L, int ns, const std::vector<int>& ids) {
    const int nsub = int(ids.size());
    require(nsub > 0, "score_sequence: empty ids");
    for (int id : ids) require(id >= 1 && id <= L.N, "score_sequence: id out of range");
    double lp;
    if (ns < 0) lp = 0;
    else if (ns > L.pmat_nsub.rows || nsub > L.pmat_nsub.cols) lp = -kInf;
    else lp = std::log(L.pmat_nsub(ns - 1, nsub - 1));
    double s = L.logStart[ids[0] - 1];
    for (int i = 1; i < nsub; ++i) s += L.logT(ids[i - 1] - 1, ids[i] - 1);
    double ll = lp + s;
    require(!std::isnan(ll), "score_sequence: NaN");
    return ll;
}

static double shapeHelper(const Library& L, const Shapes& st, int b, int id, double regcov) {
    double ll = 0;
    const int dim = 2 * st.ncpt;
    for (int d = 0; d < dim; ++d) {
        double sd = L.vsd(id - 1, d);
        if (regcov > 0) sd = std::sqrt(sd * sd + regcov);
        ll += normLogPdf(st.at(d % st.ncpt, d / st.ncpt, b), L.mu(id - 1, d), sd);
    }
    return ll;
}

std::vector<double> scoreShapeType(const Library& L, const Shapes& st, const std::vector<int>& ids) {
    require(int(ids.size()) == st.nsub, "score_shape_type: size");
    std::vector<double> ll(ids.size());
    for (size_t b = 0; b < ids.size(); ++b) ll[b] = shapeHelper(L, st, int(b), ids[b], 0);
    return ll;
}

std::vector<double> scoreShapeMarginalize(const Library& L, const Shapes& st, const std::vector<int>& ids) {
    require(int(ids.size()) == st.nsub, "score_shape_marginalize: size");
    std::vector<double> ll(ids.size());
    for (size_t b = 0; b < ids.size(); ++b) ll[b] = shapeHelper(L, st, int(b), ids[b], L.sigma_shape * L.sigma_shape);
    return ll;
}

std::vector<double> scoreShapeAllIds(const Library& L, const std::vector<Vec2>& cpts, bool marginalize) {
    const int ncpt = int(cpts.size()), dim = 2 * ncpt;
    const double reg = marginalize ? L.sigma_shape * L.sigma_shape : 0;
    std::vector<double> x(dim);
    for (int d = 0; d < dim; ++d) x[d] = cpts[d % ncpt][d / ncpt];
    std::vector<double> ll(L.N, 0.0);
    for (int id = 0; id < L.N; ++id) {
        double s = 0;
        for (int d = 0; d < dim; ++d) {
            double sd = L.vsd(id, d);
            if (marginalize) sd = std::sqrt(sd * sd + reg);
            s += normLogPdf(x[d], L.mu(id, d), sd);
        }
        ll[id] = s;
    }
    return ll;
}

std::vector<double> scoreInvscaleType(const Library& L, const std::vector<double>& x, const std::vector<int>& ids) {
    require(x.size() == ids.size(), "score_invscale_type: size");
    std::vector<double> ll(x.size());
    for (size_t i = 0; i < x.size(); ++i) ll[i] = gampdfLog(x[i], L.theta(ids[i] - 1, 0), L.theta(ids[i] - 1, 1));
    return ll;
}

std::vector<double> scoreInvscaleAllIds(const Library& L, double x) {
    std::vector<double> ll(L.N);
    for (int id = 0; id < L.N; ++id) ll[id] = gampdfLog(x, L.theta(id, 0), L.theta(id, 1));
    return ll;
}

std::vector<double> scoreInvscaleToken(const Library& L, const std::vector<double>& tok, const std::vector<double>& typ) {
    std::vector<double> ll(tok.size());
    for (size_t i = 0; i < tok.size(); ++i) {
        double v = normLogPdf(tok[i], typ[i], L.sigma_invscale);
        if (tok[i] <= 0) v = -kInf;
        double pAbove = 1 - normcdf(0, typ[i], L.sigma_invscale);
        ll[i] = v - std::log(pAbove);
    }
    return ll;
}

double scoreShapeToken(const Library& L, const Shapes& tok, const Shapes& typ) {
    require(tok.d.size() == typ.d.size(), "score_shape_token: size");
    double s = 0;
    for (size_t i = 0; i < tok.d.size(); ++i) s += normLogPdf(tok.d[i], typ.d[i], L.sigma_shape);
    return s;
}

double scoreRelationType(const Library& L, const Relation& R) {
    const int strokeNum = R.nprev + 1;
    double ll = strokeNum > 1 ? std::log(L.rel_mixprob[int(R.type)]) : 0.0;
    switch (R.type) {
        case RType::Unihist: ll += L.spatialScore(R.gpos, strokeNum); break;
        case RType::Start:
        case RType::End: ll -= std::log(double(R.nprev)); break;
        case RType::Mid: {
            ll -= std::log(double(R.nprev));
            ll -= std::log(double(R.nsub));
            if (!std::isnan(R.eval_spot_type)) {
                double lb, ub;
                bsplineGenS(L.ncpt, 1, &lb, &ub);
                ll -= std::log(ub - lb);
                if (R.eval_spot_type < lb || R.eval_spot_type > ub) ll = -kInf;
            }
            break;
        }
    }
    return ll;
}

double scoreRelationToken(const Library& L, double tok, double typ) {
    double lb, ub;
    bsplineGenS(L.ncpt, 1, &lb, &ub);
    if (tok < lb || tok > ub) return -kInf;
    double ll = normLogPdf(tok, typ, L.sigma_attach);
    double pWithin = normcdf(ub, typ, L.sigma_attach) - normcdf(lb, typ, L.sigma_attach);
    return ll - std::log(pWithin);
}

double scoreRelationTokenApproxMarginalize(const Library& L, double tok) {
    double lb, ub;
    bsplineGenS(L.ncpt, 1, &lb, &ub);
    if (tok < lb || tok > ub) return -kInf;
    return L.scoreEvalMarg(tok);
}

Vec2 getAttachPoint(const Relation& R, const std::vector<Stroke>& prev) {
    switch (R.type) {
        case RType::Unihist: return R.gpos;
        case RType::Start: return prev.at(R.attach_spot - 1).motor().at(0).at(0);
        case RType::End: return prev.at(R.attach_spot - 1).motor().back().back();
        case RType::Mid: {
            std::vector<Traj> t;
            Shapes sp;
            prev.at(R.attach_spot - 1).motor(t, &sp);
            return bsplineEval({R.eval_spot_token}, sp.cpts(R.subid_spot - 1))[0];
        }
    }
    return {kNaN, kNaN};
}

double scorePosition(const Library& L, const Vec2& pos, const Relation& R, const std::vector<Stroke>& prev) {
    Vec2 base = getAttachPoint(R, prev);
    return normLogPdf(pos[0], base[0], L.sigma_x) + normLogPdf(pos[1], base[1], L.sigma_y);
}

double scoreImageBlur(double blur, const Params& PM) {
    if (blur > PM.max_blur_sigma || blur < PM.min_blur_sigma) return -kInf;
    return -std::log(PM.max_blur_sigma - PM.min_blur_sigma);
}

double scoreImageNoise(double eps, const Params& PM) {
    if (eps > PM.max_epsilon || eps < PM.min_epsilon) return -kInf;
    return -std::log(PM.max_epsilon - PM.min_epsilon);
}

double scoreAffine(const Library& L, const std::vector<double>& Ain) {
    std::vector<double> A = Ain.empty() ? std::vector<double>{1, 1, 0, 0} : Ain;
    require(A.size() == 4, "score_affine: A");
    if (A[0] <= 0 || A[1] <= 0) return -kInf;
    // mvnormpdfln(A(1:2), mu, [], Sigma): S = chol(Sigma), dx = S' \ dx
    double s11 = std::sqrt(L.Sigma_scale(0, 0));
    double s12 = L.Sigma_scale(0, 1) / s11;
    double s22 = std::sqrt(L.Sigma_scale(1, 1) - s12 * s12);
    double d0 = A[0] - L.mu_scale[0], d1 = A[1] - L.mu_scale[1];
    double z0 = d0 / s11, z1 = (d1 - s12 * z0) / s22;
    double ll = (-(std::log(s11) + std::log(s22)) - kLog2Pi) - 0.5 * (z0 * z0 + z1 * z1);
    ll += normLogPdf(A[2], L.mu_xtranslate, L.sigma_xtranslate);
    ll += normLogPdf(A[3], L.mu_ytranslate, L.sigma_ytranslate);
    return ll;
}

double scoreImage(const BImg& I, const DImg& p) {
    require(!I.d.empty(), "score_image: empty image");
    double on = 0, off = 0;
    for (size_t i = 0; i < I.d.size(); ++i) {
        if (I.d[i]) on += std::log(p.d[i]);
        else off += std::log(1 - p.d[i]);
    }
    return on + off;
}

}  // namespace cpd

// ---------------- scoreMP.m ----------------
double scoreMP(const MotorProgram& M, const Library& L, const ScoreOpts& o) {
    std::vector<int> list = o.strokes;
    if (list.empty()) { list.resize(M.ns()); std::iota(list.begin(), list.end(), 0); }
    if (o.token || o.type) require(M.hasRelations(list), "scoreMP: relations missing");
    double total = 0;
    if (o.type) total += cpd::scoreNumber(L, M.ns());
    for (int i : list) {
        const Stroke& S = M.S[i];
        const Relation& R = *S.R;
        if (o.type) {
            total += cpd::scoreSequence(L, M.ns(), S.ids);
            for (double v : cpd::scoreInvscaleType(L, S.invscales_type, S.ids)) total += v;
            total += cpd::scoreRelationType(L, R);
            if (!S.shapes_type.empty())
                for (double v : cpd::scoreShapeType(L, S.shapes_type, S.ids)) total += v;
        }
        if (o.token) {
            if (S.shapes_type.empty())
                for (double v : cpd::scoreShapeMarginalize(L, S.shapes_token, S.ids)) total += v;
            else total += cpd::scoreShapeToken(L, S.shapes_token, S.shapes_type);
            for (double v : cpd::scoreInvscaleToken(L, S.invscales_token, S.invscales_type)) total += v;
            std::vector<Stroke> prev(M.S.begin(), M.S.begin() + i);
            total += cpd::scorePosition(L, S.pos_token, R, prev);
            if (R.type == RType::Mid) {
                total += std::isnan(R.eval_spot_type) ? cpd::scoreRelationTokenApproxMarginalize(L, R.eval_spot_token)
                                                      : cpd::scoreRelationToken(L, R.eval_spot_token, R.eval_spot_type);
            }
        }
    }
    if (o.token) {
        total += cpd::scoreImageBlur(M.blur_sigma, M.parameters);
        total += cpd::scoreImageNoise(M.epsilon, M.parameters);
        total += cpd::scoreAffine(L, M.A);
    }
    if (o.image) total += cpd::scoreImage(M.I, M.pimg());
    require(!std::isnan(total), "scoreMP: NaN score");
    return total;
}

double scoreMPNoRel(const MotorProgram& M, const Library& L, const ScoreOpts& o) {
    std::vector<int> list = o.strokes;
    if (list.empty()) { list.resize(M.ns()); std::iota(list.begin(), list.end(), 0); }
    require(!M.hasRelations(list), "scoreMP_NoRel: relations already present");
    MotorProgram Q = M;
    argmaxRelations(L, Q, nullptr, list);
    return scoreMP(Q, L, o);
}

RelList enumAllRelations(const std::vector<Stroke>& prev, const Library& L) {
    RelList out;
    const int nprev = int(prev.size());
    Relation u;
    u.type = RType::Unihist;
    u.nprev = nprev;
    out.R.push_back(u);
    for (int p = 1; p <= nprev; ++p) {
        Relation s; s.type = RType::Start; s.nprev = nprev; s.attach_spot = p; out.R.push_back(s);
        Relation e; e.type = RType::End; e.nprev = nprev; e.attach_spot = p; out.R.push_back(e);
        const int nsub = prev[p - 1].nsub();
        for (int b = 1; b <= nsub; ++b) {
            Relation m;
            m.type = RType::Mid; m.nprev = nprev; m.attach_spot = p; m.nsub = nsub; m.subid_spot = b; m.ncpt = L.ncpt;
            out.R.push_back(m);
        }
    }
    out.scoreType.assign(out.R.size(), kNaN);
    for (size_t i = 1; i < out.R.size(); ++i) out.scoreType[i] = cpd::scoreRelationType(L, out.R[i]);
    return out;
}

std::vector<double> argmaxRelations(const Library& L, MotorProgram& M, const std::vector<RelList>* allR,
                                    std::vector<int> strokeNum) {
    if (strokeNum.empty()) { strokeNum.resize(M.ns()); std::iota(strokeNum.begin(), strokeNum.end(), 0); }
    const Params& PM = M.parameters;
    std::vector<double> ll(strokeNum.size());
    for (size_t indx = 0; indx < strokeNum.size(); ++indx) {
        const int s = strokeNum[indx];
        const Vec2 crit = M.S[s].pos_token;
        std::vector<Stroke> prev(M.S.begin(), M.S.begin() + s);
        RelList list = allR ? (*allR)[s] : enumAllRelations(prev, L);
        std::vector<double> scores(list.R.size());
        for (size_t i = 0; i < list.R.size(); ++i) {
            Relation& R = list.R[i];
            double llextra = 0;
            if (R.type == RType::Unihist) {
                Vec2 g = crit;
                if (g[0] < 0) g[0] = 0;
                if (g[0] > PM.imsize[0]) g[0] = PM.imsize[0];
                if (g[1] < -PM.imsize[1]) g[1] = -PM.imsize[1];
                if (g[1] > 0) g[1] = 0;
                R.gpos = g;
            } else if (R.type == RType::Mid) {
                // optimize_along_spline
                Traj sp = prev[R.attach_spot - 1].motor().at(R.subid_spot - 1);
                std::vector<double> seval = bsplineGenS(R.ncpt, int(sp.size()));
                require(seval.size() == sp.size(), "optimize_along_spline: size");
                int w = 0;
                double best = kInf;
                for (size_t k = 0; k < sp.size(); ++k) {
                    double d = 1. / (2 * L.sigma_x * L.sigma_x) * std::pow(crit[0] - sp[k][0], 2) +
                               1. / (2 * L.sigma_y * L.sigma_y) * std::pow(crit[1] - sp[k][1], 2);
                    if (d < best) { best = d; w = int(k); }
                }
                R.eval_spot_type = kNaN;
                R.eval_spot_token = seval[w];
                llextra = cpd::scoreRelationTokenApproxMarginalize(L, R.eval_spot_token);
            }
            double llprior = list.scoreType[i];
            if (std::isnan(llprior)) {
                llprior = cpd::scoreRelationType(L, R);
                require(R.type == RType::Unihist, "argmax_relations: missing prior");
            }
            double llfit = cpd::scorePosition(L, crit, R, prev);
            scores[i] = llprior + llfit + llextra;
        }
        int w = argmaxFirst(scores);
        ll[indx] = scores[w];
        M.S[s].R = list.R[w];
    }
    return ll;
}

std::vector<double> scoreAllSubid(const MotorProgram& M, int sid, int bid, const Library& L) {
    const Stroke& S = M.S[sid];
    std::vector<double> sc(L.N, 0.0);
    if (bid == 0) for (int c = 0; c < L.N; ++c) sc[c] += L.logStart[c];
    else { int p = S.ids[bid - 1] - 1; for (int c = 0; c < L.N; ++c) sc[c] += L.logT(p, c); }
    if (bid < S.nsub() - 1) { int nx = S.ids[bid + 1] - 1; for (int c = 0; c < L.N; ++c) sc[c] += L.logT(c, nx); }
    auto shape = S.shapes_type.empty() ? cpd::scoreShapeAllIds(L, S.shapes_token.cpts(bid), true)
                                       : cpd::scoreShapeAllIds(L, S.shapes_type.cpts(bid), false);
    auto scale = cpd::scoreInvscaleAllIds(L, S.invscales_type[bid]);
    for (int c = 0; c < L.N; ++c) sc[c] += scale[c] + shape[c];
    return sc;
}

void optimizeThisSubid(MotorProgram& M, int sid, const Library& L) {
    int iter = 1;
    const int nsub = M.S[sid].nsub();
    std::vector<bool> change(nsub, true);
    auto any = [&] { return std::find(change.begin(), change.end(), true) != change.end(); };
    while (any() && iter < 10) {
        for (int bid = 0; bid < nsub; ++bid) {
            auto sc = scoreAllSubid(M, sid, bid, L);
            int cur = M.S[sid].ids[bid];
            int nw = argmaxFirst(sc) + 1;
            M.S[sid].ids[bid] = nw;
            change[bid] = cur != nw;
        }
        if (nsub == 1) change.assign(nsub, false);
        ++iter;
    }
}

// ---------------- UtilMP ----------------
void flipStroke(Stroke& S) {
    const int nsub = S.nsub();
    S.pos_token = S.motor().back().back();
    std::reverse(S.ids.begin(), S.ids.end());
    auto rev = [&](Shapes& sh) {
        if (sh.empty()) return;
        Shapes o(sh.ncpt, sh.nsub);
        for (int b = 0; b < sh.nsub; ++b)
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < sh.ncpt; ++i) o.at(i, j, b) = sh.at(sh.ncpt - 1 - i, j, sh.nsub - 1 - b);
        sh = o;
    };
    rev(S.shapes_type);
    rev(S.shapes_token);
    std::reverse(S.invscales_type.begin(), S.invscales_type.end());
    std::reverse(S.invscales_token.begin(), S.invscales_token.end());
    (void)nsub;
}

Stroke mergeStrokes(const Stroke& a, const Stroke& b) {
    Stroke Z;
    Z.pos_token = a.pos_token;
    Z.hasPos = a.hasPos;
    Z.ids = a.ids; Z.ids.insert(Z.ids.end(), b.ids.begin(), b.ids.end());
    Z.invscales_type = a.invscales_type; Z.invscales_type.insert(Z.invscales_type.end(), b.invscales_type.begin(), b.invscales_type.end());
    Z.invscales_token = a.invscales_token; Z.invscales_token.insert(Z.invscales_token.end(), b.invscales_token.begin(), b.invscales_token.end());
    if (!a.shapes_type.empty()) { Z.shapes_type = a.shapes_type; Z.shapes_type.append(b.shapes_type); }
    Z.shapes_token = a.shapes_token;
    Z.shapes_token.append(b.shapes_token);
    return Z;  // angles_token left empty, as in MATLAB
}

void splitStroke(const Stroke& Z, int bid, Stroke& S1, Stroke& S2) {
    S1 = Stroke();
    S2 = Stroke();
    std::vector<int> in1, in2;
    for (int i = 0; i < bid - 1; ++i) in1.push_back(i);
    for (int i = bid - 1; i < Z.nsub(); ++i) in2.push_back(i);
    auto pick = [](const auto& v, const std::vector<int>& ix) {
        std::decay_t<decltype(v)> o;
        for (int i : ix) o.push_back(v[i]);
        return o;
    };
    S1.pos_token = Z.pos_token;
    S1.hasPos = Z.hasPos;
    S1.ids = pick(Z.ids, in1);
    S1.invscales_type = pick(Z.invscales_type, in1);
    S1.invscales_token = pick(Z.invscales_token, in1);
    if (!Z.shapes_type.empty()) S1.shapes_type = Z.shapes_type.select(in1);
    S1.shapes_token = Z.shapes_token.select(in1);
    S2.pos_token = S1.motor().back().back();
    S2.hasPos = true;
    S2.ids = pick(Z.ids, in2);
    S2.invscales_type = pick(Z.invscales_type, in2);
    S2.invscales_token = pick(Z.invscales_token, in2);
    if (!Z.shapes_type.empty()) S2.shapes_type = Z.shapes_type.select(in2);
    S2.shapes_token = Z.shapes_token.select(in2);
}

}  // namespace pmf::bpl
