#include "pmf/bpl/charmodeler.hpp"

#include "pmf/geomodeler.hpp"

namespace pmf::bpl {

MotorProgram motorProgramFit(const MotorProgram& anchor) {
    MotorProgram M;
    M.A = anchor.A;
    M.epsilon = anchor.epsilon;
    M.blur_sigma = anchor.blur_sigma;
    M.parameters = anchor.parameters;
    M.S.resize(anchor.ns());
    for (int sid = 0; sid < anchor.ns(); ++sid) {
        const Stroke& a = anchor.S[sid];
        Stroke& s = M.S[sid];
        s.pos_token = a.pos_token;
        s.hasPos = a.hasPos;
        s.shapes_token = a.shapes_token;
        s.invscales_token = a.invscales_token;
        s.angles_token = a.angles_token;
        // clearSampleType: an empty StrokeType, keeping only the relation type
        // (and the token-level attach spot of 'mid' relations)
        require(a.R.has_value(), "MotorProgramFit: missing relation");
        Relation R;
        R.type = a.R->type;
        if (R.type == RType::Mid) R.eval_spot_token = a.R->eval_spot_token;
        s.R = R;
    }
    return M;
}

CharModeler::CharModeler(const CharArgs& a)
    : lambda_(a.lambda), maxInk_(a.maxInk), maxGlobalShift_(a.maxGlobalShift), maxLocalShift_(a.maxLocalShift),
      maxGlobalScale_(a.maxGlobalScale), maxLocalScale_(a.maxLocalScale),
      maxGlobalRotation_(M_PI / (180 / a.maxGlobalRotation)), maxLocalRotation_(M_PI / (180 / a.maxLocalRotation)),
      control_(a.control), iterationTol_(a.iterationTol) {}

void CharModeler::setData(const BImg& test) {
    BImg half = imresizeLogical(test, 0.5);
    Cloud c;
    for (int col = 0; col < half.cols; ++col)
        for (int r = 0; r < half.rows; ++r)
            if (half(r, col)) c.push_back({double(r + 1), double(col + 1), 0.0});
    require(!c.empty(), "test image has no ink after resizing");
    tree_.build(c);
}

void CharModeler::setModel(const MotorProgram& train) {
    trainModel = train;
    tempModel = train;
    modelToTheta(trainModel);
    tempModel = trainModel;
    trainScore = computeScore(trainTheta);
}

void CharModeler::modelToTheta(MotorProgram& M) {
    trainTheta.clear(); lb.clear(); ub.clear(); desc.clear();
    auto add = [&](const std::string& d, double x, double l, double u) {
        desc.push_back(d); trainTheta.push_back(x); lb.push_back(l); ub.push_back(u);
    };
    add("ink_ncon", M.parameters.ink_ncon, 0, maxInk_);
    add("mAngle", M.parameters.mAngle, -maxGlobalRotation_, maxGlobalRotation_);
    require(maxGlobalScale_ >= 1 && maxLocalScale_ >= 1, "scale limits must be >= 1");
    require(M.A.size() == 4, "modelToTheta: A must have 4 entries");
    add("global scale", M.A[0], 1 / maxGlobalScale_, maxGlobalScale_);
    add("global scale", M.A[1], 1 / maxGlobalScale_, maxGlobalScale_);
    for (int i = 0; i < M.ns(); ++i) {
        Stroke& s = M.S[i];
        std::string k = std::to_string(i + 1);
        double sh = i == 0 ? maxGlobalShift_ : maxLocalShift_;
        add("pos_token of stk_" + k, 0, -sh, sh);
        add("pos_token of stk_" + k, 0, -sh, sh);
        for (double v : s.shapes_token.d) add("controls of stk_" + k, v, v - control_, v + control_);
        for (size_t j = 0; j < s.invscales_token.size(); ++j) add("scale(s) of stk_" + k, 1, 1 / maxLocalScale_, maxLocalScale_);
        if (s.angles_token.empty()) s.angles_token.assign(s.invscales_token.size(), 0.0);  // Stroke is a handle
        for (double v : s.angles_token) add("rotate angle(s) of stk_" + k, v, -maxLocalRotation_, maxLocalRotation_);
        if (s.R && s.R->type == RType::Mid) add("eval_spot_token of stk_" + k, s.R->eval_spot_token, 2, 2);
    }
    variables.clear();
    for (size_t i = 0; i < trainTheta.size(); ++i) {
        require(lb[i] <= ub[i], "modelToTheta: lb > ub");
        if (lb[i] < ub[i]) variables.push_back(int(i));
    }
}

void CharModeler::thetaToModel(const std::vector<double>& th, MotorProgram& M) const {
    M.epsilon = 1e-4;
    M.blur_sigma = 0.5;
    size_t c = 0;
    M.parameters.ink_ncon = th[c++];
    M.parameters.mAngle = th[c++];
    M.parameters.hasMAngle = true;
    M.A[0] = th[c++];
    M.A[1] = th[c++];
    for (int i = 0; i < M.ns(); ++i) {
        Stroke& s = M.S[i];
        const Stroke& t = trainModel.S[i];
        if (i == 0) {
            M.A[2] = th[c];
            M.A[3] = th[c + 1];
            s.pos_token = t.pos_token;  // the first stroke's shift is the global shift
        } else {
            s.pos_token = {t.pos_token[0] + th[c], t.pos_token[1] + th[c + 1]};
        }
        c += 2;
        for (auto& v : s.shapes_token.d) v = th[c++];
        for (size_t j = 0; j < s.invscales_token.size(); ++j) s.invscales_token[j] = th[c++] * t.invscales_token[j];
        for (auto& v : s.angles_token) v = th[c++];
        if (s.R && s.R->type == RType::Mid) s.R->eval_spot_token = th[c++];
    }
}

double CharModeler::computeScore(const std::vector<double>& theta) {
    thetaToModel(theta, tempModel);
    DImg p = tempModel.pimg();
    // imageTo2DCloud: inked pixels at half resolution
    Cloud cloud;
    for (int col = 0; col < p.cols; ++col)
        for (int r = 0; r < p.rows; ++r)
            if (p(r, col) > 0.5) cloud.push_back({(r + 1) / 2.0 + 0.25, (col + 1) / 2.0 + 0.25, 0.0});
    if (cloud.empty()) cloud.push_back({-1 / 2.0 + 0.25, -1 / 2.0 + 0.25, 0.0});
    double sum = 0;
    for (auto& q : cloud) sum += tree_.nearest(q);
    const double measure = double(cloud.size());
    double emd = sum / measure;
    ++evaluations;
    return measure / std::pow(emd, lambda_);
}

void CharModeler::fitting() {
    require(!variables.empty(), "fitting: no variables");
    iterationTol_ *= long(variables.size());
    cuckooSearch();
}

void CharModeler::cuckooSearch() {
    // modeler/@Modeler/cuckooSearch.m
    const double start = cpuTime();
    tempModel = trainModel;
    const int n = 25;
    const double pa = 0.25;
    const size_t d = trainTheta.size();
    std::vector<double> sig(d);
    for (size_t j = 0; j < d; ++j) sig[j] = 0.05 * (ub[j] - lb[j]);
    std::vector<std::vector<double>> nest(n, trainTheta);
    for (auto& s : nest)
        for (size_t j = 0; j < d; ++j)
            s[j] = GeoModeler::circleBound(rng().randn() * sig[j] + trainTheta[j], lb[j], ub[j]);
    std::vector<double> fitness(n, 1e10);
    auto getBest = [&](const std::vector<std::vector<double>>& nn, double& fm, std::vector<double>& best) {
        for (int j = 0; j < n; ++j) {
            double f = -computeScore(nn[j]);
            if (f <= fitness[j]) { fitness[j] = f; nest[j] = nn[j]; }
        }
        int k = 0;
        for (int j = 1; j < n; ++j) if (fitness[j] < fitness[k]) k = j;
        fm = fitness[k];
        best = nest[k];
    };
    double fmin;
    std::vector<double> bestnest;
    getBest(nest, fmin, bestnest);
    const double beta = 1.5;
    const double sigma = std::pow(std::tgamma(1 + beta) * std::sin(M_PI * beta / 2) /
                                      (std::tgamma((1 + beta) / 2) * beta * std::pow(2.0, (beta - 1) / 2)), 1 / beta);
    long N = 0;
    while (N < iterationTol_) {
        std::vector<std::vector<double>> nn = nest;  // getCuckoos
        for (auto& s : nn) {
            std::vector<double> u(d), v(d), z(d);
            for (auto& x : u) x = rng().randn() * sigma;
            for (auto& x : v) x = rng().randn();
            for (auto& x : z) x = rng().randn();
            for (size_t i = 0; i < d; ++i) s[i] += 0.01 * (u[i] / std::pow(std::abs(v[i]), 1 / beta)) * (s[i] - bestnest[i]) * z[i];
            GeoModeler::simpleBounds(s, lb, ub);
        }
        double fnew;
        std::vector<double> best;
        getBest(nn, fnew, best);
        N += n;
        {  // emptyNests
            std::vector<std::vector<bool>> K(n, std::vector<bool>(d));
            for (auto& row : K) for (size_t i = 0; i < d; ++i) row[i] = rng().rand() > pa;
            double r = rng().rand();
            auto p1 = rng().randperm(n), p2 = rng().randperm(n);
            nn = nest;
            for (int j = 0; j < n; ++j) {
                for (size_t i = 0; i < d; ++i) nn[j][i] = nest[j][i] + r * (nest[p1[j]][i] - nest[p2[j]][i]) * (K[j][i] ? 1 : 0);
                GeoModeler::simpleBounds(nn[j], lb, ub);
            }
        }
        getBest(nn, fnew, best);
        N += n;
        if (fnew < fmin) { fmin = fnew; bestnest = best; }
    }
    time = cpuTime() - start;
    bestScore = -fmin;
    bestTheta = bestnest;
    thetaToModel(bestnest, tempModel);
    bestModel = tempModel;
}

}  // namespace pmf::bpl
