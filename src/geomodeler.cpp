#include "pmf/geomodeler.hpp"

#include <cstdio>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pmf {

GeoModeler::GeoModeler(const Grammar& g, const GeoArgs& a, const Cloud* data)
    : g_(g), a_(a) {
  // parseArgs.m + setData.m
  if (data && !data->empty()) {
    tree_.build(*data);
    hasData_ = true;
    if (a_.translate) {
      Vec3 mn = (*data)[0], mx = (*data)[0];
      for (auto& p : *data)
        for (int d = 0; d < 3; ++d) {
          mn[d] = std::min(mn[d], p[d]);
          mx[d] = std::max(mx[d], p[d]);
        }
      for (int d = 0; d < 3; ++d)
        res.translation[d] = mn[d] + 0.5 * (mx[d] - mn[d]);
    }
  }
  if (a_.resolution > 0)
    res.resolution = a_.resolution;
  else if (hasData_)
    res.resolution = cloudResolution(*data) * 0.3;
  else
    throw std::runtime_error("resolution must be given when there is no data");

  prior = g_.prior();
  trainTheta = a_.targetTheta.empty() ? prior.x0 : a_.targetTheta;
  lb = a_.lb.empty() ? prior.lb : a_.lb;
  ub = a_.ub.empty() ? prior.ub : a_.ub;
  for (size_t i = 0; i < trainTheta.size(); ++i)
    if (trainTheta[i] < lb[i] || trainTheta[i] > ub[i])
      throw std::runtime_error("default theta outside its bounds");

  if (hasData_) {
    trainScore = estimate(trainTheta);
    if (a_.verbose) {
      std::printf("iter=0, defaultScore=%.4f\n", trainScore);
      showTheta(trainTheta);
    }
  }
}

void GeoModeler::generate(const std::vector<double>& theta) {
  generate(res, theta);
}

void GeoModeler::generate(Resource& r, const std::vector<double>& theta) const {
  // generate.m: breadth-first derivation from the start rule.
  r.theta = theta;
  r.nodes.clear();
  r.terminals.clear();
  r.nodes.push_back(g_.start(&r, Scope()));
  while (!r.nodes.empty()) {
    RulePtr node = std::move(r.nodes.front());
    r.nodes.pop_front();
    if (node->isTerminal)
      r.terminals.push_back(std::move(node));
    else
      node->produce();
  }
}

void GeoModeler::render() { render(res); }

void GeoModeler::render(Resource& r) const {
  r.clear();
  for (auto& t : r.terminals) {
    t->render();
    if (!t->topSamplingLevelAllReached) r.topSamplingLevelAllReached = false;
  }
}

std::unique_ptr<Resource> GeoModeler::makeWorkerResource() const {
  auto r = std::make_unique<Resource>();
  r->resolution = res.resolution;
  r->translation = res.translation;
  return r;
}

void GeoModeler::renderModel(const std::vector<double>& theta) {
  require(theta.size() == trainTheta.size(), "renderModel: theta size");
  for (size_t i = 0; i < theta.size(); ++i)
    require(theta[i] >= lb[i] && theta[i] <= ub[i], "renderModel: bounds");
  generate(theta);
  render();
}

double GeoModeler::estimate() {
  score = estimate(res);
  return score;
}

double GeoModeler::estimate(Resource& r) const {
  // estimate.m: score = measure / (WMM^lambda + epsilon)
  require(!r.terminals.empty(), "estimate: no terminals");
  render(r);
  require(!r.cloud.empty(), "estimate: empty model cloud");
  double emd;
  if (a_.simType == "WMM") {
    double sum = 0;
    for (auto& p : r.cloud) sum += tree_.nearest(p);
    emd = sum / double(r.cloud.size());
  } else if (a_.simType == "MM") {
    emd = 0;
    for (auto& p : r.cloud) emd = std::max(emd, tree_.nearest(p));
  } else {
    throw std::runtime_error("unknown simType " + a_.simType);
  }
  const double epsilon = 1e-8;
  return r.measure / (std::pow(emd, a_.lambda) + epsilon);
}

double GeoModeler::estimate(const std::vector<double>& theta) {
  generate(theta);
  return estimate();
}

void GeoModeler::getBestNest(Nest& nest, const Nest& newnest,
                             std::vector<double>& fitness, double& fmin,
                             std::vector<double>& best) {
  // getBestNest.m with early rejection: score coarse renderings first and
  // stop refining as soon as the candidate is worse than its nest.
  const int earlyRejectStep = 4;
  const long n = long(nest.size());
  long invalid = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : invalid)
  for (size_t j = 0; j < n; ++j) {
#ifdef _OPENMP
    Resource &r = *workers_[omp_get_thread_num()];
#else
    Resource &r = *workers_[0];
#endif
    int level = a_.earlyRejection ? 0 : -1;
    bool accepted = false;
    double fnew = 0;
    try {
      generate(r, newnest[j]);
      r.topSamplingLevelAllReached = false;
      while (!r.topSamplingLevelAllReached) {
        r.topSamplingLevelAllReached = true;
        r.currSamplingLevel = level;
        fnew = -estimate(r);
        accepted = (fnew <= fitness[j]);
        if (!accepted) break;
        level += earlyRejectStep;
      }
    } catch (const ModelError&) {
      accepted = false;  // MATLAB would stop with an assertion error here
      ++invalid;
    }
    r.currSamplingLevel = -1;
    if (accepted) {
      fitness[j] = fnew;
      nest[j] = newnest[j];
    }
  }
  invalidCandidates += invalid;
  size_t k = 0;
  for (size_t j = 1; j < fitness.size(); ++j)
    if (fitness[j] < fitness[k]) k = j;  // MATLAB min(): first minimum
  fmin = fitness[k];
  best = nest[k];
}

GeoModeler::Nest GeoModeler::getCuckoos(const Nest& nest,
                                        const std::vector<double>& best,
                                        Random& rng) const {
  // Modeler.getCuckoos: Levy flights (Mantegna's algorithm, beta = 3/2).
  const double beta = 1.5;
  const double sigma = std::pow(
      std::tgamma(1 + beta) * std::sin(M_PI * beta / 2) /
          (std::tgamma((1 + beta) / 2) * beta * std::pow(2.0, (beta - 1) / 2)),
      1 / beta);
  Nest out = nest;
  const size_t d = best.size();
  for (auto& s : out) {
    std::vector<double> u(d), v(d), z(d);
    for (auto& x : u) x = rng.randn() * sigma;
    for (auto& x : v) x = rng.randn();
    for (auto& x : z) x = rng.randn();
    for (size_t i = 0; i < d; ++i) {
      double step = u[i] / std::pow(std::abs(v[i]), 1 / beta);
      double stepsize = 0.01 * step * (s[i] - best[i]);
      s[i] += stepsize * z[i];
    }
    simpleBounds(s, lb, ub);
  }
  return out;
}

GeoModeler::Nest GeoModeler::emptyNests(const Nest& nest, double pa,
                                        Random& rng) const {
  // Modeler.emptyNests: a fraction pa of nests is rebuilt by biased random
  // walks.
  const size_t n = nest.size(), d = nest[0].size();
  std::vector<std::vector<bool>> K(n, std::vector<bool>(d));
  for (auto& row : K)
    for (size_t i = 0; i < d; ++i) row[i] = rng.rand() > pa;
  double r = rng.rand();
  std::vector<int> p1 = rng.randperm(int(n)), p2 = rng.randperm(int(n));
  Nest out = nest;
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < d; ++i)
      out[j][i] = nest[j][i] +
                  r * (nest[p1[j]][i] - nest[p2[j]][i]) * (K[j][i] ? 1.0 : 0.0);
    simpleBounds(out[j], lb, ub);
  }
  return out;
}

void GeoModeler::cuckooSearch(Random& rng) {
  // GeoModeler/cuckooSearch.m
  if (!hasData_) throw std::runtime_error("cuckooSearch needs data");
  const double startTime = wallTime();

  // One render buffer per thread. Built here, not in the constructor, so
  // they copy the final resolution and translation.
#ifdef _OPENMP
  const int nThreads = omp_get_max_threads();
#else
  const int nThreads = 1;
#endif
  workers_.clear();
  for (int t = 0; t < nThreads; ++t) workers_.push_back(makeWorkerResource());
  if (a_.verbose) std::printf("cuckoo search on %d thread(s)\n", nThreads);
  evol = Evolution{};
  evol.times.push_back(0);
  evol.iters.push_back(0);
  evol.targetScore = trainScore;
  evol.timeTol = a_.timeTol;

  const int n = a_.populationSize;
  const double pa = 0.25;
  Nest nest(n, std::vector<double>(trainTheta.size()));
  for (auto& s : nest)
    for (size_t i = 0; i < s.size(); ++i)
      s[i] = lb[i] + (ub[i] - lb[i]) * rng.rand();

  std::vector<double> fitness(n, std::numeric_limits<double>::infinity());
  double fmin;
  std::vector<double> bestnest;
  getBestNest(nest, nest, fitness, fmin, bestnest);
  evol.scores.push_back(-fmin);
  evol.thetas.push_back(bestnest);
  bestScore = -fmin;
  bestTheta = bestnest;
  if (a_.verbose) std::printf("initial population: best score=%.4f\n", -fmin);
  if (onImprove) onImprove(*this);

  long N_iter = 0;
  double elapsed = wallTime() - startTime;
  while (elapsed < a_.timeTol &&
         (a_.maxEvaluations < 0 || N_iter < a_.maxEvaluations)) {
    double fnew;
    std::vector<double> best;
    Nest newnest = getCuckoos(nest, bestnest, rng);
    getBestNest(nest, newnest, fitness, fnew, best);
    N_iter += n;
    newnest = emptyNests(nest, pa, rng);
    getBestNest(nest, newnest, fitness, fnew, best);
    N_iter += n;
    elapsed = wallTime() - startTime;
    if (fnew < fmin) {
      fmin = fnew;
      bestnest = best;
      bestScore = -fmin;
      bestTheta = bestnest;
      if (a_.verbose) {
        std::printf("iter=%ld, score=%.4f (cpu %.1fs)\n", N_iter, -fmin,
                    elapsed);
        showTheta(bestnest);
      }
      evol.times.push_back(elapsed);
      evol.iters.push_back(N_iter);
      evol.scores.push_back(-fmin);
      evol.thetas.push_back(bestnest);
      if (onImprove) onImprove(*this);
    }
  }
  evol.finalScore = evol.scores.back();
  numEvolvedIters = N_iter;
  time = wallTime() - startTime;
  workers_.clear();
  bestScore = -fmin;
  bestTheta = bestnest;
}

void GeoModeler::showTheta(const std::vector<double>& theta,
                           std::ostream& os) const {
  char buf[256];
  os << "theta=[";
  for (size_t i = 0; i < theta.size(); ++i) {
    std::snprintf(buf, sizeof buf, "%.4f ", theta[i]);
    os << buf;
    if ((i + 1) % 5 == 0) os << "...\n  ";
  }
  os << "]\n";
  for (size_t i = 0; i < theta.size(); ++i) {
    std::snprintf(buf, sizeof buf, "%s=%.4f  [%.2f %.2f]\n",
                  prior.names[i].c_str(), theta[i], lb[i], ub[i]);
    os << buf;
  }
  os << "\n";
  os.flush();
}

Cloud GeoModeler::syntheticData(const std::string& imperfection,
                                double intensity, double resolution) {
  res.resolution = resolution;
  renderModel(trainTheta);
  if (imperfection == "perfect") return res.cloud;
  if (imperfection == "gross") return grossOutlier(res.cloud, intensity, 0);
  throw std::runtime_error("unknown imperfection " + imperfection);
}

double GeoModeler::circleBound(double ret, double lo, double hi) {
  double L = hi - lo;
  if (ret < lo) {
    double len = lo - ret;
    return hi - (len - std::floor(len / L) * L);
  }
  if (ret > hi) {
    double len = ret - hi;
    return lo + (len - std::floor(len / L) * L);
  }
  return ret;
}

void GeoModeler::simpleBounds(std::vector<double>& s,
                              const std::vector<double>& Lb,
                              const std::vector<double>& Ub) {
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] < Lb[i]) s[i] = Lb[i];
    if (s[i] > Ub[i]) s[i] = Ub[i];
  }
}

Cloud GeoModeler::grossOutlier(const Cloud& c, double num, uint64_t seed) {
  // Modeler.grossOutlier: add num*N uniform outliers in the box expanded by
  // 50%.
  require(num > 0, "grossOutlier: num");
  Random rng(seed);
  size_t m = c.size(), k = size_t(std::llround(double(m) * num));
  Cloud out = c;
  Cloud outl(k);
  for (int d = 0; d < 3; ++d) {
    double mn = c[0][d], mx = c[0][d];
    for (auto& p : c) {
      mn = std::min(mn, p[d]);
      mx = std::max(mx, p[d]);
    }
    double beyond = 0.5 * (mx - mn);
    mn -= beyond;
    mx += beyond;
    for (auto& p : outl) p[d] = mn + (mx - mn) * rng.rand();
  }
  out.insert(out.end(), outl.begin(), outl.end());
  return out;
}

}  // namespace pmf
