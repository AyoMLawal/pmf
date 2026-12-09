// Port of modeler/@GeoModeler (and the static search helpers of
// modeler/@Modeler): derivation, rendering, the WMM geometric similarity
// estimator, and cuckoo search with early rejection.
#pragma once

#include <functional>
#include <iostream>
#include <memory>

#include "pmf/kdtree.hpp"
#include "pmf/rule.hpp"

namespace pmf {

struct GeoArgs {
  double lambda = 2.0;
  double timeTol = 600;      // wall-clock seconds
  long maxEvaluations = -1;  // extra stop rule for the port (-1 = off)
  int populationSize = 25;
  bool earlyRejection = true;
  std::string simType = "WMM";  // WMM or MM
  double resolution = -1;       // <0: 0.3 x data resolution
  bool translate = false;
  std::vector<double> targetTheta, lb, ub;  // optional overrides
  bool verbose = true;
};

struct Evolution {
  std::vector<double> times, scores;
  std::vector<long> iters;
  std::vector<std::vector<double>> thetas;
  double targetScore = 0, finalScore = 0, timeTol = 0;
};

class GeoModeler {
 public:
  GeoModeler(const Grammar& g, const GeoArgs& a, const Cloud* data);

  // Synthetic data (GeoModeler.getSyntheticData): imperfection "perfect" or
  // "gross".
  Cloud syntheticData(const std::string& imperfection, double intensity,
                      double resolution);

  void generate(const std::vector<double>& theta);
  void render();
  void renderModel(const std::vector<double>& theta);
  double estimate();  // on the current derivation
  double estimate(const std::vector<double>& theta);

  void cuckooSearch(Random& rng);
  void showTheta(const std::vector<double>& theta,
                 std::ostream& os = std::cout) const;

  // Results / state
  Prior prior;
  std::vector<double> trainTheta, lb, ub;
  double trainScore = 0, bestScore = -1, score = 0, time = 0;
  std::vector<double> bestTheta;
  Evolution evol;
  long numEvolvedIters = 0, invalidCandidates = 0;
  Resource res;
  std::function<void(const GeoModeler&)>
      onImprove;  // called when the best model improves

  // Statics from Modeler.m
  static double circleBound(double x, double lo, double hi);
  static void simpleBounds(std::vector<double>& s,
                           const std::vector<double>& Lb,
                           const std::vector<double>& Ub);
  static Cloud grossOutlier(const Cloud& c, double num, uint64_t seed);

 private:
  using Nest = std::vector<std::vector<double>>;
  // Thread-safe cores: they touch only the Resource passed in, the const
  // grammar and the const k-d tree.
  void generate(Resource& r, const std::vector<double>& theta) const;
  void render(Resource& r) const;
  double estimate(Resource& r) const;
  // A fresh Resource with this modeler's resolution and translation.
  std::unique_ptr<Resource> makeWorkerResource() const;
  void getBestNest(Nest& nest, const Nest& newnest,
                   std::vector<double>& fitness, double& fmin,
                   std::vector<double>& best);
  Nest getCuckoos(const Nest& nest, const std::vector<double>& best,
                  Random& rng) const;
  Nest emptyNests(const Nest& nest, double pa, Random& rng) const;

  const Grammar& g_;
  GeoArgs a_;
  KDTree tree_;
  bool hasData_ = false;
  // One render buffer per OpenMP thread, so candidates can be scored at once.
  // Held by pointer: rules keep a Resource*, so a buffer must never move.
  std::vector<std::unique_ptr<Resource>> workers_;
};

}  // namespace pmf
