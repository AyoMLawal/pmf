// Port of fit_building.m: fit the facade grammar to the SCSC D11 building
// cloud.
#include "../src/models/building.hpp"
#include "app_common.hpp"

int main(int argc, char** argv) try {
  app::Args a(argc, argv);
  if (a.has("help")) {
    std::cout
        << "fit_building [--root DIR] [--time-tol SECONDS] [--max-evals N] "
           "[--population 10]\n"
           "             [--resolution 0.06] [--seed N] [--quiet]\n"
           "             [--theta v1,...,v18]   render these parameters only "
           "(no search)\n"
           "Defaults follow fit_building.m (time-tol 72000 wall-clock seconds).\n";
    return 0;
  }
  const std::string root = a.str("root", ".");
  pmf::GeoArgs ga;
  ga.timeTol = a.num("time-tol", 3600 * 20);
  ga.maxEvaluations = a.integer("max-evals", -1);
  ga.resolution = a.num("resolution", 0.2 * 0.3);
  ga.populationSize = int(a.integer("population", 10));
  ga.verbose = !a.flag("quiet", false);

  pmf::Cloud data = pmf::readPly(root + "/data/D11/D11.ply");
  pmf::toSingle(data);
  std::cout << "D11: " << data.size() << " points\n";

  pmf::building::Grammar grammar;
  if (a.has("theta")) {  // render a given parameter vector without searching
    std::vector<double> th;
    std::stringstream ss(a.str("theta", ""));
    for (std::string t; std::getline(ss, t, ',');) th.push_back(std::stod(t));
    ga.verbose = false;
    pmf::GeoModeler gm(grammar, ga, &data);
    if (th.size() != gm.trainTheta.size())
      throw std::runtime_error("--theta needs 18 values");
    gm.bestTheta = th;
    gm.bestScore = gm.estimate(th);
    const std::string dir = root + "/output/building/render-" + app::logTime();
    app::saveResults(dir, gm, data, "model=building render-only (no search)");
    std::cout << "score " << gm.bestScore << "\nsaved to " << dir << "\n";
    return 0;
  }
  pmf::GeoModeler gm(grammar, ga, &data);
  const uint64_t seed = app::seedFrom(a);
  pmf::Random rng(seed);
  const std::string dir = root + "/output/building/" + app::logTime();
  std::ostringstream cfg;
  cfg << "model=building resolution=" << ga.resolution
      << " populationSize=" << ga.populationSize << " timeTol=" << ga.timeTol
      << " seed=" << seed << " dataPoints=" << data.size();
  app::checkpoint(gm, dir, data, cfg.str());
  gm.cuckooSearch(rng);
  gm.onImprove = nullptr;
  app::saveResults(dir, gm, data, cfg.str());
  std::cout << "\nbest score " << gm.bestScore << " after "
            << gm.numEvolvedIters << " evaluations, " << gm.time
            << " CPU s\nsaved to " << dir << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
