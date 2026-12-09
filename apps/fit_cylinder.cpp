// Port of fit_cylinder.m: fit a partial cylinder to the Semantic3D D7 cloud
// (or to synthetic data) with cuckoo search and the WMM similarity estimator.
#include "../src/models/cylinder.hpp"
#include "app_common.hpp"

int main(int argc, char** argv) try {
  app::Args a(argc, argv);
  if (a.has("help")) {
    std::cout
        << "fit_cylinder [--root DIR] [--imperfection real|perfect|gross] "
           "[--intensity 1]\n"
           "             [--data-resolution 0.6] [--time-tol SECONDS] "
           "[--max-evals N]\n"
           "             [--num-fittings 1] [--seed N] [--quiet]\n"
           "Defaults follow fit_cylinder.m (time-tol 10800 wall-clock seconds).\n";
    return 0;
  }
  const std::string root = a.str("root", ".");
  const std::string imperfection = a.str("imperfection", "real");
  const double intensity = a.num("intensity", 1);
  const double dataRes = a.num("data-resolution", 0.6);  // 0.2 in the paper
  const int numFittings = int(a.integer("num-fittings", 1));
  if (dataRes <= 0) throw std::runtime_error("data-resolution must be > 0");

  pmf::GeoArgs ga;
  ga.resolution = dataRes * 0.3;
  ga.timeTol = a.num("time-tol", 3600 * 3);
  ga.maxEvaluations = a.integer("max-evals", -1);
  ga.verbose = !a.flag("quiet", false);
  pmf::cylinder::Grammar grammar;

  pmf::Cloud data;
  std::string resultFolder;
  if (imperfection == "real") {
    resultFolder = root + "/output/cylinder/real";
    data = pmf::readPly(root + "/data/D7/D7.ply");
    pmf::toSingle(data);
    size_t n0 = data.size();
    data = pmf::gridAverage(data, dataRes);
    std::cout << "D7: " << n0 << " points, " << data.size()
              << " after gridAverage(" << dataRes << ")\n";
    ga.translate = true;
  } else {
    pmf::GeoArgs g0 = ga;
    g0.verbose = false;
    pmf::GeoModeler gm0(grammar, g0, nullptr);
    data = gm0.syntheticData(imperfection, intensity, dataRes);
    resultFolder = root + "/output/cylinder/" + imperfection;
    if (imperfection != "perfect") {
      std::ostringstream o;
      o << intensity;
      resultFolder += "/" + o.str();
    }
  }

  const std::string stamp = app::logTime();
  const uint64_t seed = app::seedFrom(a);
  for (int i = 1; i <= numFittings; ++i) {
    pmf::GeoModeler gm(grammar, ga, &data);
    pmf::Random rng(seed + uint64_t(i) * 7919);
    std::string dir = resultFolder + "/" + stamp +
                      (numFittings > 1 ? "-" + std::to_string(i) : "");
    std::ostringstream cfg;
    cfg << "model=cylinder imperfection=" << imperfection
        << " intensity=" << intensity << " data_resolution=" << dataRes
        << " resolution=" << ga.resolution << " timeTol=" << ga.timeTol
        << " seed=" << seed + uint64_t(i) * 7919
        << " dataPoints=" << data.size();
    app::checkpoint(gm, dir, data, cfg.str());
    gm.cuckooSearch(rng);
    gm.onImprove = nullptr;
    app::saveResults(dir, gm, data, cfg.str());
    std::cout << "\nbest score " << gm.bestScore << " after "
              << gm.numEvolvedIters << " evaluations, " << gm.time
              << " CPU s\nsaved to " << dir << "\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
