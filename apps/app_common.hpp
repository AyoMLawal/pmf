// Small helpers shared by the fit_* programs: argument parsing and result
// files.
#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

#include "pmf/geomodeler.hpp"

namespace app {

struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "-h" || a == "--help") {
        kv["help"] = "1";
        continue;
      }
      if (a.rfind("--", 0) != 0)
        throw std::runtime_error("unexpected argument " + a);
      auto eq = a.find('=');
      if (eq != std::string::npos)
        kv[a.substr(2, eq - 2)] = a.substr(eq + 1);
      else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
        kv[a.substr(2)] = argv[++i];
      else
        kv[a.substr(2)] = "1";
    }
  }
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d) const {
    return has(k) ? kv.at(k) : d;
  }
  double num(const std::string& k, double d) const {
    return has(k) ? std::stod(kv.at(k)) : d;
  }
  long integer(const std::string& k, long d) const {
    return has(k) ? std::stol(kv.at(k)) : d;
  }
  bool flag(const std::string& k, bool d) const {
    if (!has(k)) return d;
    auto v = kv.at(k);
    return !(v == "0" || v == "false" || v == "no");
  }
};

inline std::string logTime() {
  auto t = std::time(nullptr);
  std::tm tm = *std::localtime(&t);
  std::ostringstream o;
  o << std::put_time(&tm, "%y%m%d-%H%M%S");
  return o.str();
}

inline uint64_t seedFrom(const Args& a) {
  if (a.has("seed")) return uint64_t(a.integer("seed", 0));
  return uint64_t(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
}

// Writes the evolution log, the best parameters, and PLY files of the data and
// the fitted model, into `dir`.
inline void saveResults(const std::string& dir, pmf::GeoModeler& gm,
                        const pmf::Cloud& data, const std::string& config,
                        bool writeData = true) {
  namespace fs = std::filesystem;
  fs::create_directories(dir);
  {
    std::ofstream f(dir + "/evolution.csv");
    f << "wall_seconds,evaluations,score";
    for (auto& n : gm.prior.names) f << ',' << n;
    f << '\n' << std::setprecision(10);
    for (size_t i = 0; i < gm.evol.scores.size(); ++i) {
      f << gm.evol.times[i] << ',' << gm.evol.iters[i] << ','
        << gm.evol.scores[i];
      for (double x : gm.evol.thetas[i]) f << ',' << x;
      f << '\n';
    }
  }
  {
    std::ofstream f(dir + "/result.txt");
    f << config << '\n';
    f << std::setprecision(10);
    f << "targetScore(default theta) = " << gm.trainScore << '\n';
    f << "bestScore = " << gm.bestScore << '\n';
    f << "evaluations = " << gm.numEvolvedIters << '\n';
    f << "wallSeconds = " << gm.time << '\n';
    f << "invalidCandidates = " << gm.invalidCandidates << '\n';
    gm.showTheta(gm.bestTheta, f);
  }
  if (writeData) pmf::writePly(dir + "/data.ply", data, {0.1, 0.1, 0.1});
  // render the best model without disturbing the search state
  pmf::Resource keep = std::move(gm.res);
  gm.res = pmf::Resource();
  gm.res.resolution = keep.resolution;
  gm.res.translation = keep.translation;
  gm.res.collectMesh = true;
  gm.renderModel(gm.bestTheta);
  gm.res.collectMesh = false;
  pmf::writePly(dir + "/model_points.ply", gm.res.cloud, {0.85, 0.1, 0.1});
  if (!gm.res.mesh.faces.empty())
    pmf::writePly(dir + "/model_mesh.ply", {}, {0, 0, 0}, &gm.res.mesh);
  gm.res = std::move(keep);
}

// Save results whenever the search improves, so a stopped run keeps its best
// model.
inline void checkpoint(pmf::GeoModeler& gm, const std::string& dir,
                       const pmf::Cloud& data, const std::string& cfg) {
  pmf::writePly((std::filesystem::create_directories(dir), dir + "/data.ply"),
                data, {0.1, 0.1, 0.1});
  gm.onImprove = [&gm, dir, &data, cfg](const pmf::GeoModeler&) {
    static double last = -1;
    double now = pmf::wallTime();
    if (last >= 0 && now - last < 30) return;  // at most every 30 wall seconds
    last = now;
    saveResults(dir, gm, data, cfg + " (checkpoint: search still running)",
                false);
  };
}

}  // namespace app
