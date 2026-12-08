// Bottom-up parsing: ports of bottomup/skeleton/*.m (thinning, junctions,
// graph tracing, UGraph), bottomup/initialize/*.m (random walks, smoothing,
// sub-stroke search, conversion to motor programs) and
// bottomup/generate_random_parses.m.
#pragma once

#include "pmf/bpl/motor.hpp"

namespace pmf::bpl {

// UGraph.m: undirected graph of the character skeleton (image coordinates).
struct UGraph {
  std::vector<Vec2> G;               // node coordinates (row, col), 1-based
  std::vector<std::vector<char>> E;  // adjacency
  std::vector<std::vector<std::vector<int>>>
      EI;               // edge indices (1-based into S)
  std::vector<Traj> S;  // edge paths
  BImg I;
  const Library* lib = nullptr;

  int n() const { return int(G.size()); }
  int mapPtToNi(const Vec2& p) const;                  // 0-based
  std::vector<std::array<int, 2>> linkEiToNi() const;  // 0-based nodes
  void getBranches(const Vec2& pt, std::vector<int>& vei,
                   std::vector<bool>& flip) const;
  void cleanSkeleton();

 private:
  BImg maxCircleMask() const;
  std::vector<int> clusterG(const BImg& mask) const;
  void merge(const std::vector<bool>& sel, const BImg& mask);
};

UGraph extractSkeleton(const BImg& I, const Library& lib);

struct BottomUpPS {  // defaultps_bottomup.m
  int max_nwalk = 150, max_nstroke = 100, nwalk_det = 5, nwalk_order_mult = 2,
      max_len = 8;
  double rad_junction = 5;
  std::vector<double> int_exp_wt{2, 4, 6}, int_lambda_soft{2, 4, 8, 16};
  double faux_angle_lift = 45, faux_angle_repeat = 90,
         faux_angle_too_short = 45;
  std::vector<double> int_rho{1e-4, 1e-2, 1e-1, 1};
  double traj_abs_error_lim = 3;
  int ntry_split = 7;
  double sigma_wiggle = 2;
  int max_ns_all_perm = 5;
  double init_epsilon = .01, init_blur_sigma = 1;
};

Traj csaps(const Traj& y, double p);  // csaps(1:n, y', p, 1:n)'
Traj fitSmoothStk(const Traj& stk, const BImg& I, const BottomUpPS& ps);

using Walk = std::vector<Traj>;  // one parse: strokes as trajectories
using Parse = std::vector<std::vector<Traj>>;  // strokes -> sub-strokes

struct ClassifyResult {
  int indx;
  std::vector<Vec2> bspline;
  double score;
};
ClassifyResult classifyTrajAsSubid(const Traj& traj, double scale,
                                   const Library& L);
std::vector<Traj> searchSubStk(Traj traj,
                               const Library& L);  // SearchSubStk.run
MotorProgram sequenceToMP(const Parse& S, const BImg& I, const Library& L);
void optimizeOrderMP(MotorProgram& Q, const Library& L);

struct ParseStats {
  int walks = 0, uniqueStrokes = 0, nodes = 0, edges = 0, deadEnds = 0;
};
std::vector<MotorProgram> generateRandomParses(const BImg& I, const Library& L,
                                               int ninit,
                                               ParseStats* st = nullptr);

// search/*.m and fit_motorprograms.m
MotorProgram searchForParse(MotorProgram M, const Library& L, bool fastMode);
double argmaxFitType(MotorProgram& M, const Library& L,
                     std::vector<int> listSid = {});
struct FitResult {
  std::vector<MotorProgram> models;
  std::vector<double> scores;
  ParseStats stats;
};
FitResult fitMotorPrograms(const BImg& I, const Library& L, int K,
                           bool fastMode);

}  // namespace pmf::bpl
