// Motor programs: ports of classes/{MotorProgram,Stroke,UtilMP,CPD}.m,
// classes_relations/*.m, misc/render_image.m, forward_model/scoreMP*.m,
// forward_model/enum_all_relations.m, optimization/argmax_relations.m,
// mcmc/score_all_subid.m and search/optimize_this_subid.m.
#pragma once

#include "pmf/bpl/core.hpp"
#include "pmf/bpl/image.hpp"

namespace pmf::bpl {

enum class RType { Unihist = 0, Start = 1, End = 2, Mid = 3 };

struct Relation {
  RType type = RType::Unihist;
  int nprev = 0;
  Vec2 gpos{kNaN, kNaN};
  int attach_spot = 0;                     // 1-based stroke index
  int nsub = 0, subid_spot = 0, ncpt = 0;  // subid_spot 1-based
  double eval_spot_type = kNaN;            // NaN == empty
  double eval_spot_token = kNaN;
};

struct Stroke {
  std::vector<int> ids;  // 1-based primitive ids
  std::vector<double> invscales_type, invscales_token, angles_token;
  Shapes shapes_token, shapes_type;
  Vec2 pos_token{kNaN, kNaN};
  bool hasPos = false;
  std::optional<Relation> R;

  int nsub() const { return int(ids.size()); }
  // vanillaToMotorWithRotation (Stroke.m): sub-stroke trajectories and the
  // transformed control points.
  void motor(std::vector<Traj>& traj, Shapes* spline = nullptr) const;
  std::vector<Traj> motor() const {
    std::vector<Traj> t;
    motor(t);
    return t;
  }
};

struct MotorProgram {
  BImg I;  // binary image (true = ink)
  std::vector<Stroke> S;
  Params parameters;
  double epsilon = kNaN, blur_sigma = kNaN;
  std::vector<double> A;  // empty or [xscale yscale xshift yshift]

  int ns() const { return int(S.size()); }
  bool hasRelations(const std::vector<int>& list_sid) const;  // 0-based ids
  bool hasRelations() const;
  void clearRelations() {
    for (auto& s : S) s.R.reset();
  }
  std::vector<Traj> flatWarped() const;  // flatten_substrokes(motor_warped)
  DImg pimg(bool* inkOffPage = nullptr) const;
};

// render_image.m
DImg renderImage(const std::vector<Traj>& cellTraj, double epsilon,
                 double blurSigma, const Params& PM,
                 bool* inkOffPage = nullptr);

// --- CPD.m ---
namespace cpd {
double scoreNumber(const Library& L, int ns);
double scoreSequence(const Library& L, int ns, const std::vector<int>& ids);
std::vector<double> scoreShapeType(const Library& L, const Shapes& stack,
                                   const std::vector<int>& ids);
std::vector<double> scoreShapeMarginalize(const Library& L, const Shapes& stack,
                                          const std::vector<int>& ids);
// all N primitives for one bspline (score_shape_marginalize with repmat'd
// input)
std::vector<double> scoreShapeAllIds(const Library& L,
                                     const std::vector<Vec2>& cpts,
                                     bool marginalize);
std::vector<double> scoreInvscaleType(const Library& L,
                                      const std::vector<double>& x,
                                      const std::vector<int>& ids);
std::vector<double> scoreInvscaleAllIds(const Library& L, double x);
std::vector<double> scoreInvscaleToken(const Library& L,
                                       const std::vector<double>& tok,
                                       const std::vector<double>& typ);
double scoreShapeToken(const Library& L, const Shapes& tok, const Shapes& typ);
double scoreRelationType(const Library& L, const Relation& R);
double scoreRelationToken(const Library& L, double tok, double typ);
double scoreRelationTokenApproxMarginalize(const Library& L, double tok);
Vec2 getAttachPoint(const Relation& R, const std::vector<Stroke>& prev);
double scorePosition(const Library& L, const Vec2& pos, const Relation& R,
                     const std::vector<Stroke>& prev);
double scoreImageBlur(double blur, const Params& PM);
double scoreImageNoise(double eps, const Params& PM);
double scoreAffine(const Library& L, const std::vector<double>& A);
double scoreImage(const BImg& I, const DImg& pimg);
}  // namespace cpd

struct ScoreOpts {
  std::vector<int> strokes;  // 0-based; empty = all
  bool type = true, token = true, image = true;
};
double scoreMP(const MotorProgram& M, const Library& L,
               const ScoreOpts& o = ScoreOpts());
double scoreMPNoRel(const MotorProgram& M, const Library& L,
                    const ScoreOpts& o = ScoreOpts());

// enum_all_relations / argmax_relations
struct RelList {
  std::vector<Relation> R;
  std::vector<double> scoreType;
};
RelList enumAllRelations(const std::vector<Stroke>& prev, const Library& L);
std::vector<double> argmaxRelations(const Library& L, MotorProgram& M,
                                    const std::vector<RelList>* allR = nullptr,
                                    std::vector<int> strokeNum = {});

// score_all_subid / optimize_this_subid (sid, bid 0-based)
std::vector<double> scoreAllSubid(const MotorProgram& M, int sid, int bid,
                                  const Library& L);
void optimizeThisSubid(MotorProgram& M, int sid, const Library& L);

// UtilMP helpers
void flipStroke(Stroke& S);
Stroke mergeStrokes(const Stroke& a, const Stroke& b);
void splitStroke(const Stroke& Z, int bidStartOfSecond /*1-based*/, Stroke& S1,
                 Stroke& S2);

}  // namespace pmf::bpl
