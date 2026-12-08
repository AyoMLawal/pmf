// Diagnostic: parse one digit image with the BPL port and print each stage.
#include <iostream>

#include "pmf/bpl/charmodeler.hpp"

using namespace pmf::bpl;

static void ascii(const BImg& b, int step = 3) {
  for (int r = 0; r < b.rows; r += step) {
    for (int c = 0; c < b.cols; c += step) {
      bool on = false;
      for (int i = 0; i < step; ++i)
        for (int j = 0; j < step; ++j) on = on || b.get(r + i, c + j, 0);
      std::cout << (on ? '#' : '.');
    }
    std::cout << '\n';
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "bpl_check LIBRARY IMAGE [seed]\n";
    return 1;
  }
  Library L = Library::load(argv[1]);
  if (argc > 3) rng().seed(std::stoul(argv[3]));
  U8Img g = readGrey(argv[2]);
  U8Img r = imresizeU8(g, 65, 65, 65.0 / g.rows, 65.0 / g.cols);
  U8Img p = padarray(r, 20, 20);
  BImg I(p.rows, p.cols);
  for (size_t i = 0; i < p.d.size(); ++i) I.d[i] = p.d[i] >= 128;
  std::cout << "image " << I.rows << "x" << I.cols << " ink=" << I.count()
            << "\n";
  ascii(I);
  BImg T = bwThin(bwFill(I));
  std::cout << "thinned pixels=" << T.count() << "\n";
  ascii(T);
  UGraph G = extractSkeleton(I, L);
  std::cout << "graph nodes=" << G.n() << " edges=" << G.S.size() << "\n";
  for (int k = 0; k < G.n(); ++k)
    std::cout << "  node " << k << " (" << G.G[k][0] << "," << G.G[k][1]
              << ")\n";
  for (size_t e = 0; e < G.S.size(); ++e)
    std::cout << "  edge " << e + 1 << " " << G.S[e].size() << " pts ("
              << G.S[e].front()[0] << "," << G.S[e].front()[1] << ")->("
              << G.S[e].back()[0] << "," << G.S[e].back()[1] << ")\n";
  double t0 = pmf::cpuTime();
  FitResult fr = fitMotorPrograms(I, L, 1, true);
  std::cout << "fit cpu=" << pmf::cpuTime() - t0 << "s walks=" << fr.stats.walks
            << " uniqueStrokes=" << fr.stats.uniqueStrokes
            << " deadEnds=" << fr.stats.deadEnds << "\n";
  const MotorProgram& M = fr.models[0];
  std::cout << "score=" << fr.scores[0] << " strokes=" << M.ns() << "\n";
  for (int s = 0; s < M.ns(); ++s) {
    std::cout << " stroke " << s + 1 << ": nsub=" << M.S[s].nsub() << " ids=";
    for (int id : M.S[s].ids) std::cout << id << ' ';
    std::cout << " pos=(" << M.S[s].pos_token[0] << "," << M.S[s].pos_token[1]
              << ") R=" << int(M.S[s].R->type);
    std::cout << " invscales=";
    for (double v : M.S[s].invscales_token) std::cout << v << ' ';
    auto mot = M.S[s].motor();
    for (auto& t : mot)
      std::cout << " [sub " << t.size() << " pts (" << t.front()[0] << ","
                << t.front()[1] << ")->(" << t.back()[0] << "," << t.back()[1]
                << ")]";
    std::cout << "\n";
  }
  DImg pi = M.pimg();
  BImg pb(pi.rows, pi.cols);
  for (size_t i = 0; i < pi.d.size(); ++i) pb.d[i] = pi.d[i] > 0.5;
  std::cout << "rendered parse:\n";
  ascii(pb);
  // PMF self-fit: score of the training image against its own model
  MotorProgram Mfit = motorProgramFit(M);
  Mfit.A = {1, 1, 0, 0};
  Mfit.parameters.ink_ncon = 3;
  Mfit.parameters.hasMAngle = true;
  CharArgs ca;
  CharModeler m(ca);
  m.setData(I);
  m.setModel(Mfit);
  std::cout << "theta size=" << m.trainTheta.size()
            << " variables=" << m.variables.size()
            << " initial score=" << m.trainScore << "\n";
  t0 = pmf::cpuTime();
  m.fitting();
  std::cout << "self-fit best score=" << m.bestScore
            << " evals=" << m.evaluations << " cpu=" << pmf::cpuTime() - t0
            << "s\n";
  return 0;
}
