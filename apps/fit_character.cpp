// Port of fit_character.m: one-shot MNIST / noisy-MNIST digit classification.
// Each class is learned from one training image with the BPL parser; each
// test image is then explained by every class model with PMF (cuckoo search
// over token-level parameters, WMM similarity), and labelled by the best score.
#include <png.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "app_common.hpp"
#include "pmf/bpl/charmodeler.hpp"

namespace fs = std::filesystem;
using namespace pmf::bpl;

static std::vector<std::string> listDir(
    const std::string& d) {  // MATLAB dir(): sorted names
  std::vector<std::string> v;
  for (auto& e : fs::directory_iterator(d))
    if (e.is_regular_file()) v.push_back(e.path().filename().string());
  std::sort(v.begin(), v.end());
  return v;
}

// imread -> imresize([65 65]) -> padarray([20 20]) -> threshold at 128
static BImg prepare(const std::string& path) {
  U8Img g = readGrey(path);
  U8Img r = imresizeU8(g, 65, 65, 65.0 / g.rows, 65.0 / g.cols);
  U8Img p = padarray(r, 20, 20);
  BImg b(p.rows, p.cols);
  for (size_t i = 0; i < p.d.size(); ++i) b.d[i] = p.d[i] >= 128;
  return b;
}

static void writePngGrey(const std::string& path,
                         const std::vector<std::vector<uint8_t>>& rows) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) return;
  png_structp png =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return;
  }
  png_init_io(png, fp);
  png_set_IHDR(png, info, rows[0].size(), rows.size(), 8, PNG_COLOR_TYPE_GRAY,
               PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  for (auto& r : rows) png_write_row(png, const_cast<png_bytep>(r.data()));
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  std::fclose(fp);
}

// Contact sheet: row per class: training image, its parse, and for each test
// image the data and the winning fit.
struct Sheet {
  int tile = 105, cols = 0;
  std::vector<std::vector<uint8_t>> px;
  void put(int row, int col, const DImg& img) {
    int H = (row + 1) * (tile + 4), W = (col + 1) * (tile + 4);
    if (int(px.size()) < H)
      px.resize(H, std::vector<uint8_t>(px.empty() ? W : px[0].size(), 255));
    if (int(px[0].size()) < W)
      for (auto& r : px) r.resize(W, 255);
    for (int c = 0; c < img.cols; ++c)
      for (int r = 0; r < img.rows; ++r)
        px[row * (tile + 4) + 2 + r][col * (tile + 4) + 2 + c] =
            uint8_t(255 - std::clamp(img(r, c), 0.0, 1.0) * 255);
  }
  static DImg fromB(const BImg& b) {
    DImg d(b.rows, b.cols);
    for (size_t i = 0; i < b.d.size(); ++i) d.d[i] = b.d[i];
    return d;
  }
};

int main(int argc, char** argv) try {
  app::Args a(argc, argv);
  if (a.has("help")) {
    std::cout
        << "fit_character [--root DIR] [--library FILE] [--imperfection "
           "bg_noise|perfect|boundary_box|box_occlusion|\n"
           "               grid_lines|line_clutter|line_deletion] [--intensity "
           "1] [--num-runs 1] [--num-trains 1]\n"
           "              [--iteration-tol 50] [--fast-training 1] [--seed N] "
           "[--quiet]\n"
           "Defaults follow fit_character.m (quick evaluation settings).\n";
    return 0;
  }
  const std::string root = a.str("root", ".");
  const std::string libPath = a.str("library", root + "/data/bpl_library.bin");
  const std::string imperfection = a.str("imperfection", "bg_noise");
  const int intensity = int(a.integer("intensity", 1));
  const int numRuns = int(a.integer("num-runs", 1));
  const int numTrains = int(a.integer("num-trains", 1));
  const bool fastTraining = a.flag("fast-training", true);
  const bool verbose = !a.flag("quiet", false);
  CharArgs ca;
  ca.lambda = a.num("lambda", 2.0);
  ca.iterationTol = a.integer("iteration-tol", 50);
  ca.maxInk = a.num("max-ink", 6);
  ca.maxGlobalShift = a.num("max-global-shift", 60);
  ca.maxLocalShift = a.num("max-local-shift", 2.5);
  ca.maxGlobalScale = a.num("max-global-scale", 1.5);
  ca.maxLocalScale = a.num("max-local-scale", 1.1);
  ca.maxGlobalRotation = a.num("max-global-rotation", 90);
  ca.maxLocalRotation = a.num("max-local-rotation", 20);
  ca.control = a.num("control", 5);
  if (!(intensity == 0 || intensity == 1 || intensity == 2))
    throw std::runtime_error("intensity must be 0, 1 or 2");
  rng().seed(app::seedFrom(a));

  std::string testFolder, resultFolder;
  if (imperfection == "perfect") {
    testFolder = root + "/data/MNIST_mini/testing";
    resultFolder = root + "/output/character/perfect";
  } else {
    testFolder = root + "/data/noisyMNIST_tests_mini/" + imperfection + "/" +
                 std::to_string(intensity);
    resultFolder = root + "/output/character/" + imperfection + "/" +
                   std::to_string(intensity);
  }
  const std::string trainFolder = root + "/data/MNIST_mini/training";
  const std::string dir = resultFolder + "/pmf-" + app::logTime();
  fs::create_directories(dir);
  std::ofstream log(dir + "/result.txt");
  auto both = [&](const std::string& s) {
    std::cout << s << std::flush;
    log << s << std::flush;
  };

  Library L = Library::load(libPath);
  std::ostringstream hdr;
  hdr << "imperfection=" << imperfection << " intensity=" << intensity
      << " numRuns=" << numRuns << " numTrains=" << numTrains
      << " iterationTol=" << ca.iterationTol << " fastTraining=" << fastTraining
      << " lambda=" << ca.lambda << "\nlibrary: N=" << L.N
      << " primitives, ncpt=" << L.ncpt << "\n";
  both(hdr.str());

  const int numClasses = 10, numTests = 1;
  std::vector<double> wrongs;
  const double t0 = pmf::cpuTime();
  for (int iRun = 1; iRun <= numRuns; ++iRun) {
    Sheet sheet;
    both("\nRun" + std::to_string(iRun) + " Training...\n");
    std::vector<std::vector<MotorProgram>> models(numClasses);
    for (int c = 0; c < numClasses; ++c) {
      auto files = listDir(trainFolder + "/" + std::to_string(c));
      for (int t = 1; t <= numTrains; ++t) {
        const std::string name = files.at((iRun - 1) * numTrains + t - 1);
        BImg img = prepare(trainFolder + "/" + std::to_string(c) + "/" + name);
        double ts = pmf::cpuTime();
        FitResult fr = fitMotorPrograms(img, L, 1, fastTraining);
        pmf::require(!fr.models.empty(),
                     "BPL found no parse for a training image");
        models[c].push_back(fr.models[0]);
        std::ostringstream o;
        o << "Run" << iRun << " Class" << c + 1 << " Train" << t << " (" << name
          << "): strokes=" << fr.models[0].ns() << " score=" << std::fixed
          << std::setprecision(2) << fr.scores[0] << " walks=" << fr.stats.walks
          << " uniqueStrokes=" << fr.stats.uniqueStrokes
          << " cpu=" << std::setprecision(1) << pmf::cpuTime() - ts << "s\n";
        both(o.str());
        if (t == 1) {
          sheet.put(c, 0, Sheet::fromB(img));
          MotorProgram show = fr.models[0];
          sheet.put(c, 1, show.pimg());
        }
      }
    }
    both("\nRun" + std::to_string(iRun) + " Testing...\n");
    for (int iTest = 1; iTest <= numTests; ++iTest) {
      int wrong = 0;
      for (int testClass = 1; testClass <= numClasses; ++testClass) {
        // Modeler.runTesting
        auto files = listDir(testFolder + "/" + std::to_string(testClass - 1));
        const std::string name = files.at((iRun - 1) * numTests + iTest - 1);
        BImg test = prepare(testFolder + "/" + std::to_string(testClass - 1) +
                            "/" + name);
        std::vector<int> order{testClass};
        for (int c = 1; c <= numClasses; ++c)
          if (c != testClass) order.push_back(c);
        std::vector<double> best(numClasses + 1, 0.0);
        int recommended = testClass;
        DImg winner;
        bool isWrong = false;
        for (int trainClass : order) {
          for (int t = 0; t < numTrains; ++t) {
            MotorProgram Mfit = motorProgramFit(models[trainClass - 1][t]);
            Mfit.A = {1, 1, 0, 0};
            Mfit.parameters.ink_ncon = 3;
            Mfit.parameters.mAngle = 0;
            Mfit.parameters.hasMAngle = true;
            CharModeler m(ca);
            m.setData(test);
            m.setModel(Mfit);
            m.fitting();
            double sc = m.bestScore;
            if (t == 0 || sc > best[trainClass]) best[trainClass] = sc;
            std::ostringstream o;
            if (verbose) {
              if (t == 0)
                o << "\nRun" << iRun << " Test" << iTest << " TestClass"
                  << testClass << " TrainClass" << trainClass << ": ";
              else
                o << " ";
              o << std::fixed << std::setprecision(2) << sc;
            }
            if (trainClass == testClass && t == 0) winner = m.bestModel.pimg();
            if (trainClass != testClass && best[trainClass] > best[testClass]) {
              isWrong = true;
              recommended = trainClass;
              winner = m.bestModel.pimg();
              o << (verbose ? " WRONG!!!!!!!!!!!!!"
                            : " Test" + std::to_string(testClass) + "-Class" +
                                  std::to_string(trainClass) + "-WRONG!");
            }
            both(o.str());
            if (isWrong) break;
          }
          if (isWrong) break;
        }
        wrong += isWrong;
        sheet.put(testClass - 1, 2, Sheet::fromB(test));
        sheet.put(testClass - 1, 3, winner);
        std::ostringstream o;
        o << "\n  -> test image " << name << " of class " << testClass
          << " labelled " << recommended
          << (isWrong ? " (wrong)" : " (correct)") << "\n";
        both(o.str());
      }
      wrongs.push_back(wrong);
      both("\niRun=" + std::to_string(iRun) +
           " iTest=" + std::to_string(iTest) +
           " wrongOfThisTest=" + std::to_string(wrong) + "\n\n");
    }
    writePngGrey(dir + "/run" + std::to_string(iRun) + "_sheet.png", sheet.px);
  }
  double mean = 0;
  for (double w : wrongs) mean += w;
  mean /= wrongs.size();
  double var = 0;
  for (double w : wrongs) var += (w - mean) * (w - mean);
  var /= wrongs.size();
  std::ostringstream o;
  o << "\n\ndeviation=" << std::sqrt(var) / numClasses
    << " accuracy=" << 1 - mean / numClasses
    << "\ncpu seconds=" << pmf::cpuTime() - t0 << "\nsaved to " << dir << "\n";
  both(o.str());
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
