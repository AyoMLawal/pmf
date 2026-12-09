# PMF in C++

A C++17 port of **Procedural Model Fitting** (Zhang et al., *Robust procedural model
fitting with a new geometric similarity estimator*, Pattern Recognition 85, 2019),
from the MATLAB code at https://github.com/zhangzongliang/pmf (commit `e1bb8d4`).

All three experiments of the original are ported:

| MATLAB entry point | C++ program | What it does |
|---|---|---|
| `fit_cylinder.m` | `fit_cylinder` | fits a partial cylinder (7 parameters) to the Semantic3D D7 cloud, or to synthetic data |
| `fit_building.m` | `fit_building` | fits an 18-parameter facade grammar (floors, windows, arched doors) to the SCSC D11 cloud |
| `fit_character.m` | `fit_character` | one-shot MNIST / noisy-MNIST classification: BPL parses one training digit per class, PMF explains each test digit with every class model |

## Requirements

C++17 Compiler | CMake ≥ 3.16 | libpng


## Build Instructions
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Data

1. Unzip `data.zip` from the original repository and run the programs from that
repository's root or pass `--root DIR`. 

2. The character model also needs the BPL library exported to a flat file once:

```sh
python3 tools/export_bpl_library.py /path/to/pmf data/bpl_library.bin   # numpy + scipy
cp data/bpl_library.bin /path/to/pmf/data/
```

3. `library.mat` stores a MATLAB classdef object, which no standard reader can load

4. `tools/matmcos.py` decodes MATLAB's undocumented object subsystem with numpy alone.

## Run

```sh
cd /path/to/pmf
fit_cylinder                       # real D7 data, 3 wall-clock hours (MATLAB used 3 CPU-hours)
fit_cylinder --imperfection gross --intensity 1 --time-tol 600
fit_building --time-tol 7200       # MATLAB default is 72000 CPU seconds; --time-tol is wall-clock here
fit_building --theta 23.29,7.61,... # render 18 given parameters to PLY, no search
fit_character                      # bg_noise / intensity 1, quick-evaluation settings
fit_character --imperfection perfect --num-runs 5
fit_character --iteration-tol 1000 --fast-training 0 --num-runs 50   # the paper's settings
```

## Thread Limited Multi-Thread Runs
```sh
OMP_NUM_THREADS=1 ./build/fit_cylinder [OPTIONS]
OMP_NUM_THREADS=8 ./build/fit_cylinder [OPTIONS]
```

Every program accepts `--help`, `--seed N` and `--quiet`. 

Outputs go to `output/<model>/...` in the same folders the MATLAB scripts use:

- Geometric Model Outputs:
   1. `result.txt` (configuration, best score and parameters)
   2. `evolution.csv` (every improvement: CPU time, evaluations, score, parameters)
   3. `data.ply`, `model_points.ply`, and `model_mesh.ply` for the building facade 
- MNST Character Outputs: 
   1. `result.txt` (training parses, every score and the accuracy)
   2. `run1_sheet.png` (per class: training digit, its BPL parse, test digit and the winning fit).

## Layout

```
include/pmf/      common.hpp, kdtree.hpp, ply.hpp     utilities (k-d tree, PLY I/O, grid averaging)
                  rule.hpp, geomodeler.hpp            shape grammar core, cuckoo search, WMM estimator
src/models/       cylinder.hpp, building.hpp          the two procedural models
include/pmf/bpl/  core, image, motor, parse, charmodeler   BPL character model + 2-D modeler
src/bpl/          core.cpp     numerics, B-splines, Library
                  image.cpp    imread, imresize (bicubic), bwmorph fill/thin/endpoints, labelling
                  motor.cpp    strokes, relations, render_image, CPD scores, scoreMP, argmax_relations
                  skeleton.cpp thinning graph, trace_graph, UGraph cleaning
                  bottomup.cpp random walks, csaps, SearchSubStk, sequence_to_MP, parse selection
                  search.cpp   SearchForParse, argmax_fit_type, split/merge, fit_motorprograms
                  charmodeler.cpp  modelToTheta / thetaToModel, image WMM score, cuckoo search
apps/             fit_cylinder, fit_building, fit_character, bpl_check (single-image diagnostic)
tools/            matmcos.py, export_bpl_library.py, plot_fit.py
```

## Results

The algorithms follow the MATLAB code line by line. Defaults match the MATLAB scripts.

The mesh is written as triangles (concave outlines such as the arches are ear-clipped), and every triangle is written in both windings (double-sided), so it displays completely in viewers that fan-fill polygons or hide back faces, such as macOS Preview or Meshy.

`tools/plot_fit.py DIR out.png` draws data against model. These files are also rewritten whenever the search improves (at most every 30 wall-clock seconds), so a run that is stopped early keeps its best model. 

`--max-evals N` with a fixed `--seed` reproduces a run exactly, whatever the machine load.

## Differences
1. **Random numbers.** MATLAB's generator streams cannot be reproduced, so runs are
   statistically equivalent rather than bit-identical. Use `--seed` for repeatable runs.
2. **Plots** (`pcshow`, `patch`, `imshow`) are replaced by PLY and PNG output files.
3. **Failed assertions.** Where MATLAB would stop the whole run on an `assert` or an
   index error while scoring a candidate model, the port rejects that candidate and
   counts it (`invalidCandidates` in `result.txt`). None occurred in the test runs.
4. **Type-level MCMC is not run.** `fit_motorprograms` samples 200 type-level MCMC steps,
   but those steps only change type-level variables. `MotorProgramFit` (and so PMF)
   reads only token-level parameters of the first sample, which the chain never changes.
   Skipping the chain gives the same model and saves most of the training time.
5. **`fmincon`** (used by BPL only when `--fast-training 0`) is replaced by a projected
   BFGS with forward-difference gradients and the same tolerances (TolFun 1e-4,
   100·n function evaluations). The active-set path itself cannot be reproduced exactly.
6. **`bwmorph(...,'endpoints')`** treats a pixel as an end point if it has one neighbour,
   or two neighbours that touch each other. With the one-neighbour rule alone,
   `trace_graph` hits "no neighbors to continue path" on about 5% of the MNIST training
   digits (22 of 400), which the original evidently never did. If a dead end still
   occurs, it becomes a new graph node instead of an error.
7. **`UGraph.clean_skeleton`** loops over cluster labels up to the largest label, not
   the number of distinct labels, which avoids a possible endless loop.
8. **`Modeler.setModel`** copies the model before `modelToTheta` fills in missing
   sub-stroke angles, so in MATLAB a stroke created by a merge (only possible with
   `--fast-training 0`) would shift the parameter vector by its missing angles. The port
   fills the angles first, so every parameter lands where `modelToTheta` intended.
9. Toolbox functions are re-implemented from their documented behaviour: `imresize`
   (bicubic with antialiasing, uint8 rounding per pass, logical inputs thresholded at
   128), `bwmorph` thin (Lam–Lee–Suen, as in the MATLAB documentation), `pcdownsample`
   gridAverage (grid anchored at the cloud minimum), `csaps` at the data sites,
   `fspecial('gaussian')`, `hist3`, `mnrnd`, `perms`, `randperm`, and `dir` ordering
   (ASCII sort).

Licenses: the original PMF code is MIT; the BPL code and the cuckoo search code keep
their own licenses, and so do the datasets (see the original repository).
