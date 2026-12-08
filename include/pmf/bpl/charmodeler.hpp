// Port of modeler/@Modeler (the 2-D image modeler used for characters):
// Modeler.m, modelToTheta.m, thetaToModel.m, setModel.m, cuckooSearch.m and
// runTesting.m, plus MotorProgramFit construction.
#pragma once

#include "pmf/bpl/parse.hpp"
#include "pmf/kdtree.hpp"

namespace pmf::bpl {

struct CharArgs {
    double lambda = 2.0;
    long iterationTol = 50;
    double maxInk = 6, maxGlobalShift = 60, maxLocalShift = 2.5, maxGlobalScale = 1.5, maxLocalScale = 1.1;
    double maxGlobalRotation = 90, maxLocalRotation = 20;  // degrees
    double control = 5;
};

// MotorProgramFit(samples): token-level copy of a fitted motor program.
MotorProgram motorProgramFit(const MotorProgram& anchor);

class CharModeler {
public:
    explicit CharModeler(const CharArgs& a);
    void setData(const BImg& test);           // Modeler.setData
    void setModel(const MotorProgram& train); // Modeler.setModel
    void fitting();                           // iterationTol *= #variables; cuckooSearch
    double computeScore(const std::vector<double>& theta);

    std::vector<double> trainTheta, lb, ub, bestTheta;
    std::vector<std::string> desc;
    std::vector<int> variables;
    double trainScore = 0, bestScore = -1, time = 0;
    long evaluations = 0;
    MotorProgram trainModel, tempModel, bestModel;

private:
    void modelToTheta(MotorProgram& M);
    void thetaToModel(const std::vector<double>& theta, MotorProgram& M) const;
    void cuckooSearch();

    double lambda_, maxInk_, maxGlobalShift_, maxLocalShift_, maxGlobalScale_, maxLocalScale_;
    double maxGlobalRotation_, maxLocalRotation_, control_;
    long iterationTol_;
    KDTree tree_;
};

}  // namespace pmf::bpl
