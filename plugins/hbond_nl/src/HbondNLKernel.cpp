/* -------------------------------------------------------------------------- *
 * Neighbour-list implementation of OpenMM's CustomHbondForce kernel.          *
 *                                                                            *
 * Derived from OpenMM 8.6.1,                                                  *
 * platforms/common/src/CommonCalcCustomHbondForceKernel.cpp                 *
 * (Portions copyright (c) 2008-2025 Stanford University and the Authors;     *
 * GNU Lesser General Public License v3 or later).  The code that turns the   *
 * energy expression into GPU code is unchanged; the pair search and execute()*
 * are new.  Distributed under the same license.                              *
 * -------------------------------------------------------------------------- */

#include "HbondNLKernel.h"
#include "HbondNLKernelSource.h"
#include "openmm/common/CommonKernelUtilities.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/ExpressionUtilities.h"
#include "openmm/Context.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/CustomHbondForceImpl.h"
#include "lepton/CustomFunction.h"
#include "lepton/ExpressionTreeNode.h"
#include "lepton/Operation.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>

using namespace HbondNLPlugin;
using namespace OpenMM;
using namespace std;
using namespace Lepton;

class HbondNLKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const CustomHbondForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        return true;
    }
    int getNumParticleGroups() {
        return force.getNumDonors()+force.getNumAcceptors()+force.getNumExclusions();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        int p1, p2, p3;
        thread_local static vector<double> parameters;
        if (index < force.getNumDonors()) {
            force.getDonorParameters(index, p1, p2, p3, parameters);
            particles.clear();
            particles.push_back(p1);
            if (p2 > -1)
                particles.push_back(p2);
            if (p3 > -1)
                particles.push_back(p3);
            return;
        }
        index -= force.getNumDonors();
        if (index < force.getNumAcceptors()) {
            force.getAcceptorParameters(index, p1, p2, p3, parameters);
            particles.clear();
            particles.push_back(p1);
            if (p2 > -1)
                particles.push_back(p2);
            if (p3 > -1)
                particles.push_back(p3);
            return;
        }
        index -= force.getNumAcceptors();
        int donor, acceptor;
        force.getExclusionParticles(index, donor, acceptor);
        particles.clear();
        force.getDonorParameters(donor, p1, p2, p3, parameters);
        particles.push_back(p1);
        if (p2 > -1)
            particles.push_back(p2);
        if (p3 > -1)
            particles.push_back(p3);
        force.getAcceptorParameters(acceptor, p1, p2, p3, parameters);
        particles.push_back(p1);
        if (p2 > -1)
            particles.push_back(p2);
        if (p3 > -1)
            particles.push_back(p3);
    }
    bool areGroupsIdentical(int group1, int group2) {
        int p1, p2, p3;
        thread_local static vector<double> params1, params2;
        if (group1 < force.getNumDonors() && group2 < force.getNumDonors()) {
            force.getDonorParameters(group1, p1, p2, p3, params1);
            force.getDonorParameters(group2, p1, p2, p3, params2);
            return (params1 == params2);
        }
        if (group1 < force.getNumDonors() || group2 < force.getNumDonors())
            return false;
        group1 -= force.getNumDonors();
        group2 -= force.getNumDonors();
        if (group1 < force.getNumAcceptors() && group2 < force.getNumAcceptors()) {
            force.getAcceptorParameters(group1, p1, p2, p3, params1);
            force.getAcceptorParameters(group2, p1, p2, p3, params2);
            return (params1 == params2);
        }
        if (group1 < force.getNumAcceptors() || group2 < force.getNumAcceptors())
            return false;
        return true;
    }
private:
    const CustomHbondForce& force;
};

HbondNLKernel::~HbondNLKernel() {
    ContextSelector selector(cc);
    if (donorParams != NULL)
        delete donorParams;
    if (acceptorParams != NULL)
        delete acceptorParams;
    if (stock != NULL)
        delete stock;
    if (verbose && numSteps > 0 && stock == NULL) {
        vector<int> statusVec;
        status.download(statusVec);
        numRebuilds = statusVec[3];
    }
    if (verbose && numSteps > 0)
        cerr << "[HbondNL] " << forceName << ": " << numSteps << " evaluations, " << numRebuilds << " list rebuilds ("
             << (numRebuilds > 0 ? (double) numSteps/numRebuilds : 0.0) << " evaluations per rebuild), "
             << maxNeighbors << " neighbour slots, " << cellCapacity << " cell slots" << endl;
}

static double envDouble(const char* name, double value) {
    const char* text = getenv(name);
    return (text == NULL || text[0] == 0 ? value : atof(text));
}

static void applyDonorAndAcceptorForces(stringstream& apply, int atom, const string& value, bool trim=true) {
    string forceNames[] = {"f1", "f2", "f3"};
    string toAdd = (trim ? "trimTo3("+value+")" : value);
    if (atom < 3)
        apply << "localData[tbx+index]." << forceNames[atom]<<" += "<<toAdd<<";\n";
    else
        apply << forceNames[atom-3]<<" += "<<toAdd<<";\n";
}

void HbondNLKernel::initialize(const System& system, const CustomHbondForce& force) {
    // Record the lists of donors and acceptors, and the parameters for each one.

    ContextSelector selector(cc);
    forceName = force.getName();
    verbose = (envDouble("HBONDNL_VERBOSE", 0) != 0);

    // Decide whether the neighbour list applies.  Everything it does not handle is
    // passed to the stock kernel, which is exact for those cases.

    string reason;
    double minPairs = envDouble("HBONDNL_MIN_PAIRS", 4.0e6);
    if (envDouble("HBONDNL_DISABLE", 0) != 0)
        reason = "disabled by HBONDNL_DISABLE";
    else if (force.getNonbondedMethod() != CustomHbondForce::CutoffPeriodic)
        reason = "not CutoffPeriodic";
    else if (cc.getBoxIsTriclinic())
        reason = "triclinic box";
    else if (cc.getNumContexts() > 1)
        reason = "more than one device";
    else if ((double) force.getNumDonors()*force.getNumAcceptors() < minPairs)
        reason = "fewer donor-acceptor pairs than HBONDNL_MIN_PAIRS";
    if (reason.size() > 0) {
        if (verbose)
            cerr << "[HbondNL] " << forceName << ": using the stock kernel (" << reason << ")" << endl;
        stock = new OpenMM::CommonCalcCustomHbondForceKernel(getName(), getPlatform(), cc, system);
        stock->initialize(system, force);
        return;
    }
    cutoff = force.getCutoffDistance();
    padding = envDouble("HBONDNL_PADDING", 0.2);
    if (padding <= 0)
        throw OpenMMException("HbondNL: HBONDNL_PADDING must be positive");

    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*force.getNumDonors()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*force.getNumDonors()/numContexts;
    numDonors = endIndex-startIndex;
    numAcceptors = force.getNumAcceptors();
    if (numDonors == 0 || numAcceptors == 0)
        return;
    int numParticles = system.getNumParticles();
    donors.initialize<mm_int4>(cc, numDonors, "customHbondDonors");
    acceptors.initialize<mm_int4>(cc, numAcceptors, "customHbondAcceptors");
    donorParams = new ComputeParameterSet(cc, force.getNumPerDonorParameters(), numDonors, "customHbondDonorParameters");
    acceptorParams = new ComputeParameterSet(cc, force.getNumPerAcceptorParameters(), numAcceptors, "customHbondAcceptorParameters");
    vector<vector<float> > donorParamVector(numDonors);
    vector<mm_int4> donorVector(numDonors);
    for (int i = 0; i < numDonors; i++) {
        vector<double> parameters;
        force.getDonorParameters(startIndex+i, donorVector[i].x, donorVector[i].y, donorVector[i].z, parameters);
        donorParamVector[i].resize(parameters.size());
        for (int j = 0; j < (int) parameters.size(); j++)
            donorParamVector[i][j] = (float) parameters[j];
    }
    donors.upload(donorVector);
    donorParams->setParameterValues(donorParamVector);
    vector<vector<float> > acceptorParamVector(numAcceptors);
    vector<mm_int4> acceptorVector(numAcceptors);
    for (int i = 0; i < numAcceptors; i++) {
        vector<double> parameters;
        force.getAcceptorParameters(i, acceptorVector[i].x, acceptorVector[i].y, acceptorVector[i].z, parameters);
        acceptorParamVector[i].resize(parameters.size());
        for (int j = 0; j < (int) parameters.size(); j++)
            acceptorParamVector[i][j] = (float) parameters[j];
    }
    acceptors.upload(acceptorVector);
    acceptorParams->setParameterValues(acceptorParamVector);
    info = new ForceInfo(force);
    cc.addForce(info);

    // Create the arrays used by the neighbour list.

    int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    refDonorPos.initialize(cc, numDonors, 4*elementSize, "hbondNLRefDonorPos");
    refAcceptorPos.initialize(cc, numAcceptors, 4*elementSize, "hbondNLRefAcceptorPos");
    status.initialize<int>(cc, 4, "hbondNLStatus");
    vector<int> zeros(4, 0);
    status.upload(zeros);
    cellCapacity = max(1, (int) envDouble("HBONDNL_INITIAL_CELL_CAPACITY", 16));
    maxNeighbors = max(1, (int) envDouble("HBONDNL_INITIAL_NEIGHBORS", 32));
    checkInterval = max(1, (int) envDouble("HBONDNL_CHECK_INTERVAL", 128));
    numCells = 1;
    cellCount.initialize<int>(cc, numCells, "hbondNLCellCount");
    cellAcceptors.initialize<int>(cc, numCells*cellCapacity, "hbondNLCellAcceptors");
    neighborCount.initialize<int>(cc, numDonors, "hbondNLNeighborCount");
    neighbors.initialize<int>(cc, (size_t) numDonors*maxNeighbors, "hbondNLNeighbors");
    lastBox[0] = lastBox[1] = lastBox[2] = -1.0;
    forceRebuild = true;

    // Record exclusions.

    vector<mm_int4> donorExclusionVector(numDonors, mm_int4(-1, -1, -1, -1));
    vector<mm_int4> acceptorExclusionVector(numAcceptors, mm_int4(-1, -1, -1, -1));
    for (int i = 0; i < force.getNumExclusions(); i++) {
        int donor, acceptor;
        force.getExclusionParticles(i, donor, acceptor);
        if (donor < startIndex || donor >= endIndex)
            continue;
        donor -= startIndex;
        if (donorExclusionVector[donor].x == -1)
            donorExclusionVector[donor].x = acceptor;
        else if (donorExclusionVector[donor].y == -1)
            donorExclusionVector[donor].y = acceptor;
        else if (donorExclusionVector[donor].z == -1)
            donorExclusionVector[donor].z = acceptor;
        else if (donorExclusionVector[donor].w == -1)
            donorExclusionVector[donor].w = acceptor;
        else
            throw OpenMMException("CustomHbondForce: this platform does not support more than four exclusions per donor");
        if (acceptorExclusionVector[acceptor].x == -1)
            acceptorExclusionVector[acceptor].x = donor;
        else if (acceptorExclusionVector[acceptor].y == -1)
            acceptorExclusionVector[acceptor].y = donor;
        else if (acceptorExclusionVector[acceptor].z == -1)
            acceptorExclusionVector[acceptor].z = donor;
        else if (acceptorExclusionVector[acceptor].w == -1)
            acceptorExclusionVector[acceptor].w = donor;
        else
            throw OpenMMException("CustomHbondForce: this platform does not support more than four exclusions per acceptor");
    }
    donorExclusions.initialize<mm_int4>(cc, numDonors, "customHbondDonorExclusions");
    acceptorExclusions.initialize<mm_int4>(cc, numAcceptors, "customHbondAcceptorExclusions");
    donorExclusions.upload(donorExclusionVector);
    acceptorExclusions.upload(acceptorExclusionVector);

    // Record the tabulated functions.

    map<string, Lepton::CustomFunction*> functions;
    vector<pair<string, string> > functionDefinitions;
    vector<const TabulatedFunction*> functionList;
    stringstream tableArgs;
    tabulatedFunctionArrays.resize(force.getNumTabulatedFunctions());
    for (int i = 0; i < force.getNumTabulatedFunctions(); i++) {
        functionList.push_back(&force.getTabulatedFunction(i));
        string name = force.getTabulatedFunctionName(i);
        tabulatedFunctionUpdateCount[name] = force.getTabulatedFunction(i).getUpdateCount();
        string arrayName = "table"+cc.intToString(i);
        functionDefinitions.push_back(make_pair(name, arrayName));
        functions[name] = cc.getExpressionUtilities().getFunctionPlaceholder(force.getTabulatedFunction(i));
        int width;
        vector<float> f = cc.getExpressionUtilities().computeFunctionCoefficients(force.getTabulatedFunction(i), width);
        tabulatedFunctionArrays[i].initialize<float>(cc, f.size(), "TabulatedFunction");
        tabulatedFunctionArrays[i].upload(f);
        tableArgs << ", GLOBAL const float";
        if (width > 1)
            tableArgs << width;
        tableArgs << "* RESTRICT " << arrayName;
    }

    // Record information about parameters.

    map<string, string> variables;
    for (int i = 0; i < force.getNumPerDonorParameters(); i++) {
        const string& name = force.getPerDonorParameterName(i);
        variables[name] = "donorParams"+donorParams->getParameterSuffix(i);
    }
    for (int i = 0; i < force.getNumPerAcceptorParameters(); i++) {
        const string& name = force.getPerAcceptorParameterName(i);
        variables[name] = "acceptorParams"+acceptorParams->getParameterSuffix(i);
    }
    for (int i = 0; i < force.getNumGlobalParameters(); i++) {
        const string& name = force.getGlobalParameterName(i);
        int index = cc.registerGlobalParam(name);
        variables[name] = "globals["+cc.intToString(index)+"]";
    }
    needGlobalParams = (force.getNumGlobalParameters() > 0);

    // Now to generate the kernel.  First, it needs to calculate all distances, angles,
    // and dihedrals the expression depends on.

    map<string, vector<int> > distances;
    map<string, vector<int> > angles;
    map<string, vector<int> > dihedrals;
    Lepton::ParsedExpression energyExpression = CustomHbondForceImpl::prepareExpression(force, functions, distances, angles, dihedrals);
    map<string, Lepton::ParsedExpression> forceExpressions;
    set<string> computedDeltas;
    computedDeltas.insert("D1A1");
    string atomNames[] = {"A1", "A2", "A3", "D1", "D2", "D3"};
    string atomNamesLower[] = {"a1", "a2", "a3", "d1", "d2", "d3"};
    stringstream compute, extraArgs;
    int index = 0;
    for (auto& distance : distances) {
        const vector<int>& atoms = distance.second;
        string deltaName = atomNames[atoms[0]]+atomNames[atoms[1]];
        if (computedDeltas.count(deltaName) == 0) {
            compute << "real4 delta"+deltaName+" = delta("+atomNamesLower[atoms[0]]+", "+atomNamesLower[atoms[1]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName);
        }
        compute << "real r_"+deltaName+" = SQRT(delta"+deltaName+".w);\n";
        variables[distance.first] = "r_"+deltaName;
        forceExpressions["real dEdDistance"+cc.intToString(index)+" = "] = energyExpression.differentiate(distance.first).optimize();
        index++;
    }
    index = 0;
    for (auto& angle : angles) {
        const vector<int>& atoms = angle.second;
        string deltaName1 = atomNames[atoms[1]]+atomNames[atoms[0]];
        string deltaName2 = atomNames[atoms[1]]+atomNames[atoms[2]];
        string angleName = "angle_"+atomNames[atoms[0]]+atomNames[atoms[1]]+atomNames[atoms[2]];
        if (computedDeltas.count(deltaName1) == 0) {
            compute << "real4 delta"+deltaName1+" = delta("+atomNamesLower[atoms[1]]+", "+atomNamesLower[atoms[0]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName1);
        }
        if (computedDeltas.count(deltaName2) == 0) {
            compute << "real4 delta"+deltaName2+" = delta("+atomNamesLower[atoms[1]]+", "+atomNamesLower[atoms[2]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName2);
        }
        compute << "real "+angleName+" = computeAngle(delta"+deltaName1+", delta"+deltaName2+");\n";
        variables[angle.first] = angleName;
        forceExpressions["real dEdAngle"+cc.intToString(index)+" = "] = energyExpression.differentiate(angle.first).optimize();
        index++;
    }
    index = 0;
    for (auto& dihedral : dihedrals) {
        const vector<int>& atoms = dihedral.second;
        string deltaName1 = atomNames[atoms[0]]+atomNames[atoms[1]];
        string deltaName2 = atomNames[atoms[2]]+atomNames[atoms[1]];
        string deltaName3 = atomNames[atoms[2]]+atomNames[atoms[3]];
        string crossName1 = "cross_"+deltaName1+"_"+deltaName2;
        string crossName2 = "cross_"+deltaName2+"_"+deltaName3;
        string dihedralName = "dihedral_"+atomNames[atoms[0]]+atomNames[atoms[1]]+atomNames[atoms[2]]+atomNames[atoms[3]];
        if (computedDeltas.count(deltaName1) == 0) {
            compute << "real4 delta"+deltaName1+" = delta("+atomNamesLower[atoms[0]]+", "+atomNamesLower[atoms[1]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName1);
        }
        if (computedDeltas.count(deltaName2) == 0) {
            compute << "real4 delta"+deltaName2+" = delta("+atomNamesLower[atoms[2]]+", "+atomNamesLower[atoms[1]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName2);
        }
        if (computedDeltas.count(deltaName3) == 0) {
            compute << "real4 delta"+deltaName3+" = delta("+atomNamesLower[atoms[2]]+", "+atomNamesLower[atoms[3]]+", periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);\n";
            computedDeltas.insert(deltaName3);
        }
        compute << "real4 "+crossName1+" = computeCross(delta"+deltaName1+", delta"+deltaName2+");\n";
        compute << "real4 "+crossName2+" = computeCross(delta"+deltaName2+", delta"+deltaName3+");\n";
        compute << "real "+dihedralName+" = computeAngle("+crossName1+", "+crossName2+");\n";
        compute << dihedralName+" *= (delta"+deltaName1+".x*"+crossName2+".x + delta"+deltaName1+".y*"+crossName2+".y + delta"+deltaName1+".z*"+crossName2+".z < 0 ? -1 : 1);\n";
        variables[dihedral.first] = dihedralName;
        forceExpressions["real dEdDihedral"+cc.intToString(index)+" = "] = energyExpression.differentiate(dihedral.first).optimize();
        index++;
    }

    // Next it needs to load parameters from global memory.

    if (force.getNumGlobalParameters() > 0)
        extraArgs << ", GLOBAL const real* RESTRICT globals";
    for (int i = 0; i < (int) donorParams->getParameterInfos().size(); i++) {
        ComputeParameterInfo& parameter = donorParams->getParameterInfos()[i];
        extraArgs << ", GLOBAL const "+parameter.getType()+"* RESTRICT donor"+parameter.getName();
        compute << parameter.getType()+" donorParams"+cc.intToString(i+1)+" = donor"+parameter.getName()+"[donorIndex];\n";
    }
    for (int i = 0; i < (int) acceptorParams->getParameterInfos().size(); i++) {
        ComputeParameterInfo& parameter = acceptorParams->getParameterInfos()[i];
        extraArgs << ", GLOBAL const "+parameter.getType()+"* RESTRICT acceptor"+parameter.getName();
        compute << parameter.getType()+" acceptorParams"+cc.intToString(i+1)+" = acceptor"+parameter.getName()+"[acceptorIndex];\n";
    }

    // Now evaluate the expressions.

    forceExpressions["energy += "] = energyExpression;
    compute << cc.getExpressionUtilities().createExpressions(forceExpressions, variables, functionList, functionDefinitions, "temp");

    // Finally, apply forces to atoms.

    index = 0;
    for (auto& distance : distances) {
        const vector<int>& atoms = distance.second;
        string deltaName = atomNames[atoms[0]]+atomNames[atoms[1]];
        string value = "(dEdDistance"+cc.intToString(index)+"/r_"+deltaName+")*delta"+deltaName;
        applyDonorAndAcceptorForces(compute, atoms[0], "-"+value);
        applyDonorAndAcceptorForces(compute, atoms[1], value);
        index++;
    }
    index = 0;
    for (auto& angle : angles) {
        const vector<int>& atoms = angle.second;
        string deltaName1 = atomNames[atoms[1]]+atomNames[atoms[0]];
        string deltaName2 = atomNames[atoms[1]]+atomNames[atoms[2]];
        compute << "{\n";
        compute << "real3 crossProd = trimTo3(cross(delta"+deltaName2+", delta"+deltaName1+"));\n";
        compute << "real lengthCross = max(SQRT(dot(crossProd,crossProd)), (real) 1e-6f);\n";
        compute << "real3 deltaCross0 = -cross(trimTo3(delta"+deltaName1+"), crossProd)*dEdAngle"+cc.intToString(index)+"/(delta"+deltaName1+".w*lengthCross);\n";
        compute << "real3 deltaCross2 = cross(trimTo3(delta"+deltaName2+"), crossProd)*dEdAngle"+cc.intToString(index)+"/(delta"+deltaName2+".w*lengthCross);\n";
        compute << "real3 deltaCross1 = -(deltaCross0+deltaCross2);\n";
        applyDonorAndAcceptorForces(compute, atoms[0], "deltaCross0", false);
        applyDonorAndAcceptorForces(compute, atoms[1], "deltaCross1", false);
        applyDonorAndAcceptorForces(compute, atoms[2], "deltaCross2", false);
        compute << "}\n";
        index++;
    }
    index = 0;
    for (auto& dihedral : dihedrals) {
        const vector<int>& atoms = dihedral.second;
        string deltaName1 = atomNames[atoms[0]]+atomNames[atoms[1]];
        string deltaName2 = atomNames[atoms[2]]+atomNames[atoms[1]];
        string deltaName3 = atomNames[atoms[2]]+atomNames[atoms[3]];
        string crossName1 = "cross_"+deltaName1+"_"+deltaName2;
        string crossName2 = "cross_"+deltaName2+"_"+deltaName3;
        compute << "{\n";
        compute << "real r = SQRT(delta"+deltaName2+".w);\n";
        compute << "real4 ff;\n";
        compute << "ff.x = (-dEdDihedral"+cc.intToString(index)+"*r)/"+crossName1+".w;\n";
        compute << "ff.y = (delta"+deltaName1+".x*delta"+deltaName2+".x + delta"+deltaName1+".y*delta"+deltaName2+".y + delta"+deltaName1+".z*delta"+deltaName2+".z)/delta"+deltaName2+".w;\n";
        compute << "ff.z = (delta"+deltaName3+".x*delta"+deltaName2+".x + delta"+deltaName3+".y*delta"+deltaName2+".y + delta"+deltaName3+".z*delta"+deltaName2+".z)/delta"+deltaName2+".w;\n";
        compute << "ff.w = (dEdDihedral"+cc.intToString(index)+"*r)/"+crossName2+".w;\n";
        compute << "real4 internalF0 = ff.x*"+crossName1+";\n";
        compute << "real4 internalF3 = ff.w*"+crossName2+";\n";
        compute << "real4 s = ff.y*internalF0 - ff.z*internalF3;\n";
        applyDonorAndAcceptorForces(compute, atoms[0], "internalF0");
        applyDonorAndAcceptorForces(compute, atoms[1], "s-internalF0");
        applyDonorAndAcceptorForces(compute, atoms[2], "-s-internalF3");
        applyDonorAndAcceptorForces(compute, atoms[3], "internalF3");
        compute << "}\n";
        index++;
    }

    // Generate the kernels.

    map<string, string> replacements;
    replacements["COMPUTE_FORCE"] = compute.str();
    replacements["PARAMETER_ARGUMENTS"] = extraArgs.str()+tableArgs.str();
    map<string, string> defines;
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["NUM_DONORS"] = cc.intToString(numDonors);
    defines["NUM_ACCEPTORS"] = cc.intToString(numAcceptors);
    defines["M_PI"] = cc.doubleToString(M_PI);
    defines["USE_CUTOFF"] = "1";
    defines["USE_PERIODIC"] = "1";
    defines["CUTOFF_SQUARED"] = cc.doubleToString(cutoff*cutoff);
    defines["LIST_CUTOFF_SQUARED"] = cc.doubleToString((cutoff+padding)*(cutoff+padding));
    defines["MAX_DISPLACEMENT_SQUARED"] = cc.doubleToString(0.25*padding*padding);
    if (force.getNumExclusions() > 0)
        defines["USE_EXCLUSIONS"] = "1";
    ComputeProgram program = cc.compileProgram(cc.replaceStrings(HBONDNL_KERNEL_SOURCE, replacements), defines);
    checkKernel = program->createKernel("checkDisplacement");
    clearKernel = program->createKernel("clearCells");
    assignKernel = program->createKernel("assignCells");
    buildKernel = program->createKernel("buildNeighborList");
    forceKernel = program->createKernel("computeHbondForces");
    if (verbose)
        cerr << "[HbondNL] " << forceName << ": neighbour list for " << numDonors << " donors, " << numAcceptors
             << " acceptors, cutoff " << cutoff << " nm, padding " << padding << " nm" << endl;
}

void HbondNLKernel::chooseGrid() {
    // Each cell is at least one padded cutoff wide; a dimension too short for three
    // such cells is treated as a single cell.

    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    double box[3] = {a[0], b[1], c[2]};
    double listCutoff = cutoff+padding;
    const double maxCells = 2.0e6;
    double total = 1.0;
    for (int i = 0; i < 3; i++) {
        int n = (int) floor(box[i]/listCutoff);
        gridSize[i] = (n < 3 ? 1 : n);
        total *= gridSize[i];
        lastBox[i] = box[i];
    }
    while (total > maxCells) {
        int largest = 0;
        for (int i = 1; i < 3; i++)
            if (gridSize[i] > gridSize[largest])
                largest = i;
        if (gridSize[largest] <= 3)
            break;
        total /= gridSize[largest];
        gridSize[largest] = max(3, (int) (gridSize[largest]*0.9));
        total *= gridSize[largest];
    }
    numCells = gridSize[0]*gridSize[1]*gridSize[2];
    if (cellCount.getSize() < numCells)
        cellCount.resize(numCells);
    if (cellAcceptors.getSize() < (size_t) numCells*cellCapacity)
        cellAcceptors.resize((size_t) numCells*cellCapacity);
}

double HbondNLKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    if (stock != NULL)
        return stock->execute(context, includeForces, includeEnergy);
    if (numDonors == 0 || numAcceptors == 0)
        return 0.0;
    ContextSelector selector(cc);
    if (!hasInitializedKernel) {
        hasInitializedKernel = true;
        checkKernel->addArg(cc.getPosq());
        checkKernel->addArg(donors);
        checkKernel->addArg(acceptors);
        checkKernel->addArg(refDonorPos);
        checkKernel->addArg(refAcceptorPos);
        checkKernel->addArg(status);
        for (int i = 0; i < 5; i++)
            checkKernel->addArg(); // Periodic box arguments are set when the kernel is executed.
        checkKernel->addArg(0); // Whether the host asks for a rebuild.
        clearKernel->addArg(cellCount);
        clearKernel->addArg(status);
        clearKernel->addArg(numCells);
        assignKernel->addArg(cc.getPosq());
        assignKernel->addArg(acceptors);
        assignKernel->addArg(refAcceptorPos);
        assignKernel->addArg(cellCount);
        assignKernel->addArg(cellAcceptors);
        assignKernel->addArg(status);
        assignKernel->addArg(); // Inverse box size.
        for (int i = 0; i < 4; i++)
            assignKernel->addArg(0); // Grid size and cell capacity.
        buildKernel->addArg(cc.getPosq());
        buildKernel->addArg(donors);
        buildKernel->addArg(donorExclusions);
        buildKernel->addArg(acceptors);
        buildKernel->addArg(refDonorPos);
        buildKernel->addArg(cellCount);
        buildKernel->addArg(cellAcceptors);
        buildKernel->addArg(neighborCount);
        buildKernel->addArg(neighbors);
        buildKernel->addArg(status);
        for (int i = 0; i < 5; i++)
            buildKernel->addArg(); // Periodic box arguments.
        for (int i = 0; i < 5; i++)
            buildKernel->addArg(0); // Grid size, cell capacity, and neighbour capacity.
        forceKernel->addArg(cc.getLongForceBuffer());
        forceKernel->addArg(cc.getEnergyBuffer());
        forceKernel->addArg(cc.getPosq());
        forceKernel->addArg(donors);
        forceKernel->addArg(acceptors);
        forceKernel->addArg(neighborCount);
        forceKernel->addArg(neighbors);
        for (int i = 0; i < 5; i++)
            forceKernel->addArg(); // Periodic box arguments.
        forceKernel->addArg(maxNeighbors);
        forceKernel->addArg(status);
        forceKernel->addArg(donorExclusions);
        if (needGlobalParams)
            forceKernel->addArg(cc.getGlobalParamValues());
        for (auto& parameter : donorParams->getParameterInfos())
            forceKernel->addArg(parameter.getArray());
        for (auto& parameter : acceptorParams->getParameterInfos())
            forceKernel->addArg(parameter.getArray());
        for (auto& function : tabulatedFunctionArrays)
            forceKernel->addArg(function);
    }

    // The host only decides what it can know without reading from the device: a box
    // change, or arrays it has just enlarged, forces a rebuild.  Whether atoms have
    // moved too far is decided on the device by the check kernel, and the rebuild
    // kernels return at once when no rebuild is needed.

    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    if (a[1] != 0.0 || a[2] != 0.0 || b[0] != 0.0 || b[2] != 0.0 || c[0] != 0.0 || c[1] != 0.0)
        throw OpenMMException("HbondNL: the periodic box has become triclinic; set HBONDNL_DISABLE=1 for this run");
    if (a[0] != lastBox[0] || b[1] != lastBox[1] || c[2] != lastBox[2]) {
        chooseGrid();
        forceRebuild = true;
    }
    setPeriodicBoxArgs(cc, checkKernel, 6);
    checkKernel->setArg(11, forceRebuild ? 1 : 0);
    checkKernel->execute(numDonors+numAcceptors);
    forceRebuild = false;
    clearKernel->setArg(0, cellCount);
    clearKernel->setArg(2, numCells);
    clearKernel->execute(numCells);
    assignKernel->setArg(3, cellCount);
    assignKernel->setArg(4, cellAcceptors);
    if (cc.getUseDoublePrecision())
        assignKernel->setArg(6, mm_double4(1.0/lastBox[0], 1.0/lastBox[1], 1.0/lastBox[2], 0.0));
    else
        assignKernel->setArg(6, mm_float4((float) (1.0/lastBox[0]), (float) (1.0/lastBox[1]), (float) (1.0/lastBox[2]), 0.0f));
    assignKernel->setArg(7, gridSize[0]);
    assignKernel->setArg(8, gridSize[1]);
    assignKernel->setArg(9, gridSize[2]);
    assignKernel->setArg(10, cellCapacity);
    assignKernel->execute(numAcceptors);
    buildKernel->setArg(5, cellCount);
    buildKernel->setArg(6, cellAcceptors);
    buildKernel->setArg(8, neighbors);
    setPeriodicBoxArgs(cc, buildKernel, 10);
    buildKernel->setArg(15, gridSize[0]);
    buildKernel->setArg(16, gridSize[1]);
    buildKernel->setArg(17, gridSize[2]);
    buildKernel->setArg(18, cellCapacity);
    buildKernel->setArg(19, maxNeighbors);
    buildKernel->execute(numDonors);

    // Compute the forces.

    forceKernel->setArg(6, neighbors);
    setPeriodicBoxArgs(cc, forceKernel, 7);
    forceKernel->setArg(12, maxNeighbors);
    forceKernel->execute(numDonors);
    numSteps++;

    // Every so often (and on the first few evaluations) read the status back to see
    // whether a rebuild overflowed.  The forces were still exact, because the force
    // kernel then loops over all acceptors, but that is slow, so enlarge the arrays
    // and rebuild on the next evaluation.

    if (numSteps <= 4 || numSteps%checkInterval == 0) {
        vector<int> statusVec;
        status.download(statusVec);
        numRebuilds = statusVec[3];
        if (statusVec[1] != 0 && cellCapacity < numAcceptors) {
            cellCapacity = min(2*cellCapacity, numAcceptors);
            cellAcceptors.resize((size_t) numCells*cellCapacity);
            forceRebuild = true;
        }
        if (statusVec[2] != 0 && maxNeighbors < numAcceptors) {
            maxNeighbors = min(2*maxNeighbors, numAcceptors);
            neighbors.resize((size_t) numDonors*maxNeighbors);
            forceRebuild = true;
        }
    }
    return 0.0;
}

void HbondNLKernel::copyParametersToContext(ContextImpl& context, const CustomHbondForce& force) {
    if (stock != NULL) {
        stock->copyParametersToContext(context, force);
        return;
    }
    ContextSelector selector(cc);
    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*force.getNumDonors()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*force.getNumDonors()/numContexts;
    if (numDonors != endIndex-startIndex)
        throw OpenMMException("updateParametersInContext: The number of donors has changed");
    if (numAcceptors != force.getNumAcceptors())
        throw OpenMMException("updateParametersInContext: The number of acceptors has changed");

    // Record the per-donor parameters.

    if (numDonors > 0) {
        vector<vector<float> > donorParamVector(numDonors);
        vector<double> parameters;
        for (int i = 0; i < numDonors; i++) {
            int d1, d2, d3;
            force.getDonorParameters(startIndex+i, d1, d2, d3, parameters);
            donorParamVector[i].resize(parameters.size());
            for (int j = 0; j < (int) parameters.size(); j++)
                donorParamVector[i][j] = (float) parameters[j];
        }
        donorParams->setParameterValues(donorParamVector);
    }

    // Record the per-acceptor parameters.

    if (numAcceptors > 0) {
        vector<vector<float> > acceptorParamVector(numAcceptors);
        vector<double> parameters;
        for (int i = 0; i < numAcceptors; i++) {
            int a1, a2, a3;
            force.getAcceptorParameters(i, a1, a2, a3, parameters);
            acceptorParamVector[i].resize(parameters.size());
            for (int j = 0; j < (int) parameters.size(); j++)
                acceptorParamVector[i][j] = (float) parameters[j];
        }
        acceptorParams->setParameterValues(acceptorParamVector);
    }

    // See if any tabulated functions have changed.

    for (int i = 0; i < force.getNumTabulatedFunctions(); i++) {
        string name = force.getTabulatedFunctionName(i);
        if (force.getTabulatedFunction(i).getUpdateCount() != tabulatedFunctionUpdateCount[name]) {
            tabulatedFunctionUpdateCount[name] = force.getTabulatedFunction(i).getUpdateCount();
            int width;
            vector<float> f = cc.getExpressionUtilities().computeFunctionCoefficients(force.getTabulatedFunction(i), width);
            tabulatedFunctionArrays[i].upload(f);
        }
    }

    // Mark that the current reordering may be invalid.

    if (info != NULL)
        cc.invalidateMolecules(info, false, true);
}
