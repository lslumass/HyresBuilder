#ifndef HBONDNL_KERNEL_H_
#define HBONDNL_KERNEL_H_

/* -------------------------------------------------------------------------- *
 * Neighbour-list implementation of OpenMM's CustomHbondForce kernel.          *
 *                                                                            *
 * Derived from OpenMM 8.6.1, platforms/common CommonCalcCustomHbondForceKernel*
 * (Portions copyright (c) 2008-2025 Stanford University and the Authors;     *
 * GNU Lesser General Public License v3 or later).  This file and the rest of *
 * the plugin are distributed under the same license.                         *
 * -------------------------------------------------------------------------- */

#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeParameterSet.h"
#include "openmm/common/CommonCalcCustomHbondForceKernel.h"
#include "openmm/Platform.h"
#include "openmm/kernels.h"
#include <map>
#include <string>
#include <vector>

namespace HbondNLPlugin {

/**
 * Computes a CustomHbondForce exactly as the stock kernel does, but loops over a
 * donor-acceptor neighbour list instead of over all donor-block x acceptor-block
 * pairs.  The list is built on a cell grid, with padding added to the cutoff, and is
 * rebuilt only when a donor or acceptor first atom has moved more than half the
 * padding (or the box has changed).  The decision to rebuild is taken on the device,
 * so an ordinary step reads nothing back from the GPU.
 *
 * Cases the list does not handle (no cutoff, non-periodic cutoff, triclinic boxes,
 * and small systems where the stock loop is already cheap) are passed to the stock
 * kernel unchanged.
 */
class HbondNLKernel : public OpenMM::CalcCustomHbondForceKernel {
public:
    HbondNLKernel(std::string name, const OpenMM::Platform& platform, OpenMM::ComputeContext& cc, const OpenMM::System& system) :
            OpenMM::CalcCustomHbondForceKernel(name, platform), numDonors(0), numAcceptors(0), hasInitializedKernel(false),
            needGlobalParams(false), cc(cc), info(NULL), donorParams(NULL), acceptorParams(NULL), system(system), stock(NULL),
            cutoff(0), padding(0), numCells(1), cellCapacity(0), maxNeighbors(0), checkInterval(128), forceRebuild(true),
            verbose(false), numRebuilds(0), numSteps(0) {
    }
    ~HbondNLKernel();
    void initialize(const OpenMM::System& system, const OpenMM::CustomHbondForce& force);
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy);
    void copyParametersToContext(OpenMM::ContextImpl& context, const OpenMM::CustomHbondForce& force);
private:
    class ForceInfo;
    void chooseGrid();
    int numDonors, numAcceptors;
    bool hasInitializedKernel, needGlobalParams;
    OpenMM::ComputeContext& cc;
    ForceInfo* info;
    OpenMM::ComputeParameterSet* donorParams;
    OpenMM::ComputeParameterSet* acceptorParams;
    OpenMM::ComputeArray donors;
    OpenMM::ComputeArray acceptors;
    OpenMM::ComputeArray donorExclusions;
    OpenMM::ComputeArray acceptorExclusions;
    std::vector<OpenMM::ComputeArray> tabulatedFunctionArrays;
    std::map<std::string, int> tabulatedFunctionUpdateCount;
    const OpenMM::System& system;
    OpenMM::ComputeKernel forceKernel;
    // Neighbour-list state.
    OpenMM::CommonCalcCustomHbondForceKernel* stock;
    OpenMM::ComputeArray refDonorPos, refAcceptorPos, status, cellCount, cellAcceptors, neighborCount, neighbors;
    OpenMM::ComputeKernel checkKernel, clearKernel, assignKernel, buildKernel;
    double cutoff, padding, lastBox[3];
    int gridSize[3], numCells, cellCapacity, maxNeighbors, checkInterval;
    bool forceRebuild, verbose;
    long long numRebuilds, numSteps;
    std::string forceName;
};

} // namespace HbondNLPlugin

#endif
