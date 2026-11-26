#ifndef HBONDNL_KERNEL_SOURCE_H_
#define HBONDNL_KERNEL_SOURCE_H_

/**
 * GPU source for the neighbour-list CustomHbondForce kernel.  It is written in
 * OpenMM's "common" kernel dialect.  The helper functions (delta, computeAngle,
 * computeCross, applyForce) are taken unchanged from OpenMM 8.6.1
 * (platforms/common/src/kernels/customHbondForce.cc), so the generated
 * COMPUTE_FORCE code evaluates exactly as it does in the stock kernel.
 */
static const char* HBONDNL_KERNEL_SOURCE = R"KERNELSRC(
inline DEVICE real4 delta(real3 vec1, real3 vec2, real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ) {
    real4 result = make_real4(vec1.x-vec2.x, vec1.y-vec2.y, vec1.z-vec2.z, 0);
    APPLY_PERIODIC_TO_DELTA(result)
    result.w = result.x*result.x + result.y*result.y + result.z*result.z;
    return result;
}

inline DEVICE real computeAngle(real4 vec1, real4 vec2) {
    real dotProduct = vec1.x*vec2.x + vec1.y*vec2.y + vec1.z*vec2.z;
    real cosine = dotProduct*RSQRT(vec1.w*vec2.w);
    real angle;
    if (cosine > 0.99f || cosine < -0.99f) {
        real3 crossProduct = cross(trimTo3(vec1), trimTo3(vec2));
        real scale = vec1.w*vec2.w;
        angle = ASIN(SQRT(dot(crossProduct, crossProduct)/scale));
        if (cosine < 0)
            angle = M_PI-angle;
    }
    else
       angle = ACOS(cosine);
    return angle;
}

inline DEVICE real4 computeCross(real4 vec1, real4 vec2) {
    real3 cp = cross(trimTo3(vec1), trimTo3(vec2));
    return make_real4(cp.x, cp.y, cp.z, cp.x*cp.x+cp.y*cp.y+cp.z*cp.z);
}

inline DEVICE void applyForce(int atom, real3 f, GLOBAL mm_ulong* force) {
    if (atom > -1) {
        if (f.x != 0)
            ATOMIC_ADD(&force[atom], (mm_ulong) realToFixedPoint(f.x));
        if (f.y != 0)
            ATOMIC_ADD(&force[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(f.y));
        if (f.z != 0)
            ATOMIC_ADD(&force[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(f.z));
        MEM_FENCE;
    }
}

typedef struct {
    real3 f1, f2, f3;
} AcceptorForce;

/**
 * Find the grid cell containing a position (rectangular periodic box).
 */
inline DEVICE int findCell(real4 pos, real4 invPeriodicBoxSize, int nx, int ny, int nz, int* cx, int* cy, int* cz) {
    real fx = pos.x*invPeriodicBoxSize.x;
    real fy = pos.y*invPeriodicBoxSize.y;
    real fz = pos.z*invPeriodicBoxSize.z;
    fx -= floor(fx);
    fy -= floor(fy);
    fz -= floor(fz);
    *cx = max(0, min((int) (fx*nx), nx-1));
    *cy = max(0, min((int) (fy*ny), ny-1));
    *cz = max(0, min((int) (fz*nz), nz-1));
    return (*cx) + nx*((*cy) + ny*(*cz));
}

/**
 * The status array is shared by all kernels and lives on the device, so that no data
 * has to be read back on an ordinary step:
 *   status[0]  1 if the neighbour list must be rebuilt on this step
 *   status[1]  1 if a grid cell overflowed during the last rebuild
 *   status[2]  1 if a donor's neighbour list overflowed during the last rebuild
 *   status[3]  number of rebuilds so far
 * While status[1] or status[2] is set the list is incomplete, and the force kernel
 * loops over all acceptors instead (slow but exact) until the host has enlarged the
 * arrays.
 *
 * status[0] is set to 1 if any donor or acceptor first atom has moved more than half
 * the padding since the neighbour list was built, or if the host asks for a rebuild.
 */
KERNEL void checkDisplacement(GLOBAL const real4* RESTRICT posq, GLOBAL const int4* RESTRICT donorAtoms, GLOBAL const int4* RESTRICT acceptorAtoms,
        GLOBAL const real4* RESTRICT refDonorPos, GLOBAL const real4* RESTRICT refAcceptorPos, GLOBAL int* RESTRICT status,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        int forceRebuild) {
    if (forceRebuild) {
        if (GLOBAL_ID == 0)
            status[0] = 1;
        return;
    }
    for (int i = GLOBAL_ID; i < NUM_DONORS+NUM_ACCEPTORS; i += GLOBAL_SIZE) {
        real4 pos, ref;
        if (i < NUM_DONORS) {
            pos = posq[donorAtoms[i].x];
            ref = refDonorPos[i];
        }
        else {
            pos = posq[acceptorAtoms[i-NUM_DONORS].x];
            ref = refAcceptorPos[i-NUM_DONORS];
        }
        real4 d = delta(trimTo3(pos), trimTo3(ref), periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);
        if (!(d.w < MAX_DISPLACEMENT_SQUARED))
            status[0] = 1;
    }
}

KERNEL void clearCells(GLOBAL int* RESTRICT cellCount, GLOBAL int* RESTRICT status, int numCells) {
    if (status[0] == 0)
        return;
    if (GLOBAL_ID == 0) {
        status[1] = 0;
        status[2] = 0;
    }
    for (int i = GLOBAL_ID; i < numCells; i += GLOBAL_SIZE)
        cellCount[i] = 0;
}

/**
 * Put every acceptor into its grid cell.  status[1] is set if a cell overflows.
 */
KERNEL void assignCells(GLOBAL const real4* RESTRICT posq, GLOBAL const int4* RESTRICT acceptorAtoms, GLOBAL real4* RESTRICT refAcceptorPos,
        GLOBAL int* RESTRICT cellCount, GLOBAL int* RESTRICT cellAcceptors, GLOBAL int* RESTRICT status,
        real4 invPeriodicBoxSize, int nx, int ny, int nz, int cellCapacity) {
    if (status[0] == 0)
        return;
    for (int i = GLOBAL_ID; i < NUM_ACCEPTORS; i += GLOBAL_SIZE) {
        real4 pos = posq[acceptorAtoms[i].x];
        refAcceptorPos[i] = pos;
        int cx, cy, cz;
        int cell = findCell(pos, invPeriodicBoxSize, nx, ny, nz, &cx, &cy, &cz);
        int slot = ATOMIC_ADD(&cellCount[cell], 1);
        if (slot < cellCapacity)
            cellAcceptors[cell*cellCapacity+slot] = i;
        else
            status[1] = 1;
    }
}

/**
 * For every donor, list the acceptors whose first atom is within the padded cutoff of
 * the donor's first atom.  status[2] is set if a donor has more neighbours than fit.
 */
KERNEL void buildNeighborList(GLOBAL const real4* RESTRICT posq, GLOBAL const int4* RESTRICT donorAtoms, GLOBAL const int4* RESTRICT exclusions,
        GLOBAL const int4* RESTRICT acceptorAtoms, GLOBAL real4* RESTRICT refDonorPos, GLOBAL const int* RESTRICT cellCount,
        GLOBAL const int* RESTRICT cellAcceptors, GLOBAL int* RESTRICT neighborCount, GLOBAL int* RESTRICT neighbors, GLOBAL int* RESTRICT status,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        int nx, int ny, int nz, int cellCapacity, int maxNeighbors) {
    if (status[0] == 0)
        return;
    const int rx = (nx > 1 ? 1 : 0);
    const int ry = (ny > 1 ? 1 : 0);
    const int rz = (nz > 1 ? 1 : 0);
    for (int i = GLOBAL_ID; i < NUM_DONORS; i += GLOBAL_SIZE) {
        real4 pos = posq[donorAtoms[i].x];
        refDonorPos[i] = pos;
        real3 d1 = trimTo3(pos);
#ifdef USE_EXCLUSIONS
        int4 excl = exclusions[i];
#endif
        int cx, cy, cz;
        findCell(pos, invPeriodicBoxSize, nx, ny, nz, &cx, &cy, &cz);
        int n = 0;
        for (int dz = -rz; dz <= rz; dz++) {
            int z = (cz+dz+nz)%nz;
            for (int dy = -ry; dy <= ry; dy++) {
                int y = (cy+dy+ny)%ny;
                for (int dx = -rx; dx <= rx; dx++) {
                    int x = (cx+dx+nx)%nx;
                    int cell = x + nx*(y + ny*z);
                    int count = min(cellCount[cell], cellCapacity);
                    for (int s = 0; s < count; s++) {
                        int acceptor = cellAcceptors[cell*cellCapacity+s];
#ifdef USE_EXCLUSIONS
                        if (acceptor == excl.x || acceptor == excl.y || acceptor == excl.z || acceptor == excl.w)
                            continue;
#endif
                        real3 a1 = trimTo3(posq[acceptorAtoms[acceptor].x]);
                        real4 d = delta(d1, a1, periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);
                        if (d.w < LIST_CUTOFF_SQUARED) {
                            if (n < maxNeighbors)
                                neighbors[i*maxNeighbors+n] = acceptor;
                            n++;
                        }
                    }
                }
            }
        }
        neighborCount[i] = min(n, maxNeighbors);
        if (n > maxNeighbors)
            status[2] = 1;
    }
}

/**
 * Compute forces on donors and acceptors, looping only over listed pairs.
 */
KERNEL void computeHbondForces(GLOBAL mm_ulong* RESTRICT force, GLOBAL mixed* RESTRICT energyBuffer, GLOBAL const real4* RESTRICT posq,
        GLOBAL const int4* RESTRICT donorAtoms, GLOBAL const int4* RESTRICT acceptorAtoms,
        GLOBAL const int* RESTRICT neighborCount, GLOBAL const int* RESTRICT neighbors,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        int maxNeighbors, GLOBAL int* RESTRICT status, GLOBAL const int4* RESTRICT exclusions
        PARAMETER_ARGUMENTS) {
    // If the last rebuild overflowed, the list is incomplete: loop over all acceptors.
    const bool listIsComplete = (status[1] == 0 && status[2] == 0);
    if (GLOBAL_ID == 0 && status[0] != 0) {
        // The list was rebuilt on this step.  No thread of this kernel reads status[0].
        status[0] = 0;
        status[3] += 1;
    }
    mixed energy = 0;
    const int tbx = 0;
    const int index = 0;
    for (int donorIndex = GLOBAL_ID; donorIndex < NUM_DONORS; donorIndex += GLOBAL_SIZE) {
        int4 atoms = donorAtoms[donorIndex];
        real3 d1 = (atoms.x > -1 ? trimTo3(posq[atoms.x]) : make_real3(0));
        real3 d2 = (atoms.y > -1 ? trimTo3(posq[atoms.y]) : make_real3(0));
        real3 d3 = (atoms.z > -1 ? trimTo3(posq[atoms.z]) : make_real3(0));
        real3 f1 = make_real3(0);
        real3 f2 = make_real3(0);
        real3 f3 = make_real3(0);
#ifdef USE_EXCLUSIONS
        int4 excl = exclusions[donorIndex];
#endif
        int count = (listIsComplete ? neighborCount[donorIndex] : NUM_ACCEPTORS);
        for (int j = 0; j < count; j++) {
            int acceptorIndex = (listIsComplete ? neighbors[donorIndex*maxNeighbors+j] : j);
#ifdef USE_EXCLUSIONS
            if (!listIsComplete && (acceptorIndex == excl.x || acceptorIndex == excl.y || acceptorIndex == excl.z || acceptorIndex == excl.w))
                continue;
#endif
            int4 atoms2 = acceptorAtoms[acceptorIndex];
            real3 a1 = (atoms2.x > -1 ? trimTo3(posq[atoms2.x]) : make_real3(0));
            real3 a2 = (atoms2.y > -1 ? trimTo3(posq[atoms2.y]) : make_real3(0));
            real3 a3 = (atoms2.z > -1 ? trimTo3(posq[atoms2.z]) : make_real3(0));
            real4 deltaD1A1 = delta(d1, a1, periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ);
            if (deltaD1A1.w < CUTOFF_SQUARED) {
                AcceptorForce localData[1];
                localData[0].f1 = make_real3(0);
                localData[0].f2 = make_real3(0);
                localData[0].f3 = make_real3(0);
                COMPUTE_FORCE
                applyForce(atoms2.x, localData[0].f1, force);
                applyForce(atoms2.y, localData[0].f2, force);
                applyForce(atoms2.z, localData[0].f3, force);
            }
        }
        applyForce(atoms.x, f1, force);
        applyForce(atoms.y, f2, force);
        applyForce(atoms.z, f3, force);
    }
    energyBuffer[GLOBAL_ID] += energy;
}
)KERNELSRC";

#endif
