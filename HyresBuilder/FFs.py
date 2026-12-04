"""
HyRes protein coarse-grained force field construction.

:func:`buildSystem` replaces the standard OpenMM force terms generated from a
CHARMM PSF/parameter file with the custom interactions of the HyRes protein
model. Forces are added to an existing OpenMM ``System`` in place; the original
``NonbondedForce`` and ``HarmonicAngleForce`` are removed after substitution.

Force terms
-----------
1. **Restricted Bending (ReB) angle force** — replaces ``HarmonicAngleForce``
   with ``0.5*kt*(theta-theta0)^2 / sin(theta)^kReB``; ``kReB = 2`` for
   angles without backbone atoms, ``kReB = 0`` (harmonic) otherwise.
2. **Debye–Hückel electrostatics** — screened Coulomb interactions via
   ``CustomNonbondedForce`` with screening length ``dh`` and relative
   dielectric constant ``er``.
3. **1-4 nonbonded interactions** — Lennard-Jones and electrostatic terms for
   1–4 pairs via ``CustomBondForce``.
4. **Backbone hydrogen bonds** — N-H···O potential via ``CustomHbondForce``;
   proline is excluded as donor.

Each force gets its own ``ForceGroup`` index (0, 1, 2, …) in the order of
``system.getForces()``. An optional ``modification`` callable receives the
``System`` after the built-in forces are added.

Authors
-------
Shanlong Li, Xiping Gong, Yumeng Zhang, Xiaorong Liu, and Jianhan Chen

Dependencies
------------
* `OpenMM <https://openmm.org>`_ (``openmm``, ``openmm.app``, ``openmm.unit``)
* `NumPy <https://numpy.org>`_ (``numpy``)
"""

from openmm.unit import *
from openmm.app import *
from openmm import *
import numpy as np


# HyRes protein system
def buildSystem(psf, system, DH_params, modification=None):
    """
    Build the HyRes protein force field into an OpenMM system.

    Replaces the standard OpenMM forces with custom force field terms tailored
    for the HyRes coarse-grained protein model. The following forces are
    constructed and added in order:

    1. **ReB angle force** — replaces ``HarmonicAngleForce`` with a Restricted
       Bending (ReB) potential.
    2. **Debye-Hückel electrostatics** — screened charge-charge interactions
       via ``CustomNonbondedForce`` with configurable screening length and
       dielectric constant.
    3. **1-4 nonbonded interactions** — short-range LJ and electrostatic terms
       for 1-4 bonded pairs via ``CustomBondForce``.
    4. **Backbone hydrogen bonds** — N-H···O hydrogen bond potential for protein
       backbone via ``CustomHbondForce`` (skipped for PRO residues).

    The original ``NonbondedForce`` and ``HarmonicAngleForce`` are removed after
    replacement. Each remaining force is assigned a unique force group index.

    Args:
        psf (CharmmPsfFile): Parsed PSF object containing topology and atom
                             information.
        system (System): OpenMM ``System`` object created from the PSF topology,
                         to which forces will be added.
        DH_params (dict): Debye-Hückel parameter dictionary. Required keys:

                    - ``'dh'`` (Quantity) — Debye-Hückel screening length in
                      length units (e.g. ``1.2*unit.nanometer``).
                    - ``'er'`` (float) — Relative dielectric constant.

        modification (callable, optional): A user-defined function that accepts
                                           the ``System`` object and applies
                                           additional force modifications before
                                           the function returns. Called after all
                                           built-in forces are added but before
                                           ``NonbondedForce`` is removed.
                                           Default is ``None``.

    Returns:
        System: The modified OpenMM ``System`` object with all HyRes
                force field terms applied.

    Raises:
        ValueError: If any of the required keys (``'dh'``, ``'er'``)
                    are missing from ``DH_params``.

    Example:
        >>> from openmm.app import CharmmPsfFile
        >>> from openmm import System
        >>> from HyresBuilder import FFs
        >>> psf = CharmmPsfFile("conf.psf")
        >>> system = psf.createSystem(...)
        >>> DH_params = {'dh': 1.2*unit.nanometer, 'er': 80.0}
        >>> system = FFs.buildSystem(psf, system, DH_params)

        >>> # With custom modification
        >>> def my_mod(system):
        ...     pass  # add extra forces here
        >>> system = FFs.buildSystem(psf, system, DH_params, modification=my_mod)
    """
    
    print('\n################# construct HyRes protein force field ####################')
    top = psf.topology
    
    # 1. Validate force field parameters
    required_params = ['dh', 'er']
    missing_params = [param for param in required_params if param not in DH_params]
    if missing_params:
        raise ValueError(f"Missing required force field parameters: {', '.join(missing_params)}")
    
    # 2. Get forces, bondlist, and atom names
    # get forces
    for force_index, force in enumerate(system.getForces()):
        if force.getName() == "NonbondedForce":
            nbforce = force
            nbforce_index = force_index
        elif force.getName() == "HarmonicAngleForce":
            hmangle = force
            hmangle_index = force_index
        elif force.getName() == "PeriodicTorsionForce":
            dihedral = force
            dihedral_index = force_index
        elif force.getName() == "CustomNonbondedForce":
            nbfix = force
            force.setName('LJ Force w/ NBFIX')

    # get bondlist
    bondlist = []
    for bond in top.bonds():
        bondlist.append([bond[0].index, bond[1].index])
    #get all atom name
    atoms = []
    residues = []
    for atom in psf.topology.atoms():
        atoms.append(atom.name)
        residues.append(atom.residue.name)
    
    # 3 Replace HarmonicAngle with Restricted Bending (ReB) potential
    ReB = CustomAngleForce("0.5*kt*(theta-theta0)^2/(sin(theta)^kReB);")
    ReB.setName('ReBAngleForce')
    ReB.addPerAngleParameter("theta0")
    ReB.addPerAngleParameter("kt")
    ReB.addPerAngleParameter("kReB")
    for angle_idx in range(hmangle.getNumAngles()):
        ang = hmangle.getAngleParameters(angle_idx)
        bead1, bead2, bead3 = atoms[ang[0]], atoms[ang[1]], atoms[ang[2]]
        backbones = ['N', 'H', 'C', 'O']
        if bead1 not in backbones and bead2 not in backbones and bead3 not in backbones:
            ReB.addAngle(ang[0], ang[1], ang[2], [ang[3], ang[4], 2])
        else:
            ReB.addAngle(ang[0], ang[1], ang[2], [ang[3], ang[4], 0])
    system.addForce(ReB)

    # 4. Add Debye-Hückel electrostatic interactions using CustomNonbondedForce
    dh = DH_params['dh']
    er = DH_params['er']
    # add custom nonbondedforce: CNBForce, here only charge-charge interactions
    formula = f"""138.935456/{er}*charge1*charge2/r*exp(-r/dh);
                  dh={dh.value_in_unit(unit.nanometer)};
              """
    CNBForce = CustomNonbondedForce(formula)
    CNBForce.setName("DH_ElecForce")
    CNBForce.setNonbondedMethod(nbforce.getNonbondedMethod())
    CNBForce.setUseSwitchingFunction(use=True)
    CNBForce.setCutoffDistance(1.8*unit.nanometers)
    CNBForce.setSwitchingDistance(1.6*unit.nanometers)
    CNBForce.addPerParticleParameter('charge')

    for idx in range(nbforce.getNumParticles()):
        particle = nbforce.getParticleParameters(idx)
        CNBForce.addParticle([particle[0]])
    
    CNBForce.createExclusionsFromBonds(bondlist, 3)
    system.addForce(CNBForce)

    # 5 Add 1-4 nonbonded interaction through custombondforece
    formula = f"""(4.0*epsilon*six*(six-1.0)+(138.935456/er*charge)/r*exp(-r/dh));
              six=(sigma/r)^6; er={er}; dh={dh.value_in_unit(unit.nanometer)}
              """
    Force14 = CustomBondForce(formula)
    Force14.setName('1-4 interaction')
    Force14.addPerBondParameter('charge')
    Force14.addPerBondParameter('sigma')
    Force14.addPerBondParameter('epsilon')
    for idx in range(nbforce.getNumExceptions()):
        ex = nbforce.getExceptionParameters(idx)
        if ex[4].value_in_unit(unit.kilojoule_per_mole) != 0.0:
            Force14.addBond(ex[0], ex[1], [ex[2], ex[3], ex[4]])
    system.addForce(Force14)

    # 6. Add the Custom hydrogen bond force for protein backbone
    Ns, Hs, Os, Cs = [], [], [], []
    for atom in psf.topology.atoms():
        if atom.name == "N" and atom.residue.name != 'PRO':
            Ns.append(int(atom.index))
        if atom.name == "H":
            Hs.append(int(atom.index))
        if atom.name == "O":
            Os.append(int(atom.index))
        if atom.name == "C":
            Cs.append(int(atom.index))

    assert len(Ns) == len(Hs), f"N/H mismatch: {len(Ns)} N vs {len(Hs)} H"
    
    if len(Ns) != 0:
        sigma_hb = 0.29*unit.nanometer
        eps_hb = 2.2*unit.kilocalorie_per_mole
        formula = f"""epsilon*(5*(sigma/r)^12-6*(sigma/r)^10)*step(cos3)*cos3;
                r=distance(a1,d1); cos3=-cos(phi)^3; phi=angle(a1,d2,d1);
                sigma = {sigma_hb.value_in_unit(unit.nanometer)}; epsilon = {eps_hb.value_in_unit(unit.kilojoule_per_mole)};
        """
        HBforce = CustomHbondForce(formula)
        HBforce.setName('N-H--O HBForce')
        HBforce.setNonbondedMethod(nbforce.getNonbondedMethod())
        HBforce.setCutoffDistance(0.45*unit.nanometers)
        for idx in range(len(Hs)):
            HBforce.addDonor(Ns[idx], Hs[idx], -1)
        for idx in range(len(Os)):
            HBforce.addAcceptor(Os[idx], -1, -1)
        if HBforce.getNumAcceptors() != 0 and HBforce.getNumDonors() != 0:
            system.addForce(HBforce)

    # further modification defined in running scripts
    if callable(modification):
        modification(system)
        
    # 7. Delete the NonbondedForce and HarmonicAngleForce
    for idx in sorted([nbforce_index, hmangle_index], reverse=True):
        system.removeForce(idx)

    # 8. set unique ForceGroup id for each force
    forces = system.getForces()
    for i, force in enumerate(forces):
        force.setForceGroup(i)

    return system
