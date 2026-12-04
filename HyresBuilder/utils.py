"""
Force field loading and simulation setup utilities for HyRes protein systems.

This module locates the HyRes force field files, computes solution-condition
parameters, and assembles a complete OpenMM simulation from a PSF/PDB pair
and a parameter namespace.

Force field files
-----------------
The CHARMM topology and parameter files (``top_hyres_mix.inp`` /
``param_hyres_mix.inp``) are bundled with the package and resolved at runtime
via ``importlib.resources`` (:func:`load_ff`).

Solution-condition parameters
------------------------------
* :func:`cal_er` — temperature-dependent relative dielectric constant of
  water, fitted to a cubic polynomial.
* :func:`cal_dh` — Debye–Hückel screening length (nm) from ionic strength
  and temperature.

Simulation setup
----------------
:func:`setup` builds the system with :func:`FFs.buildSystem`, attaches the
integrator (and barostat for NPT) and returns ``(system, sim)`` with
positions and velocities set. The CUDA platform is used with mixed precision.

Dependencies
------------
* `OpenMM <https://openmm.org>`_ (``openmm``, ``openmm.app``, ``openmm.unit``)
* `NumPy <https://numpy.org>`_ (``numpy``)
"""

from importlib.resources import files
from openmm.unit import *
from openmm.app import *
from openmm import *
import numpy as np
from .FFs import *


def load_ff(model: str = 'Protein') -> tuple[str, str]:
    """
    Return the topology and parameter file paths of the HyRes protein force field.

    Args:
        model (str): Only ``'Protein'`` is available in this protein-only package.

    Returns:
        tuple[str, str]: absolute paths of ``top_hyres_mix.inp`` and
                         ``param_hyres_mix.inp``.

    Example:
        >>> from HyresBuilder.utils import load_ff
        >>> top, param = load_ff('Protein')
    """
    ff = files("HyresBuilder") / "forcefield"
    if model != 'Protein':
        print("Error: The model type {} is not supported, this package is for HyRes protein only.".format(model))
        exit(1)
    return (ff / "top_hyres_mix.inp").as_posix(), (ff / "param_hyres_mix.inp").as_posix()

# calculate relative dielectric constant at temperature T in K
def cal_er(T):
    Td = T-273
    er_t = 87.74-0.4008*Td+9.398*10**(-4)*Td**2-1.41*10**(-6)*Td**3
    return er_t

# calculate Debye-Huckel screening length in nm
def cal_dh(c_ion, T):
    NA = 6.02214076e23          # Avogadro's number
    er = cal_er(T)
    lB = 16710/(er*T)          # Bjerrum length in nm, 16710 = e^2/(4*pi*epsilon_0*k_B) in unit of nm*K
    dh = np.sqrt(1/(8*np.pi*lB*NA*1e-24*c_ion))   # Debye-Huckel screening length in nm
    return dh*unit.nanometer

def setup(params, modification=None):
    """
    Build and initialize a complete HyRes protein OpenMM simulation system.

    Executes the full setup pipeline in seven stages:

    1. Parse simulation parameters from ``params``.
    2. Configure periodic boundary conditions (PBC) and box vectors.
    3. Compute force field parameters: temperature-dependent dielectric constant,
       and Debye-Hückel screening length.
    4. Load the HyRes CHARMM topology and parameter files.
    5. Import coordinates (PDB) and topology (PSF).
    6. Build the HyRes custom force field via :func:`FFs.buildSystem`.
    7. Attach the barostat (NPT only), initialize the Langevin integrator, and
       create the CUDA simulation context with positions and velocities.

    Args:
        params (argparse.Namespace): Simulation parameter object with the
                                     following attributes:

                                     - ``pdb`` (str) — path to input PDB file.
                                     - ``psf`` (str) — path to CHARMM PSF file.
                                     - ``temp`` (float) — temperature in Kelvin.
                                     - ``salt`` (float) — NaCl concentration in mM.
                                     - ``ens`` (str) — ensemble: ``'NPT'``,
                                       ``'NVT'``, or ``'non'`` (non-periodic).
                                     - ``box`` (list of float) — box dimensions
                                       in nm; one value for cubic, three for
                                       orthorhombic.
                                     - ``dt`` (Quantity) — integration time step.
                                     - ``er_ref`` (float) — reference dielectric
                                       used to scale the temperature-dependent er.
                                     - ``pressure`` (Quantity) — pressure for NPT
                                       barostat.
                                     - ``friction`` (Quantity) — Langevin friction
                                       coefficient.
                                     - ``gpu_id`` (str) — CUDA device index
                                       (e.g. ``'0'``).

        modification (callable, optional): User-defined function that accepts the
                                           ``System`` object and applies additional
                                           force modifications. Passed directly to
                                           :func:`FFs.buildSystem`. Called
                                           after all built-in forces are added.
                                           Default is ``None``.

    Returns:
        tuple:
            - ``system`` (System) — the fully constructed OpenMM ``System``.
            - ``sim`` (Simulation) — the initialized ``Simulation`` object with
              positions and velocities set.

    Raises:
        SystemExit: If an unsupported ensemble type is provided, or if an invalid box
                    dimension list is given.

    Example:
        >>> from HyresBuilder.utils import setup
        >>> system, sim = setup(params)

        >>> # With a custom force modification
        >>> def my_mod(system):
        ...     pass  # add or remove forces here
        >>> system, sim = setup(params, modification=my_mod)
    """
    
    print('\n################## set up simulation parameters ###################')
    # 1. input parameters
    pdb_file = params.pdb
    psf_file = params.psf
    T = params.temp
    c_ion = params.salt/1000.0                                   # concentration of ions in M
    ensemble = params.ens

    dt = params.dt
    er_ref = params.er_ref
    pressure = params.pressure
    friction = params.friction
    gpu_id = params.gpu_id
    
    # 2. set pbc and box vector
    if ensemble in ['NPT', 'NVT']:
        # pbc box length
        if len(params.box) == 1:
            lx, ly, lz = params.box[0], params.box[0], params.box[0]
        elif len(params.box) == 3:
            lx = params.box[0]
            ly = params.box[1]
            lz = params.box[2]
        else:
            print("Error: You must provide either one or three values for box.")
            exit(1)
        a = Vec3(lx, 0.0, 0.0)
        b = Vec3(0.0, ly, 0.0)
        c = Vec3(0.0, 0.0, lz)
    elif ensemble not in ['NPT', 'NVT', 'non']:
        print("Error: The ensemble must be NPT, NVT or non. The input value is {}.".format(ensemble))
        exit(1)
    
    # 3. force field parameters
    cutoff = 1.2*unit.nanometer                                 # nonbonded cutoff
    d_switch = 1.1*unit.nanometer                               # switch function starting distance
    temperature = T*unit.kelvin 
    er_t = cal_er(T)                                                   # relative electric constant
    er = er_t*er_ref/77.6
    dh = cal_dh(c_ion, T)                                            # Debye-Huckel screening length in nm
    print(f"dielectric constant: er = {er:.2f}")
    print(f"Debye screening length: dh = {dh.value_in_unit(unit.nanometers):.2f} nm")

    DH_params = {
        'dh': dh,                                                  # Debye Huckel screening length
        'er': er,                                                  # relative dielectric constant
    }

    # 4. load force field files
    top_pro, param_pro = load_ff('Protein')
    ffparams = CharmmParameterSet(top_pro, param_pro)

    print('\n################## load coordinates and topology ###################')
    # 5. import coordinates and topology form charmm pdb and psf
    pdb = PDBFile(pdb_file)
    psf = CharmmPsfFile(psf_file)
    top = psf.topology
    print(f"coordinate file: {pdb_file}")
    print(f"topology file: {psf_file}")

    print('\n################## create system ###################')
    if ensemble == 'non':
        system = psf.createSystem(ffparams, nonbondedMethod=CutoffNonPeriodic, constraints=HBonds,
                                  nonbondedCutoff=cutoff, switchDistance=d_switch, temperature=temperature)
    else:
        psf.setBox(lx, ly, lz)
        top.setPeriodicBoxVectors((a, b, c))
        top.setUnitCellDimensions((lx, ly,lz))
        system = psf.createSystem(ffparams, nonbondedMethod=CutoffPeriodic, constraints=HBonds,
                                  nonbondedCutoff=cutoff, switchDistance=d_switch, temperature=temperature)
        system.setDefaultPeriodicBoxVectors(a, b, c)
    
    print(f"nonbonded cutoff: {cutoff}")
    print(f"switch distance: {d_switch}")

    # 6. construct force field
    system = buildSystem(psf, system, DH_params, modification=modification)
    print("buildSystem for HyRes protein")

    # 7. set simulation
    print('\n################### prepare simulation ####################')
    if ensemble == 'NPT':
        print('This is a NPT system')
        system.addForce(MonteCarloBarostat(pressure, temperature, 25))
    elif ensemble == 'NVT':
        print('This is a NVT system')
    elif ensemble == 'non':
        print('This is a non-periodic system')
    else:
        print("Error: The ensemble must be NPT, NVT or non. The input value is {}.".format(ensemble))
        exit(1)

    integrator = LangevinIntegrator(temperature, friction, dt)
    plat = Platform.getPlatformByName('CUDA')
    prop = {'Precision': 'mixed', 'DeviceIndex': gpu_id}
    sim = Simulation(top, system, integrator, plat, prop)
    sim.context.setPositions(pdb.positions)
    sim.context.setVelocitiesToTemperature(temperature)
    print(f'Langevin, CUDA, {temperature}')
    return system, sim
