"""Short stability test of the four dye residues on small chains (non-periodic, 298 K, 100 mM).
    python test_dyes.py [ns] [system ...]
Builds PAR5-PY3, DY5-d(GCCTCG), RY3-U10 and U10-RY5, makes each chromophore a rigid body, minimises, steps the time
step up to 8 fs and runs. Reports temperature, the arm bond lengths against the parameters, and the largest change
of the bead-bead distances inside each rigid chromophore.
"""
import os, sys, io, contextlib, argparse, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from label_chain import add_dye
from openmm import unit
from openmm.app import CharmmPsfFile, PDBFile
from HyresBuilder import iConBuilder, GenPsf, utils
from HyresBuilder.Rigid import RigidSmallMols

RIGID_FROM = {'PY3': ('A13', 'A26'), 'DY5': ('A02', 'A14'), 'RY3': ('A05', 'A18'), 'RY5': ('A06', 'A20'), 'DY3': ('A03', 'A13'),
              'RN5': ('A02', 'A14'), 'RN3': ('A03', 'A13')}   # rigid chromophore, first and last bead
ns = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
only = sys.argv[2:]
# nonbonded parameters of the PAR bead types are not in the package yet: take the calibration starting values
spec = importlib.util.spec_from_file_location('par_cg', '/home/lsl/unity_work/scratch3/PAR/saxs_calib/par_cg.py')
par_cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(par_cg)
par_cg.patch_parameters(1.0)

work = os.path.join(HERE, 'test'); os.makedirs(work, exist_ok=True); os.chdir(work)
SYSTEMS = {'par5_py3': (lambda n: iConBuilder.build_par(n, 5), ['PY3']),
           'dy5_dna': (lambda n: iConBuilder.build_dna(n, 'GCCTCG'), ['DY5']),
           'ry3_u10': (lambda n: iConBuilder.build_rna(n, 'U'*10), ['RY3']),
           'u10_ry5': (lambda n: iConBuilder.build_rna(n, 'U'*10), ['RY5']),
           'dy5_dT40_dy3': (lambda n: iConBuilder.build_dna(n, 'T'*40), ['DY5', 'DY3']),
           'rn5_rU40_rn3': (lambda n: iConBuilder.build_rna(n, 'U'*40), ['RN5', 'RN3'])}
for name, (make, dyes) in SYSTEMS.items():
    if only and name not in only: continue
    with contextlib.redirect_stdout(io.StringIO()):
        make(name+'_bare'); add_dye(name+'_bare.pdb', name+'.pdb', *dyes); GenPsf.genpsf(name+'.pdb', name+'.psf')
    p = argparse.Namespace(pdb=name+'.pdb', psf=name+'.psf', temp=298.0, salt=100.0, ens='non', box=[50.0], dt=0.0001*unit.picosecond,
                           er_ref=60.0, pressure=1*unit.atmosphere, friction=0.1/unit.picosecond, gpu_id='0', custom=None, lmd=0)
    bodies = []
    def rigid(system):
        psf = CharmmPsfFile(p.psf)
        for chain in psf.topology.chains():
            local = {a.index: k+1 for k, a in enumerate(chain.atoms())}
            for res in chain.residues():
                rng = RIGID_FROM.get(res.name)
                if rng:
                    idx = [a.index for a in res.atoms() if a.name.startswith('A') and rng[0] <= a.name <= rng[1]]
                    loc = [local[i] for i in idx]
                    RigidSmallMols(system, psf, p.pdb, atoms=f'{min(loc)}-{max(loc)}', segments=chain.id, removeInternal=True)
                    bodies.append(idx)
    with contextlib.redirect_stdout(io.StringIO()):
        system, sim = utils.setup(p, modification=rigid)
    psf = CharmmPsfFile(p.psf); atoms = list(psf.topology.atoms())
    x0 = np.array(PDBFile(p.pdb).positions.value_in_unit(unit.angstrom))
    sim.minimizeEnergy(maxIterations=50000, tolerance=0.01)
    sim.context.setVelocitiesToTemperature(298*unit.kelvin)
    for dt, n in ((0.0001, 10000), (0.001, 20000), (0.004, 25000)):
        sim.integrator.setStepSize(dt*unit.picosecond); sim.step(n)
    sim.integrator.setStepSize(0.008*unit.picosecond)
    T, frames = [], []
    ndof = 3*system.getNumParticles()-system.getNumConstraints()-sum(1 for i in range(system.getNumParticles()) if system.isVirtualSite(i))*3
    for _ in range(int(ns*1000/0.008/2500)):
        sim.step(2500)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        T.append(2*st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)/(ndof*0.0083144626))
        frames.append(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom))
    X = np.array(frames)
    if not np.isfinite(X).all():
        print(f'{name}: NaN'); continue
    body = max(bodies, key=len) if len(bodies) == 1 else bodies[0]; d0 = np.linalg.norm(x0[body][:, None]-x0[body][None], axis=-1)
    dev = max(np.abs(np.linalg.norm(f[body][:, None]-f[body][None], axis=-1)-d0).max() for f in X[::10])
    dye = [a for a in atoms if a.residue.name in RIGID_FROM]
    bonds = []
    for b in psf.topology.bonds():
        i, j = b[0].index, b[1].index
        if (b[0].residue.name in RIGID_FROM or b[1].residue.name in RIGID_FROM) and not any(i in bd and j in bd for bd in bodies):
            d = np.linalg.norm(X[:, i]-X[:, j], axis=1)
            bonds.append(f'{b[0].name}-{b[1].name} {d.mean():.2f}+-{d.std():.2f}')
    end = np.linalg.norm(X[:, body].mean(1)-X[:, [a.index for a in atoms if a.residue.name not in RIGID_FROM]].mean(1), axis=1)
    print(f'{name}: {len(atoms)} beads, {ns:g} ns at 8 fs, <T> = {np.mean(T[len(T)//5:]):.1f} K; rigid chromophore max distance change {dev:.3f} A; '
          f'dye-chain centre distance {end.mean():.1f}+-{end.std():.1f} A')
    print('    arm bonds (A): '+', '.join(bonds))
    if len(bodies) == 2:
        r = np.linalg.norm(X[:, bodies[0]].mean(1)-X[:, bodies[1]].mean(1), axis=1)
        print(f'    dye-dye centre distance {r.mean():.1f}+-{r.std():.1f} A')
