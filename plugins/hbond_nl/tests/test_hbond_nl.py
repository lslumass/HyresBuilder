"""
Check the HbondNL plugin and the charged-only Debye-Hückel force on this machine.

Run it on a GPU node, in the environment that holds OpenMM, after building the
plugin (see ../README.md):

    python test_hbond_nl.py                    # uses ../build/libHbondNL.so
    python test_hbond_nl.py --lib /path/to/libHbondNL.so

It builds the GY23 condensate of examples/benchmark_system/LLPS2 (29,000 beads)
with HyresBuilder, adds the in-register force of Aging.py, and compares the
plugin with OpenMM's stock kernel in one process:

  0. that the plugin is really the kernel in use
  1. energies and forces of every hydrogen-bond force, mixed and double precision
  2. a double-precision trajectory with the same random seed
  3. energies and forces after the neighbour list had to grow
  4. Debye-Hückel on charged beads only against all beads
  5. speed with and without the two options

The last line is "RESULT: PASS" or "RESULT: FAIL". Takes about two minutes.
"""
import argparse, contextlib, io, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--lib', default=os.path.join(os.path.dirname(HERE), 'build', 'libHbondNL.so'), help='path to libHbondNL.so')
parser.add_argument('--gpu', default='0', help='CUDA device index (default 0)')
parser.add_argument('--no-speed', action='store_true', help='skip the speed test')
args = parser.parse_args()

os.environ['HBONDNL_MIN_PAIRS'] = '0'          # use the neighbour list for every force
os.environ.pop('HBONDNL_DISABLE', None)
sys.path.insert(0, REPO)                       # test the HyresBuilder of this checkout

import numpy as np
import openmm
from openmm import unit
from openmm.app import CharmmPsfFile
from HyresBuilder import utils, FFs, Aging

print(f'OpenMM {openmm.version.version}, HyresBuilder from {os.path.dirname(utils.__file__)}')
installed = os.path.join(openmm.version.openmm_library_path, 'plugins', 'libHbondNL.so')
if os.path.isfile(installed) and not any('HbondNL' in f for f in openmm.Platform.getPluginLoadFailures()):
    print(f'plugin: installed in OpenMM plugin folder ({installed})')
elif os.path.isfile(args.lib):
    openmm.Platform.loadPluginLibrary(args.lib)
    utils._HBOND_PLUGIN.update(loaded=True, path=args.lib)
    print(f'plugin: loaded {args.lib}')
else:
    sys.exit(f'plugin not found at {args.lib}; build it first or pass --lib')
for failure in openmm.Platform.getPluginLoadFailures():
    if 'HbondNL' in failure:
        sys.exit('plugin failed to load: ' + failure)

results = []
def check(name, ok, detail):
    results.append(ok)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)

# ---------------------------------------------------------------- build the system
BENCH = os.path.join(REPO, 'examples', 'benchmark_system', 'LLPS2')
T = 303*unit.kelvin
def build(dh_charged_only):
    FFs.DH_CHARGED_ONLY = dh_charged_only
    p = argparse.Namespace(pdb=f'{BENCH}/conf.pdb', psf=f'{BENCH}/conf.psf', temp=303, salt=150, ens='NVT', box=[19.0],
                           dt=0.0001*unit.picosecond, er_ref=60, pressure=1*unit.atmosphere, friction=0.1/unit.picosecond,
                           gpu_id=args.gpu, custom=None, lmd=0)
    top = CharmmPsfFile(p.psf).topology
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        system, sim = utils.setup(p, modification=lambda s: Aging.inRegisterHB(s, top, list(range(1, 400)), age=1.5))
    note = [l for l in out.getvalue().splitlines() if 'restricted' in l]
    return system, sim, (note[0] if note else 'DH_ElecForce: all beads')

system, sim, note = build('auto')
print(f'system: {system.getNumParticles()} beads; {note}')
print('relaxing the input structure ...', flush=True)
sim.minimizeEnergy(maxIterations=2000)
for dt, n in ((0.001, 2000), (0.004, 5000)):
    sim.integrator.setStepSize(dt*unit.picosecond)
    sim.step(n)
state = sim.context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
del sim
hbonds = [f for f in system.getForces() if isinstance(f, openmm.CustomHbondForce)]
print('hydrogen-bond forces: ' + ', '.join(f'{f.getName()} ({f.getNumDonors()} donors, {f.getNumAcceptors()} acceptors)' for f in hbonds))

platform = openmm.Platform.getPlatformByName('CUDA')
def context(sys_, nl, precision, dt=0.008, **env):
    """A Context on the stock kernel (nl=False) or on the neighbour list (nl=True)."""
    os.environ['HBONDNL_DISABLE'] = '0' if nl else '1'
    for k, v in env.items():
        os.environ[k] = str(v)
    integ = openmm.LangevinMiddleIntegrator(T, 0.1/unit.picosecond, dt*unit.picosecond)
    integ.setRandomNumberSeed(2026)
    ctx = openmm.Context(sys_, integ, platform, {'Precision': precision, 'DeviceIndex': args.gpu})
    for k in env:
        os.environ.pop(k)
    ctx.setState(state)
    return ctx, integ
def energy_forces(ctx, groups=-1):
    s = ctx.getState(getEnergy=True, getForces=True, groups=groups)
    return s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.array(s.getForces(asNumpy=True)._value, dtype=np.float64)
def compare(a, b):
    de = abs(a[0]-b[0])/max(1.0, abs(b[0]))
    df = np.abs(a[1]-b[1]).max()/max(1.0, np.abs(b[1]).max())
    return de, df

# ---------------------------------------------------------------- 0. is the plugin in use?
print('\n0. the plugin handles the hydrogen-bond forces')
import tempfile
with tempfile.TemporaryFile(mode='w+') as tmp:      # the plugin reports on stderr
    sys.stderr.flush(); saved = os.dup(2); os.dup2(tmp.fileno(), 2)
    try:
        ctx, integ = context(system, True, 'mixed', HBONDNL_VERBOSE=1)
        ctx.getState(getEnergy=True)
        del ctx, integ
    finally:
        sys.stderr.flush(); os.dup2(saved, 2); os.close(saved)
    tmp.seek(0); report = tmp.read()
using = [f.getName() for f in hbonds if f'[HbondNL] {f.getName()}: neighbour list for' in report]
check('neighbour-list kernel active', len(using) == len(hbonds), f"{', '.join(using) if using else 'none'} ({len(using)} of {len(hbonds)} forces)")
if len(using) != len(hbonds):
    print(report.strip() or '  (the plugin printed nothing: it is not registered on the CUDA platform)')

# ---------------------------------------------------------------- 1. energies and forces
print('\n1. plugin against stock kernel, per force')
for precision, tol_e, tol_f in (('mixed', 1e-6, 2e-5), ('double', 1e-10, 1e-8)):
    stock, _ = context(system, False, precision)
    nl, _ = context(system, True, precision)
    for f in hbonds:
        g = {f.getForceGroup()}
        de, df = compare(energy_forces(nl, g), energy_forces(stock, g))
        check(f'{f.getName()}, {precision}', de <= tol_e and df <= tol_f, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
    de, df = compare(energy_forces(nl), energy_forces(stock))
    check(f'whole system, {precision}', de <= tol_e and df <= tol_f, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
    del stock, nl

# ---------------------------------------------------------------- 2. trajectory
print('\n2. double-precision trajectory, 300 steps of 8 fs, same seed')
final = []
for use_nl in (False, True):
    ctx, integ = context(system, use_nl, 'double')
    integ.step(300)
    s = ctx.getState(getPositions=True, getEnergy=True)
    final.append((np.array(s.getPositions(asNumpy=True)._value), s.getPotentialEnergy()._value))
    del ctx, integ
d = np.abs(final[0][0]-final[1][0]).max()
check('positions after 300 steps', np.isfinite(d) and d < 1e-5, f'largest difference {d:.1e} nm (energies {final[0][1]:.4f} and {final[1][1]:.4f} kJ/mol)')

# ---------------------------------------------------------------- 3. list growth
print('\n3. neighbour list starting with one slot per donor and per cell')
stock, _ = context(system, False, 'double')
nl, integ = context(system, True, 'double', HBONDNL_INITIAL_CELL_CAPACITY=1, HBONDNL_INITIAL_NEIGHBORS=1, HBONDNL_CHECK_INTERVAL=4)
de, df = compare(energy_forces(nl), energy_forces(stock))
check('first evaluation (list incomplete)', de <= 1e-10 and df <= 1e-8, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
integ.step(60)
stock.setPositions(nl.getState(getPositions=True).getPositions())
de, df = compare(energy_forces(nl), energy_forces(stock))
check('after 60 steps (list has grown)', de <= 1e-10 and df <= 1e-8, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
del stock, nl, integ

# ---------------------------------------------------------------- 4. charged-only DH
print('\n4. Debye-Hückel on charged beads only against all beads')
variants = {}
for label, flag in (('all', False), ('charged', True)):
    sys_v, sim_v, note_v = build(flag)
    del sim_v
    variants[label] = sys_v
    print(f'  {label}: {note_v}')
dh = lambda s: [f for f in s.getForces() if f.getName() == 'DH_ElecForce'][0]
ok_groups = dh(variants['all']).getNumInteractionGroups() == 0 and dh(variants['charged']).getNumInteractionGroups() == 1
check('interaction group present only in the charged-only system', ok_groups, f"{dh(variants['all']).getNumInteractionGroups()} and {dh(variants['charged']).getNumInteractionGroups()} groups")
a, _ = context(variants['charged'], False, 'double')
b, _ = context(variants['all'], False, 'double')
g = {dh(variants['all']).getForceGroup()}
de, df = compare(energy_forces(a, g), energy_forces(b, g))
check('DH_ElecForce', de <= 1e-10 and df <= 1e-8, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
de, df = compare(energy_forces(a), energy_forces(b))
check('whole system', de <= 1e-10 and df <= 1e-8, f'relative dE {de:.1e}, relative max|dF| {df:.1e}')
del a, b

# ---------------------------------------------------------------- 5. speed
if not args.no_speed:
    print('\n5. speed, mixed precision, 8 fs (best of three blocks of 3000 steps)')
    speeds = {}
    for label, sys_v, use_nl in (('before (all-bead DH, stock kernel)', variants['all'], False),
                                 ('charged-only DH', variants['charged'], False),
                                 ('charged-only DH + plugin', variants['charged'], True)):
        ctx, integ = context(sys_v, use_nl, 'mixed')
        integ.step(500); ctx.getState(getEnergy=True)
        best = 1e9
        for _ in range(3):
            t = time.time(); integ.step(3000); e = ctx.getState(getEnergy=True).getPotentialEnergy()._value
            best = min(best, (time.time()-t)/3000)
        speeds[label] = 0.008e-3/best*86400
        print(f'  {label:36s} {best*1e3:.4f} ms/step  {speeds[label]:7.0f} ns/day' + ('' if np.isfinite(e) else '   <-- energy is not finite'), flush=True)
        results.append(bool(np.isfinite(e)))
        del ctx, integ
    first = speeds['before (all-bead DH, stock kernel)']
    print(f"  overall gain: {100*(speeds['charged-only DH + plugin']/first-1):+.0f}%  (speed is information only, not part of PASS/FAIL)")

print('\nRESULT: ' + ('PASS' if all(results) else 'FAIL') + f' ({sum(results)} of {len(results)} checks ok, OpenMM {openmm.version.version})')
sys.exit(0 if all(results) else 1)
