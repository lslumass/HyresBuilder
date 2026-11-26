"""
Installation test for the optional HbondNL plugin.

The plugin (``plugins/hbond_nl`` in the repository) replaces OpenMM's CUDA
kernel for ``CustomHbondForce`` with a neighbour-list version. This module
checks that a built plugin is found, is really the kernel in use, and gives the
same energies and forces as OpenMM's stock kernel on this machine. It needs no
input files: it builds a synthetic periodic system of backbone-like N-H···O
donors and acceptors.

Run it on a machine with a GPU, after building or installing the plugin::

    hbondtest
    python -m HyresBuilder.testPlugin          # the same

Options: ``--lib PATH`` tests one library file, ``--gpu N`` picks the CUDA
device, ``--size N`` sets the number of residues (default 20000), ``--quick``
skips the speed comparison.

The last line is ``RESULT: PASS`` or ``RESULT: FAIL`` (exit code 0 or 1). It
takes well under a minute.

Date:    Nov 26, 2026
Author:  Shanlong Li
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import time

import numpy as np


def _build_system(n_res, seed=2026):
    """
    Synthetic periodic system of ``n_res`` backbone-like residues.

    Each residue has three particles, N, H and O. (N, H) is a donor and O an
    acceptor of one ``CustomHbondForce`` that uses the HyRes backbone
    expression with a 0.45 nm cutoff; the donor and acceptor of the same
    residue are excluded. The distance is capped at short range so that random
    close contacts give finite forces.

    Args:
        n_res (int): Number of residues.
        seed (int): Random seed for the positions.

    Returns:
        tuple: ``(system, positions, box)`` with positions as an (N, 3) array
        in nm and the cubic box edge in nm.
    """
    import openmm
    from openmm import unit

    density = 2.0                                   # residues per nm^3, similar to a condensate
    box = (n_res/density)**(1.0/3.0)
    rng = np.random.default_rng(seed)

    def unit_vectors(n):
        v = rng.normal(size=(n, 3))
        return v/np.linalg.norm(v, axis=1)[:, None]

    n_pos = rng.uniform(0, box, size=(n_res, 3))
    pos = np.empty((3*n_res, 3))
    pos[0::3] = n_pos
    pos[1::3] = n_pos + 0.10*unit_vectors(n_res)
    pos[2::3] = n_pos + 0.23*unit_vectors(n_res)

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(openmm.Vec3(box, 0, 0), openmm.Vec3(0, box, 0), openmm.Vec3(0, 0, box))
    for _ in range(n_res):
        for mass in (14.0, 1.0, 16.0):
            system.addParticle(mass)
    formula = ("epsilon*(5*(sigma/rc)^12-6*(sigma/rc)^10)*step(cos3)*cos3;"
               "rc=max(r, 0.25); r=distance(a1,d1); cos3=-cos(phi)^3; phi=angle(a1,d2,d1);"
               "sigma=0.29; epsilon=8.368")
    hb = openmm.CustomHbondForce(formula)
    hb.setName('test HBForce')
    hb.setNonbondedMethod(openmm.CustomHbondForce.CutoffPeriodic)
    hb.setCutoffDistance(0.45*unit.nanometer)
    for i in range(n_res):
        hb.addDonor(3*i, 3*i+1, -1)
        hb.addAcceptor(3*i+2, -1, -1)
        hb.addExclusion(i, i)
    system.addForce(hb)
    return system, pos, box


def _find_plugin(lib=None):
    """
    Locate and load the plugin.

    Args:
        lib (str, optional): Explicit path to ``libHbondNL.so``.

    Returns:
        tuple: ``(found, description)``.
    """
    import openmm
    from . import utils

    failures = [f for f in openmm.Platform.getPluginLoadFailures() if 'HbondNL' in f]
    installed = os.path.join(openmm.version.openmm_library_path, 'plugins', 'libHbondNL.so')
    plugin_dir = os.environ.get('OPENMM_PLUGIN_DIR')
    if plugin_dir and os.path.isfile(os.path.join(plugin_dir, 'libHbondNL.so')):
        installed = os.path.join(plugin_dir, 'libHbondNL.so')
    if lib is None and os.path.isfile(installed):
        if failures:
            return False, f'installed at {installed}, but OpenMM could not load it:\n      ' + '\n      '.join(failures)
        return True, f'installed in the OpenMM plugin folder ({installed})'
    env = os.environ.pop('HBONDNL_DISABLE', None)     # the loader skips the plugin when this is set
    try:
        if lib is not None:
            if not os.path.isfile(lib):
                return False, f'{lib} does not exist'
            try:
                openmm.Platform.loadPluginLibrary(lib)
            except Exception as err:
                return False, f'OpenMM could not load {lib}: {err}'
            utils._HBOND_PLUGIN.update(loaded=True, path=lib)
            return True, f'loaded from {lib}'
        with contextlib.redirect_stdout(io.StringIO()):
            loaded = utils.load_hbond_plugin(lib, quiet=True)
    finally:
        if env is not None:
            os.environ['HBONDNL_DISABLE'] = env
    if loaded:
        return True, f"loaded from {utils._HBOND_PLUGIN['path']}"
    return False, ('libHbondNL.so was not found in the OpenMM plugin folder, at $HBONDNL_LIB, or in\n'
                   '      plugins/hbond_nl/build next to the package. Build it (see plugins/hbond_nl/README.md):\n'
                   '        cd plugins/hbond_nl\n'
                   '        cmake -S . -B build -DOPENMM_DIR=$CONDA_PREFIX\n'
                   '        cmake --build build -j\n'
                   '        cmake --install build')


def run(lib=None, gpu='0', size=20000, quick=False):
    """
    Run the installation test and print a report.

    Args:
        lib (str, optional): Path to ``libHbondNL.so``. Default: the installed
            library, then ``HBONDNL_LIB``, then the build folder in the
            repository.
        gpu (str): CUDA device index.
        size (int): Number of residues in the synthetic system.
        quick (bool): Skip the speed comparison.

    Returns:
        bool: True if every check passed.
    """
    import openmm
    from openmm import unit

    results = []

    def check(name, ok, detail=''):
        results.append(bool(ok))
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)

    def finish():
        ok = bool(results) and all(results)
        print(f"\nRESULT: {'PASS' if ok else 'FAIL'} ({sum(results)} of {len(results)} checks ok)")
        return ok

    print(f'HbondNL installation test (OpenMM {openmm.version.version})')
    print('\n1. environment')
    try:
        platform = openmm.Platform.getPlatformByName('CUDA')
    except Exception:
        platform = None
    if platform is not None:
        check('CUDA platform available', True)
    else:
        cuda = [f for f in openmm.Platform.getPluginLoadFailures() if 'CUDA' in f]
        check('CUDA platform available', False, 'the plugin needs the CUDA platform' + (f' ({cuda[0]})' if cuda else ''))
        return finish()
    found, where = _find_plugin(lib)
    check('plugin library found and loaded', found, where)
    if not found:
        return finish()
    if os.environ.get('HBONDNL_DISABLE', '0') not in ('', '0'):
        print('  note: HBONDNL_DISABLE is set in this shell; your runs will use the stock kernel until it is unset')

    saved_env = {k: os.environ.get(k) for k in ('HBONDNL_DISABLE', 'HBONDNL_VERBOSE', 'HBONDNL_MIN_PAIRS')}
    system, pos, box = _build_system(size)
    hb = system.getForce(0)
    print(f'\n2. synthetic system: {hb.getNumDonors()} donors, {hb.getNumAcceptors()} acceptors, {box:.1f} nm cubic box')

    def context(use_plugin, precision, **env):
        os.environ['HBONDNL_DISABLE'] = '0' if use_plugin else '1'
        os.environ['HBONDNL_MIN_PAIRS'] = '0'
        for key, value in env.items():
            os.environ[key] = str(value)
        try:
            integ = openmm.VerletIntegrator(0.0001*unit.picosecond)
            ctx = openmm.Context(system, integ, platform, {'Precision': precision, 'DeviceIndex': str(gpu)})
        finally:
            for key in env:
                os.environ.pop(key, None)
        ctx.setPositions(pos)
        return ctx, integ

    def energy_forces(ctx):
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.array(st.getForces(asNumpy=True)._value, dtype=np.float64)

    def difference(a, b):
        return abs(a[0]-b[0])/max(1.0, abs(b[0])), np.abs(a[1]-b[1]).max()/max(1.0, np.abs(b[1]).max())

    try:
        # is the plugin's kernel the one that runs?  It reports on stderr.
        with tempfile.TemporaryFile(mode='w+') as tmp:
            sys.stderr.flush()
            saved = os.dup(2)
            os.dup2(tmp.fileno(), 2)
            try:
                ctx, integ = context(True, 'mixed', HBONDNL_VERBOSE=1)
                ctx.getState(getEnergy=True)
                del ctx, integ
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
                os.close(saved)
            tmp.seek(0)
            report = tmp.read()
        active = '[HbondNL] test HBForce: neighbour list for' in report
        check('neighbour-list kernel is the one in use', active,
              '' if active else (report.strip() or 'the plugin printed nothing, so it is not registered on the CUDA platform'))
        if not active:
            return finish()

        print('\n3. plugin against the stock kernel')
        rng = np.random.default_rng(1)
        for precision, tol_e, tol_f in (('mixed', 1e-5, 1e-4), ('double', 1e-10, 1e-8)):
            stock, _ = context(False, precision)
            nl, _ = context(True, precision)
            e_stock = energy_forces(stock)
            de, df = difference(energy_forces(nl), e_stock)
            check(f'{precision} precision, start', de <= tol_e and df <= tol_f,
                  f'E = {e_stock[0]:.3f} kJ/mol, relative dE {de:.1e}, relative max|dF| {df:.1e}')
            # move the particles in small steps: the list is reused, then rebuilt
            x = pos.copy()
            worst = [0.0, 0.0]
            for _ in range(12):
                x = x + rng.normal(0, 0.03, x.shape)
                stock.setPositions(x)
                nl.setPositions(x)
                de, df = difference(energy_forces(nl), energy_forces(stock))
                worst = [max(worst[0], de), max(worst[1], df)]
            check(f'{precision} precision, 12 displaced configurations', worst[0] <= tol_e and worst[1] <= tol_f,
                  f'largest relative dE {worst[0]:.1e}, relative max|dF| {worst[1]:.1e}')
            del stock, nl

        stock, _ = context(False, 'double')
        nl, _ = context(True, 'double', HBONDNL_INITIAL_CELL_CAPACITY=1, HBONDNL_INITIAL_NEIGHBORS=1, HBONDNL_CHECK_INTERVAL=2)
        ref = energy_forces(stock)
        worst = [0.0, 0.0]
        for _ in range(12):                           # the list starts too small and grows
            de, df = difference(energy_forces(nl), ref)
            worst = [max(worst[0], de), max(worst[1], df)]
        check('neighbour list that starts too small and grows', worst[0] <= 1e-10 and worst[1] <= 1e-8,
              f'largest relative dE {worst[0]:.1e}, relative max|dF| {worst[1]:.1e}')
        del stock, nl

        if not quick:
            print('\n4. speed of this force alone (information only)')
            times = {}
            for label, use_plugin in (('stock kernel', False), ('plugin', True)):
                ctx, integ = context(use_plugin, 'mixed')
                integ.step(50)
                ctx.getState(getEnergy=True)
                best = 1e9
                for _ in range(3):
                    t = time.time()
                    integ.step(200)
                    ctx.getState(getEnergy=True)
                    best = min(best, (time.time()-t)/200)
                times[label] = best
                print(f'  {label:12s} {best*1e3:8.4f} ms per step', flush=True)
                del ctx, integ
            print(f"  the plugin is {times['stock kernel']/times['plugin']:.1f} times faster on this force at this size")
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return finish()


def main():
    """Command-line entry point (``hbondtest``)."""
    parser = argparse.ArgumentParser(
        prog='hbondtest',
        description='Test the installation of the HbondNL plugin (neighbour list for CustomHbondForce on CUDA).')
    parser.add_argument('--lib', default=None, help='test this libHbondNL.so instead of the installed one')
    parser.add_argument('--gpu', default='0', help='CUDA device index (default: 0)')
    parser.add_argument('--size', type=int, default=20000, help='number of residues in the synthetic system (default: 20000)')
    parser.add_argument('--quick', action='store_true', help='skip the speed comparison')
    args = parser.parse_args()
    sys.exit(0 if run(lib=args.lib, gpu=args.gpu, size=args.size, quick=args.quick) else 1)


if __name__ == '__main__':
    main()
