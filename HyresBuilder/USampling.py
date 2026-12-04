"""
Umbrella sampling and WHAM analysis
=====================================

This module provides utilities for setting up and running umbrella sampling
simulations with OpenMM, and analysing the resulting CV trajectories with the
external Grossfield WHAM program to produce a potential of mean force (PMF).

The umbrella sampling workflow was designed based on the `OpenMM umbrella
sampling tutorial`_. PMF computation is delegated to the `Grossfield WHAM
program`_; full documentation for the WHAM binary is available in the
`WHAM documentation`_.

Workflow
--------
The CV throughout is the distance between the (mass-weighted) centres of two
atom groups; in a periodic System it is the minimum-image distance, so each
group must be smaller than half the box in every direction. Every SMD / umbrella helper
installs the ``CustomCVForce`` bias ``0.5*fc_pull*(cv-r0)^2`` (named
``'US_pulling_force'``, global parameters ``fc_pull`` and ``r0``) in the
System, replacing the bias of any earlier helper call, reinitializes the
Context and leaves the force in place.

1. **Define windows** – :func:`US_define_windows` returns evenly spaced CV
   target values between two endpoints.
2. **Steer to start** – :func:`US_initial_windows` uses SMD to pull the
   COM distance down to the first window target before production.
3. **Generate window structures** – :func:`US_create_windows` uses SMD to
   sweep from the start to the end CV, saving a PDB file at each window.
4. **Production sampling** – :func:`US_collect_cv` applies a harmonic bias at
   each window and records the CV time series.
5. **Generate metafile** – :func:`US_gen_metafile` writes the metafile that
   maps each CV trajectory to its restraint parameters.
6. **Compute PMF** – :func:`wham` (or the ``gfwham`` command-line entry point)
   optionally generates the metafile and then delegates PMF computation to the
   `Grossfield WHAM program`_ via a ``wham`` subprocess call.  Optionally,
   :func:`wham_block_average` performs a two-block error analysis by splitting
   each window's CV trajectory in half, running WHAM independently on each
   half, and reporting the mean PMF with per-bin error estimates.

Input file formats
------------------
**Metafile** (e.g. ``metafile.txt``) — one umbrella window per line.
Blank lines and lines starting with ``#`` are ignored::

    cv_values_window_0.txt   0.76   71.70172084130019
    cv_values_window_1.txt   1.01   71.70172084130019
    ...

Columns (whitespace-separated):

1. Path to the CV trajectory file.
2. Restraint centre :math:`r_k^0` (same units as the CV).
3. Harmonic force constant :math:`K_k` in the WHAM binary's energy units,
   i.e. kcal mol⁻¹ nm⁻² for the standard Grossfield build.
   :func:`US_gen_metafile` takes the simulation value in kJ mol⁻¹ nm⁻² (as
   the sampling helpers do) and writes it divided by 4.184.

Notes from the Grossfield WHAM manual and source (v2.0.4 and v2.1.0):

* WHAM assumes the bias :math:`V = \\frac{1}{2}K(x - x_0)^2`, the same form as
  the ``0.5*fc_pull*(cv-r0)^2`` bias used here, so no factor of 2 is needed.
* WHAM works in kcal/mol by default (``k_B_DEFAULT`` in ``wham.h``), and
  :func:`wham` passes no ``units`` argument, hence the division by 4.184.
  The 2.1.0 ``units`` option only offers LAMMPS unit sets (``real`` is
  kcal/mol; there is no kJ/mol choice); a kJ/mol ``wham`` needs
  ``k_B_DEFAULT`` changed in ``wham.h`` before building, and then the 4.184
  conversion must be dropped.
* No decorrelation time ("correl time") column is written, so ``--MC``
  bootstrapping treats every recorded CV value as independent and
  underestimates the uncertainty when samples are correlated.
* CV values outside the histogram range (MIN, MAX) are ignored by WHAM.

**CV trajectory file** (e.g. ``cv_values_window_0.txt``) — two columns::

    0.000000e+00   7.634050e-01
    1.000000e+00   6.905046e-01
    ...

Column 0 is the record index written by :func:`US_collect_cv` (ignored);
column 1 is the CV value.

**PMF output file** (e.g. ``pmf.txt``) — standard Grossfield WHAM output
(two columns: bin centre and free energy) when running in normal or MC mode.
In block-average mode the output has three columns::

    # CV    PMF_mean (kcal/mol)    PMF_error (kcal/mol)
    0.500000    0.000000    0.031724
    0.600000    0.412803    0.018950
    ...

The third column is half the absolute difference between the two block PMFs,
:math:`\\sigma_b = |A_1(r) - A_2(r)| / 2`, a standard two-block error estimate.
Bins where either block has no data are written as ``nan``.

WHAM equations
--------------
The Grossfield WHAM program solves the histogram-based self-consistent
equations (see `WHAM documentation`_):

.. math::

    f_k^{-1} = \\sum_{b}
        \\frac{H_b}
             {\\sum_j N_j f_j \\exp(-\\beta U_j(r_b))}

where :math:`U_k(r) = \\frac{1}{2} K_k (r - r_k^0)^2` is the harmonic
restraint of window *k*, :math:`H_b` is the total histogram count in bin *b*
across all trajectories, :math:`r_b` is the bin centre, :math:`N_j` is the
number of samples in window *j*, and :math:`\\beta = 1/k_\\mathrm{B}T`.
Once converged, the unbiased PMF is:

.. math::

    A(r) = -k_\\mathrm{B} T \\ln P^0(r)

Examples
--------
**Python API:**

.. code-block:: python

    from HyresBuilder.USampling import US_define_windows, US_gen_metafile, wham
    import sys

    # 1. Build metafile (fc_pull in kJ mol-1 nm-2, as used in US_collect_cv)
    windows = US_define_windows(r0=0.5, r1=5.5, window_num=18)
    US_gen_metafile(windows, fc_pull=300.0, metafile='metafile.txt')

    # 2. Compute PMF via the Grossfield WHAM binary
    sys.argv = ['wham.py', 'metafile.txt', '0.5', '5.5', '18', '300',
                '--temp', '300', '--bins', '100', '--pmf', 'pmf.txt',
                '--no-gen-metafile']
    wham()

    # 3. Block-average PMF with error estimates
    sys.argv = ['wham.py', 'metafile.txt', '0.5', '5.5', '18', '300',
                '--temp', '300', '--bins', '100', '--pmf', 'pmf.txt',
                '--no-gen-metafile', '--block']
    wham()

**Command line (via the** ``gfwham`` **entry point):**

.. code-block:: bash

    # Generate metafile then compute the PMF
    gfwham metafile.txt 0.5 5.5 18 300 --temp 300 --bins 100

    # Skip metafile generation (metafile already exists)
    gfwham metafile.txt 0.5 5.5 18 300 --no-gen-metafile

    # Enable Monte Carlo error estimation (Grossfield WHAM MC mode)
    gfwham metafile.txt 0.5 5.5 18 300 --no-gen-metafile --MC 50 --seed 42

    # Two-block error analysis (splits each CV trajectory in half)
    gfwham metafile.txt 0.5 5.5 18 300 --no-gen-metafile --block

.. note::

    The ``wham`` binary (Grossfield lab) must be installed and available on
    ``PATH``.  Download it from the `Grossfield WHAM program`_ page and consult
    the `WHAM documentation`_ for installation instructions and a full
    description of all options.  The call signature used internally is::

        wham <min> <max> <bins> <tol> <temp> 0 <metafile> <pmf> [MC] [seed]

    The simulation helpers use nanometers and kJ mol⁻¹ nm⁻²; the WHAM
    binary works in kcal/mol, so metafile force constants are in
    kcal mol⁻¹ nm⁻² (:func:`US_gen_metafile` converts) and the PMF is reported
    in kcal/mol.  In normal and MC mode the WHAM output is appended to
    ``wham.log``; the command exits with an error if ``wham`` is missing,
    fails, or writes no PMF.

    Block-average mode writes a separate log file named after the PMF output
    (extension replaced by ``_block.log``, e.g. ``pmf_block.log``) and requires
    each CV trajectory to contain at least two frames.  ``--MC``/``--seed``
    are passed on to each block's WHAM run when ``--block`` is given.

.. _OpenMM umbrella sampling tutorial: https://openmm.github.io/openmm-cookbook/latest/notebooks/cookbook/Umbrella%20Sampling.html
.. _Grossfield WHAM program: http://membrane.urmc.rochester.edu/?page_id=126
.. _WHAM documentation: http://membrane.urmc.rochester.edu/sites/default/files/wham/doc.pdf
"""

import numpy as np
import os
from openmm.unit import *
from openmm.app import *
from openmm import *


# ---------------------------------------------------------------------------
# Umbrella sampling helpers
# ---------------------------------------------------------------------------

PULLING_FORCE_NAME = 'US_pulling_force'


def _distance_cv(system, group1, group2):
    """Distance between the centres of two atom groups, as a ``CustomCentroidBondForce``.

    In a periodic System the distance uses the minimum image (the CUDA platform
    wraps molecules into the box, so a non-periodic distance jumps by a box
    length when the groups lie on opposite sides of a box face). Each group
    must then be smaller than half the box in every direction.
    """
    cv = CustomCentroidBondForce(2, 'r; r = distance(g1, g2)')
    grp1, grp2 = cv.addGroup(group1), cv.addGroup(group2)
    cv.addBond([grp1, grp2])
    cv.setUsesPeriodicBoundaryConditions(system.usesPeriodicBoundaryConditions())
    return cv


def _set_pulling_force(system, sim, cv, fc_pull, r0):
    """Install the harmonic bias ``0.5*fc_pull*(cv-r0)^2`` on *system*.

    Any bias added earlier by these helpers (a ``CustomCVForce`` named
    ``PULLING_FORCE_NAME``) is removed first, so calling the helpers one after
    another replaces the bias instead of stacking a second force that shares
    the global parameters ``fc_pull`` and ``r0``. The context is then
    reinitialized with its state preserved, and ``fc_pull`` and ``r0`` are set
    to the new values (a preserved state would otherwise keep the old ones).

    Returns:
        tuple: ``(force, index)`` of the new ``CustomCVForce`` in *system*.
    """
    for i in reversed(range(system.getNumForces())):
        if system.getForce(i).getName() == PULLING_FORCE_NAME:
            system.removeForce(i)
    force = CustomCVForce('0.5*fc_pull*(cv-r0)^2')
    force.setName(PULLING_FORCE_NAME)
    force.addGlobalParameter('fc_pull', fc_pull)
    force.addGlobalParameter('r0', r0)
    force.addCollectiveVariable('cv', cv)
    index = system.addForce(force)
    sim.context.reinitialize(preserveState=True)
    # preserveState restores the previous values of fc_pull/r0, so set them explicitly
    sim.context.setParameter('fc_pull', fc_pull)
    sim.context.setParameter('r0', r0)
    return force, index


def US_define_windows(r0, r1, window_num):
    """Define umbrella sampling window target CV values.

    Parameters
    ----------
    r0 : float
        Starting CV value (nanometers).
    r1 : float
        Ending CV value (nanometers).
    window_num : int
        Number of evenly spaced windows between *r0* and *r1* inclusive.

    Returns
    -------
    windows : numpy.ndarray, shape (window_num,)
        Evenly spaced CV target values in nanometers.
    """
    return np.linspace(r0, r1, window_num)


def US_initial_windows(system, sim, group1, group2, r0,
                        rcut=0.5, fc_pull=1000.0, v_pull=0.01,
                        total_steps=100000, increment_steps=2):
    """Steer the system to the first umbrella window via SMD.

    A harmonic bias ``0.5*fc_pull*(cv-r0)^2`` (``CustomCVForce``) is applied
    to the COM distance between *group1* and *group2*.  The anchor starts at
    the current CV and is moved *down* at *v_pull* toward *r0*, clamped once
    it reaches the target (this only pulls the groups together).  If the CV
    is already ``<= r0`` no steps are run.  The simulation stops early when
    the CV crosses ``r0 + rcut``.  The final structure is always written to
    ``init.pdb`` in the current directory.

    Parameters
    ----------
    system : openmm.System
        System object; the pulling force is added in place.
    sim : openmm.app.Simulation
        Running simulation whose context is reinitialized (state preserved)
        after the force is added.
    group1 : list[int]
        Atom indices for the first centroid group (e.g. the protein).
    group2 : list[int]
        Atom indices for the second centroid group (e.g. the ligand).
    r0 : float
        Target COM–COM distance (nanometers).
    rcut : float, optional
        Tolerance around *r0* used as the stopping criterion; SMD stops
        when ``cv <= r0 + rcut``.  Default is ``0.5``.
    fc_pull : float, optional
        Harmonic force constant (kJ mol⁻¹ nm⁻²).
        Default is ``1000.0``.
    v_pull : float, optional
        Pulling velocity (nm ps⁻¹).  Default is ``0.01``.
    total_steps : int, optional
        Maximum integration steps.  Default is ``100000``.
    increment_steps : int, optional
        Steps between CV checks and anchor updates.  Default is ``2``.

    Returns
    -------
    None
        Writes the final structure to ``init.pdb``.

    Raises
    ------
    ValueError
        If *r0* is negative.

    Notes
    -----
    A stall-detection heuristic warns if the CV moves less than 5 % of
    the expected displacement over a sliding window of
    ``20000 // increment_steps`` increments.  This usually indicates a
    conflicting force on the system.

    The pulling force (``'US_pulling_force'``) stays in *system* afterwards,
    with the anchor left at its last value; the next helper call replaces it.
    """
    if float(r0) < 0:
        raise ValueError(f'r0 must be >= 0 nm, got {r0}')

    cv = _distance_cv(system, group1, group2)

    fc_pull = fc_pull * kilojoule_per_mole / (unit.nanometers ** 2)
    v_pull  = v_pull  * unit.nanometers / unit.picosecond
    dt      = sim.integrator.getStepSize()
    r0_nm   = float(r0)

    pullingForce, force_index = _set_pulling_force(system, sim, cv, fc_pull, r0_nm * unit.nanometers)

    current_cv_value = pullingForce.getCollectiveVariableValues(sim.context)[0]
    print(f'SMD start: r = {current_cv_value:.4f} nm  |  target r0 = {r0_nm:.4f} nm  '
          f'|  force_index = {force_index}')

    if current_cv_value <= r0_nm:
        print(f'CV already at target ({current_cv_value:.4f} nm <= {r0_nm:.4f} nm). Skipping SMD.')
    else:
        anchor_nm  = current_cv_value
        sim.context.setParameter('r0', anchor_nm * unit.nanometers)

        step_displacement_nm = (v_pull * dt * increment_steps).value_in_unit(unit.nanometers)
        log_every            = max(1, 5000  // increment_steps)
        stall_check_every    = max(1, 20000 // increment_steps)
        stall_threshold      = step_displacement_nm * stall_check_every * 0.05
        cv_at_last_check     = current_cv_value
        reached              = False

        for i in range(total_steps // increment_steps):
            sim.step(increment_steps)
            current_cv_value = pullingForce.getCollectiveVariableValues(sim.context)[0]

            anchor_nm = max(anchor_nm - step_displacement_nm, r0_nm)
            sim.context.setParameter('r0', anchor_nm * unit.nanometers)

            if i % log_every == 0:
                print(f'step {i * increment_steps:>8d}  |  '
                      f'r = {current_cv_value:.4f} nm  |  anchor = {anchor_nm:.4f} nm')

            if i > 0 and i % stall_check_every == 0:
                cv_change = abs(cv_at_last_check - current_cv_value)
                if cv_change < stall_threshold:
                    print(f'WARNING: CV moved only {cv_change:.6f} nm over the last '
                          f'{stall_check_every * increment_steps} steps '
                          f'(expected ~{step_displacement_nm * stall_check_every:.4f} nm). '
                          f'Check for conflicting forces via system.getForces().')
                cv_at_last_check = current_cv_value

            if current_cv_value <= (r0_nm + rcut):
                print(f'Target reached: r = {current_cv_value:.4f} nm '
                      f'at step {i * increment_steps}')
                reached = True
                break

        if not reached:
            print(f'WARNING: target r0 not reached after {total_steps} steps. '
                  f'Final r = {current_cv_value:.4f} nm.')

    state  = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
    with open('init.pdb', 'w') as outfile:
        PDBFile.writeFile(sim.topology, state.getPositions(), outfile)


def US_create_windows(system, sim, group1, group2, r0, r1, window_num,
                       fc_pull=1000.0, v_pull=0.01,
                       total_steps=100000, increment_steps=10):
    """Generate umbrella sampling window structures via SMD.

    A COM-distance CV is defined between *group1* and *group2*, and a
    harmonic bias ``0.5*fc_pull*(cv-r0)^2`` is anchored at the CV value at
    the start of the call.  If that value is above the first target *r0*,
    the anchor is first moved inward at *v_pull* (stopping at *r0*) until
    the CV reaches *r0* (``cv <= r0``), where window 0 is saved.  The anchor
    then moves outward at *v_pull* (not clamped at *r1*), pulling the groups
    apart, and each further window is saved when the CV reaches its target
    (``cv >= target``).  If the starting CV is at or below *r0*, only the
    outward pull is done.  After the run the saved coordinates are written as
    ``window_<i>.pdb`` in the current directory.  The loop stops once all
    windows are captured.  A warning is printed for every window saved more
    than half a window spacing from its target.

    Parameters
    ----------
    system : openmm.System
        System object; the pulling force is added in place.
    sim : openmm.app.Simulation
        Running simulation whose context is reinitialized (state preserved)
        after the force is added.
    group1 : list[int]
        Atom indices for the first centroid group (e.g. the protein).
    group2 : list[int]
        Atom indices for the second centroid group (e.g. the ligand).
    r0 : float
        First window target (nanometers).
    r1 : float
        Ending CV value; the furthest window target (nanometers).
    window_num : int
        Number of evenly spaced windows between *r0* and *r1* inclusive.
    fc_pull : float, optional
        Harmonic force constant (kJ mol⁻¹ nm⁻²).
        Default is ``1000.0``.
    v_pull : float, optional
        Pulling velocity (nm ps⁻¹).  Default is ``0.01``.
    total_steps : int, optional
        Total integration steps during SMD.  Default is ``100000``.
    increment_steps : int, optional
        Steps between CV checks and anchor updates.  Default is ``10``.

    Returns
    -------
    windows : numpy.ndarray, shape (window_num,)
        CV target values (nanometers) for each window.

    Notes
    -----
    * The pulling force (``'US_pulling_force'``) stays in *system*; the next
      helper call replaces it. To remove it, find the force with that name
      and call ``system.removeForce(index)``.
    * Coordinates are saved with ``enforcePeriodicBox=False`` to keep
      molecules whole across PBC boundaries.
    * Fewer than *window_num* PDB files are written if the simulation
      ends before all targets are reached; a warning is printed in that
      case.
    """
    print('#create windows:')

    cv = _distance_cv(system, group1, group2)

    fc_pull = fc_pull * kilojoule_per_mole / (unit.nanometers ** 2)
    v_pull  = v_pull  * unit.nanometers / unit.picosecond
    dt      = sim.integrator.getStepSize()

    r1_nm  = float(r1)
    windows       = np.linspace(float(r0), r1_nm, window_num)
    window_coords = []
    window_index  = 0
    tolerance     = 0.5 * (windows[1] - windows[0]) if window_num > 1 else np.inf

    # anchor the bias at the current CV, so pulling starts smoothly in either direction
    pullingForce, _ = _set_pulling_force(system, sim, cv, fc_pull, float(r0) * unit.nanometers)
    r_start = pullingForce.getCollectiveVariableValues(sim.context)[0]
    r0_nm   = r_start
    r0_qty  = r0_nm * unit.nanometers
    sim.context.setParameter('r0', r0_qty)
    print(f'SMD pulling: start r = {r_start:.4f} nm, first window target = {windows[0]:.4f} nm')

    # start above the first target: pull back to it first, then pull outward
    pull_in = r_start > windows[0]
    if pull_in:
        print(f'start r is above the first target: pulling back to {windows[0]:.4f} nm first')
    log_every = max(1, 5000 // increment_steps)

    for i in range(total_steps // increment_steps):
        sim.step(increment_steps)
        current_cv_value = pullingForce.getCollectiveVariableValues(sim.context)[0]

        if i % log_every == 0:
            print(f'r0 = {r0_nm:.4f} nm  |  r = {current_cv_value:.4f} nm')

        step_nm = (v_pull * dt * increment_steps).value_in_unit(unit.nanometers)
        if pull_in:
            r0_nm = max(r0_nm - step_nm, windows[0])
        else:
            r0_nm += step_nm
        r0_qty = r0_nm * unit.nanometers
        sim.context.setParameter('r0', r0_qty)

        if window_index >= len(windows):
            break
        if pull_in:
            reached = current_cv_value <= windows[window_index]
        else:
            reached = current_cv_value >= windows[window_index]
        if reached:
            pull_in = False                     # window 0 reached on the way back: pull outward from now on
            print(f'saving window {window_index}: target={windows[window_index]:.4f} nm  '
                  f'r={current_cv_value:.4f} nm')
            if abs(current_cv_value - windows[window_index]) > tolerance:
                print(f'WARNING: window {window_index} saved {current_cv_value - windows[window_index]:+.4f} nm '
                      f'from its target (more than half the window spacing).')
            state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            window_coords.append(state.getPositions())
            window_index += 1

        if window_index >= window_num:
            print('All windows captured.')
            break

    if window_index < window_num:
        print(f'WARNING: only {window_index}/{window_num} windows captured. '
              f'Consider increasing total_steps or decreasing v_pull.')

    for i, coords in enumerate(window_coords):
        with open(f'window_{i}.pdb', 'w') as outfile:
            PDBFile.writeFile(sim.topology, coords, outfile)

    return windows


def US_collect_cv(system, sim, group1, group2, window_index, windows,
                   fc_pull=300.0, total_steps=20000000, record_steps=1000):
    """Run umbrella sampling for one window and record the CV time series.

    Applies a harmonic bias ``0.5*fc_pull*(cv-r0)^2`` centred at
    ``windows[window_index]``, runs 1000 unrecorded equilibration steps,
    then runs *total_steps* steps recording the CV every *record_steps*
    steps, and writes the CV values to
    ``cv_values_window_{window_index}.txt`` in the current directory.  Each
    record is written and flushed as it is taken, so a run stopped early
    keeps every record up to that point (the file is overwritten when the
    window is run again).  The
    bias force (``'US_pulling_force'``) stays in *system* afterwards; the next
    helper call replaces it.

    Parameters
    ----------
    system : openmm.System
        System object; the bias force is added in place.
    sim : openmm.app.Simulation
        Running simulation whose context is reinitialized (state preserved)
        after the force is added.  Positions should already be at this
        window, e.g. loaded from ``window_<i>.pdb``.
    group1 : list[int]
        Atom indices for the first centroid group (e.g. the protein).
    group2 : list[int]
        Atom indices for the second centroid group (e.g. the ligand).
    window_index : int
        Index into *windows* specifying which window to sample.
    windows : numpy.ndarray
        Array of window target CV values (nanometers) as returned by
        :func:`US_define_windows` or :func:`US_create_windows`.
    fc_pull : float, optional
        Harmonic force constant (kJ mol⁻¹ nm⁻²).
        Default is ``300.0``.
    total_steps : int, optional
        Total number of production integration steps.  Default is
        ``20000000``.
    record_steps : int, optional
        Steps between CV recordings.  Default is ``1000``.

    Returns
    -------
    None
        Writes ``cv_values_window_{window_index}.txt`` with two columns:
        record index (0, 1, 2, ...) and instantaneous CV value (nanometers),
        one line per record as the simulation runs.
    """
    print("define the CV:")
    cv = _distance_cv(system, group1, group2)

    fc_pull = fc_pull * kilojoule_per_mole / (unit.nanometers ** 2)

    print('running window', window_index)
    r0 = windows[window_index] * unit.nanometers

    pullingForce, _ = _set_pulling_force(system, sim, cv, fc_pull, r0)
    sim.context.setParameter('r0', r0)
    sim.step(1000)

    # write each record as it is taken, so an interrupted run keeps its data
    with open(f'cv_values_window_{window_index}.txt', 'w') as cv_file:
        for i in range(total_steps // record_steps):
            sim.step(record_steps)
            current_cv_value = pullingForce.getCollectiveVariableValues(sim.context)
            cv_file.write(f'{i:.18e} {current_cv_value[0]:.18e}\n')   # same format as np.savetxt
            cv_file.flush()
    print('Completed window', window_index)


def US_gen_metafile(windows, fc_pull=300.0, metafile='metafile.txt'):
    """Write a WHAM metafile from the window targets and force constant.

    Parameters
    ----------
    windows : numpy.ndarray
        Array of window target CV values (nanometers) as returned by
        :func:`US_define_windows` or :func:`US_create_windows`.
    fc_pull : float, optional
        Harmonic force constant used during sampling, in kJ mol⁻¹ nm⁻² (the
        same value passed to :func:`US_collect_cv`).  It is written to the
        third column divided by 4.184, i.e. in kcal mol⁻¹ nm⁻², the unit the
        Grossfield WHAM binary reads.  Default is ``300.0``.
    metafile : str, optional
        Output filename.  Default is ``'metafile.txt'``.

    Returns
    -------
    None
        Writes *metafile* with one line per window formatted as::

            cv_values_window_{i}.txt   {window_target}   {fc_pull / 4.184}
    """
    fc_kcal = fc_pull / 4.184          # kJ mol-1 nm-2 -> kcal mol-1 nm-2 for WHAM
    lines = [f'cv_values_window_{i}.txt {windows[i]} {fc_kcal}\n'
             for i in range(len(windows))]
    with open(metafile, 'w') as f:
        f.writelines(lines)


# ---------------------------------------------------------------------------
# WHAM
# ---------------------------------------------------------------------------
def wham_block_average(metafile, min_cv, max_cv, bins, tol, temp, pmf_out, MC=0, seed=12345):
    """Two-block error analysis of the PMF with the Grossfield ``wham`` binary.

    Each window's CV trajectory listed in *metafile* is split into two equal
    halves (the last frame is dropped if the frame count is odd); WHAM is run
    independently on each half and the mean and half-difference of the two
    PMFs are written per bin.

    Parameters
    ----------
    metafile : str
        WHAM metafile (``cv_file  centre  force_constant``; blank and ``#``
        lines ignored).  Force constants must be in WHAM's units
        (kcal mol⁻¹ nm⁻²).
    min_cv, max_cv : float
        Histogram range of the CV.
    bins : int
        Number of histogram bins.
    tol : float
        WHAM convergence tolerance.
    temp : float
        Temperature in Kelvin.
    pmf_out : str
        Output file: three columns ``CV  PMF_mean  PMF_error`` (kcal/mol);
        bins where either block PMF is not finite are written as ``nan``.
    MC : int, optional
        Number of WHAM Monte Carlo bootstrap trials passed to each block run
        (0 = none).  Default ``0``.
    seed : int, optional
        Random seed for the MC trials.  Default ``12345``.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the metafile has no entries, or a CV file has fewer than 2 frames.
    RuntimeError
        If a WHAM run fails or produces no output.

    Notes
    -----
    Block files are written to a temporary directory that is removed
    afterwards.  WHAM's stdout/stderr are appended to ``pmf_out`` with its
    extension replaced by ``_block.log``.  ``wham`` must be on ``PATH``.
    """
    import tempfile, shutil, subprocess
    import numpy as np

    # ── 1. Parse the metafile ──────────────────────────────────────────────
    entries = []
    with open(metafile) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            entries.append((parts[0], parts[1], parts[2]))

    if not entries:                                              # ✅ guard #6
        raise ValueError(f"No valid entries found in metafile: {metafile}")

    log_file = os.path.splitext(pmf_out)[0] + '_block.log'

    # ── 2. Build two block metafiles in a temp directory ──────────────────
    tmpdir = tempfile.mkdtemp(prefix='wham_block_')
    try:
        block_metafiles = [
            os.path.join(tmpdir, 'block0.meta'),
            os.path.join(tmpdir, 'block1.meta'),
        ]
        block_handles = [open(f, 'w') for f in block_metafiles]

        try:                                                     # ✅ fix #3
            for win_idx, (cv_file, center, fc) in enumerate(entries):
                data = np.loadtxt(cv_file)
                N    = len(data)
                half = N // 2

                if half == 0:                                    # ✅ fix #4
                    raise ValueError(
                        f"CV file '{cv_file}' has fewer than 2 frames ({N}); "
                        "cannot split into two blocks."
                    )

                blocks = [data[:half], data[half: half * 2]]

                for b_idx, block_data in enumerate(blocks):
                    block_cv = os.path.join(                     # ✅ fix #2
                        tmpdir, f'block{b_idx}_win{win_idx}.dat'
                    )
                    np.savetxt(block_cv, block_data, fmt='%.10g')
                    block_handles[b_idx].write(f'{block_cv}\t{center}\t{fc}\n')
        finally:
            for fh in block_handles:
                fh.close()

        # ── 3. Run WHAM for each block ─────────────────────────────────────
        pmf_files = []
        for b_idx, bmeta in enumerate(block_metafiles):
            bpmf = os.path.join(tmpdir, f'pmf_block{b_idx}.txt')
            pmf_files.append(bpmf)
            cmd = [
                'wham',
                str(min_cv), str(max_cv), str(bins),
                str(tol), str(temp), '0',
                bmeta, bpmf,
            ]
            if MC > 0:
                cmd += [str(MC), str(seed)]

            with open(log_file, 'a') as log:                    # ✅ fix #1
                result = subprocess.run(cmd, stdout=log, stderr=log)

            if result.returncode != 0:
                raise RuntimeError(
                    f"WHAM failed for block {b_idx} (exit code {result.returncode}). "
                    f"See {log_file} for details."
                )

            if not os.path.exists(bpmf):                        # belt-and-suspenders
                raise RuntimeError(
                    f"WHAM exited cleanly but produced no output: {bpmf}. "
                    f"See {log_file} for details."
                )

        # ── 4. Read both PMFs ──────────────────────────────────────────────
        def read_pmf(path):
            xs, ys = [], []
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    xs.append(float(parts[0]))
                    ys.append(float(parts[1]))
            return np.array(xs), np.array(ys)

        cv0, pmf0 = read_pmf(pmf_files[0])
        _,   pmf1 = read_pmf(pmf_files[1])

        # ── 5. Average and error ───────────────────────────────────────────
        valid    = np.isfinite(pmf0) & np.isfinite(pmf1)
        pmf_mean = np.where(valid, (pmf0 + pmf1) / 2.0,   np.nan)
        pmf_err  = np.where(valid, np.abs(pmf0 - pmf1) / 2.0, np.nan)

        # ── 6. Write output ────────────────────────────────────────────────
        with open(pmf_out, 'w') as out:
            out.write('# CV\tPMF_mean (kcal/mol)\tPMF_error (kcal/mol)\n')
            for x, y, e in zip(cv0, pmf_mean, pmf_err):
                if np.isnan(y):
                    out.write(f'{x:.6f}\tnan\tnan\n')
                else:
                    out.write(f'{x:.6f}\t{y:.6f}\t{e:.6f}\n')

        print(f'[block average] PMF written to {pmf_out}  (log: {log_file})')

    finally:
        shutil.rmtree(tmpdir)


def wham():
    """Command-line entry point for the ``gfwham`` script.

    Usage::

        gfwham METAFILE MIN MAX WINDOW_NUM FC_PULL [--temp 298] [--bins 50]
               [--tol 1e-6] [--pmf pmf.txt] [--no-gen-metafile]
               [--MC 0] [--seed 12345] [--block]

    Arguments are read from ``sys.argv``.  Unless ``--no-gen-metafile`` is
    given, METAFILE is (over)written by :func:`US_gen_metafile` with
    WINDOW_NUM windows evenly spaced from MIN to MAX and force constant
    FC_PULL (kJ mol⁻¹ nm⁻²), written as FC_PULL / 4.184 in kcal mol⁻¹ nm⁻².  WINDOW_NUM
    and FC_PULL are required positionals even with ``--no-gen-metafile``,
    where they are unused (the existing metafile must already be in
    kcal mol⁻¹ nm⁻²).  MIN and MAX are also the WHAM histogram range.

    With ``--block`` :func:`wham_block_average` is run; otherwise
    ``wham MIN MAX BINS TOL TEMP 0 METAFILE PMF [MC SEED]`` is executed
    (MC and SEED only if ``--MC`` > 0) with output appended to ``wham.log``;
    it exits with an error if ``wham`` is not on ``PATH``, returns a non-zero
    status, or does not write PMF.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a WHAM metafile and compute the PMF from "
                    "umbrella sampling CV trajectories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required positional
    parser.add_argument('metafile',    help='Path to the metafile (columns: cv_file  restraint_center  force_constant (kcal mol-1 nm-2))')
    parser.add_argument('min',         type=float, help='Lower CV bound for the PMF histogram')
    parser.add_argument('max',         type=float, help='Upper CV bound for the PMF histogram')
    parser.add_argument('window_num',  type=int,   help='Number of umbrella sampling windows')
    parser.add_argument('fc_pull',     type=float, help='Harmonic force constant (kJ mol-1 nm-2)')

    # Optional
    parser.add_argument('--temp',            type=float, default=298.0,  help='Simulation temperature in Kelvin')
    parser.add_argument('--bins',            type=int,   default=50,     help='Number of PMF histogram bins')
    parser.add_argument('--tol',             type=float, default=1e-6,   help='Tolerance for WHAM convergence')
    parser.add_argument('--pmf',                         default='pmf.txt', help='Output file for the PMF')
    parser.add_argument('--no-gen-metafile', action='store_true',        help='Skip metafile generation (use existing metafile)')
    parser.add_argument('--MC',              type=int,   default=0,      help='Number of Monte Carlo steps')
    parser.add_argument('--seed',            type=int,   default=12345,  help='Random seed for Monte Carlo sampling')
    parser.add_argument('--block',           action='store_true',
                        help='Block-average PMF: split each window trajectory in two, '
                             'run WHAM on each half, report mean ± half-difference per bin')

    args = parser.parse_args()

    # ── metafile generation ────────────────────────────────────────────────
    if not args.no_gen_metafile:
        windows  = US_define_windows(r0=args.min, r1=args.max, window_num=args.window_num)
        US_gen_metafile(windows, fc_pull=args.fc_pull, metafile=args.metafile)

    # ── PMF calculation ────────────────────────────────────────────────────
    if args.block:
        wham_block_average(
            metafile=args.metafile,
            min_cv=args.min, max_cv=args.max,
            bins=args.bins,  tol=args.tol,   temp=args.temp,
            pmf_out=args.pmf,
            MC=args.MC,      seed=args.seed,
        )
    else:
        import subprocess
        cmd = ['wham', str(args.min), str(args.max), str(args.bins), str(args.tol),
               str(args.temp), '0', args.metafile, args.pmf]
        if args.MC > 0:
            cmd += [str(args.MC), str(args.seed)]
        try:
            with open('wham.log', 'a') as log:
                result = subprocess.run(cmd, stdout=log, stderr=log)
        except FileNotFoundError:
            raise SystemExit("Error: the 'wham' executable was not found on PATH.")
        if result.returncode != 0 or not os.path.exists(args.pmf):
            raise SystemExit(f"Error: WHAM failed (exit code {result.returncode}); see wham.log.")


if __name__ == '__main__':
    wham()