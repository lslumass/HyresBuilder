Running Simulations
===================

HyresBuilder provides ready-to-use scripts (folder ``scripts`` of the
repository) for running HyRes and iCon coarse-grained MD simulations with
OpenMM. ``run_latest.py`` is the general one; the others differ only in the
setup function they call.

.. contents::
   :local:
   :depth: 1

----

Command-Line Usage
------------------

.. code-block:: bash

   python run_latest.py -c <pdb> -p <psf> -o <output> [options]

**Arguments:**

.. list-table::
   :widths: 15 15 60
   :header-rows: 1

   * - Flag
     - Default
     - Description
   * - ``-c``, ``--pdb``
     - ``conf.pdb``
     - Input PDB coordinate file (coarse-grained).
   * - ``-p``, ``--psf``
     - ``conf.psf``
     - Input CHARMM PSF topology file.
   * - ``-o``, ``--out``
     - ``system``
     - Prefix for all output files (``.dcd``, ``.pdb``, ``.log``, ``.chk``, ``.xml``).
   * - ``-t``, ``--temp``
     - ``303``
     - Simulation temperature in Kelvin.
   * - ``-b``, ``--box``
     - —
     - Box dimensions in nm. One value for cubic, three for orthorhombic.
       Required for ``NVT`` and ``NPT``.
   * - ``-s``, ``--salt``
     - ``150.0``
     - Monovalent salt concentration in mM.
   * - ``-e``, ``--ens``
     - ``NVT``
     - Ensemble: ``NPT``, ``NVT``, or ``non`` (non-periodic).
   * - ``-m``, ``--Mg``
     - ``0.0``
     - Mg²⁺ concentration in mM (used by ``run_latest_Mg.py`` and
       ``run_latest_rG4s.py``).
   * - ``-r``, ``--custom``
     - —
     - Custom residues, comma-separated (e.g. ``ABC,UVW``). ``ABC.itp`` and
       ``UVW.itp`` must be in the working directory.

----

Run Scripts
-----------

.. list-table::
   :widths: 32 28 40
   :header-rows: 1

   * - Script
     - Setup function
     - Use
   * - ``run_latest.py``
     - :func:`~HyresBuilder.utils.setup`
     - Proteins, RNA, DNA, aminoglycosides, metabolites, polymers and their
       mixtures.
   * - ``run_latest_Mg.py``
     - :func:`~HyresBuilder.utils.setupMg`
     - Systems with explicit Mg²⁺ or Ca²⁺ ions; the phosphate–Mg²⁺ strength
       ``lmd`` is computed from ``-m``.
   * - ``run_latest_rG4s.py``
     - :func:`~HyresBuilder.utils.rG4s_setup`
     - RNA G-quadruplexes; adds ``--Ca``, ``--rna`` and ``-g/--GG`` (G–G pair
       strength, default 3.0 kcal/mol).
   * - ``run_latest_Metabolite.py``
     - :func:`~HyresBuilder.utils.setup` with :func:`~HyresBuilder.Metabolome.modify_metabolite`
     - Metabolites, including custom ones given with ``-r``.
   * - ``run_latest_crowding_effect.py``
     - :func:`~HyresBuilder.utils.setup` with :func:`~HyresBuilder.utils.crowding_effect`
     - Implicit crowding by scaling the LJ well depth.
   * - ``run_iConRNA.py``
     - :func:`~HyresBuilder.utils.iConRNA_setup`
     - The original iConRNA model (PNAS 2025).
   * - ``run_resume.py``
     - :func:`~HyresBuilder.utils.setup`
     - Continue a run from its checkpoint (see `Restarting a Run`_).
   * - ``run_demo.py``
     - :func:`~HyresBuilder.utils.setup`
     - Short demonstration run.

There is also :func:`~HyresBuilder.utils.iConDNA_setup` for iConDNA systems and
:func:`~HyresBuilder.utils.setup_crowd`, which scales the side-chain LJ well
depth when the parameter files are loaded. All setup functions take the same
``params`` object and return ``(system, sim)``.

----

Simulation Parameters
---------------------

The following parameters are set internally in the script and can be adjusted
by editing ``run_latest.py`` directly:

.. list-table::
   :widths: 25 20 55
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``dt_equil``
     - ``0.0001 ps``
     - Time step for equilibration. It is small so that a poor starting
       structure can relax.
   * - ``dt_prod``
     - ``0.008 ps``
     - Time step for production simulation.
   * - ``prod_step``
     - ``1,250,000,000``
     - Number of production steps (10 µs at 0.008 ps/step).
   * - ``equil_step``
     - ``10,000``
     - Number of equilibration steps.
   * - ``log_freq``
     - ``1,250``
     - Steps between log file entries.
   * - ``traj_freq``
     - ``25,000``
     - Steps between trajectory frames (DCD/XTC).
   * - ``pdb_freq``
     - ``12,500,000``
     - Steps between PDB snapshot frames.
   * - ``chk_freq``
     - ``125,000``
     - Steps between checkpoint saves.
   * - ``pressure``
     - ``1 atm``
     - Pressure for NPT barostat.
   * - ``friction``
     - ``0.1 ps⁻¹``
     - Friction coefficient for Langevin integrator.
   * - ``er_ref``
     - ``60.0``
     - Reference dielectric constant (see `Electrostatics`_).
   * - ``gpu_id``
     - ``"0"``
     - CUDA device index. Under SLURM the allocated GPU is always device 0.

The scripts differ in these values, so check the one you use. For example,
``run_latest_Mg.py``, ``run_latest_rG4s.py`` and ``run_resume.py`` run
250,000,000 steps and save a frame every 5,000 steps, and ``run_latest_Mg.py``
equilibrates with ``dt = 0.001 ps``.

----

Simulation Workflow
-------------------

The script runs in four sequential stages:

**1. System Setup**

Calls :func:`~HyresBuilder.utils.setup` to build the full OpenMM system
including the HyRes/iCon force field, the integrator, and the CUDA simulation
context (mixed precision). Nonbonded interactions use a 1.2 nm cutoff with
switching from 1.1 nm; the Debye–Hückel force uses 1.8 nm. The serialized
system is saved as ``<out>.xml`` for inspection, and the name and force group
of every force are printed.

**2. Energy Minimization**

.. code-block:: text

   Max iterations : 500,000
   Tolerance      : 0.01 kJ/mol/nm

Potential energy is printed before and after minimization. If the starting
structure has overlapping beads and minimization fails, pre-relax it first
with :func:`HyresBuilder.Relax.relax_simulation` (see :doc:`extensions`).

**3. Equilibration**

Runs ``10,000`` steps at ``dt = 0.0001 ps`` using the Langevin integrator
to relax the system before production.

**4. Production Simulation**

Switches to ``dt = 0.008 ps`` and runs ``1,250,000,000`` steps. Output files
are written during production:

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - File
     - Contents
   * - ``<out>.dcd``
     - DCD trajectory (every 25,000 steps)
   * - ``<out>.pdb``
     - PDB snapshots (every 12,500,000 steps)
   * - ``<out>.log``
     - Step, temperature, total energy, speed
   * - ``<out>.chk``
     - Checkpoint for restarting (every 125,000 steps)
   * - ``<out>.xml``
     - Serialized OpenMM system (written at setup)

----

Electrostatics
--------------

Charged beads interact through a Debye–Hückel potential,

.. code-block:: text

   E = 138.935456/er * q1*q2/r * exp(-r/dh)

with two parameters that the setup functions compute and print:

* ``er``, the effective dielectric constant of the charge–charge interaction:
  ``er = cal_er(T) * er_ref / 77.6``, where :func:`~HyresBuilder.utils.cal_er`
  is the dielectric constant of water at temperature ``T``. With the default
  ``er_ref = 60`` this gives about 60 at 298 K.
* ``dh``, the screening length, from :func:`~HyresBuilder.utils.cal_dh`. It
  depends on the salt concentration and on the dielectric constant of water
  itself (not on ``er_ref``); it is about 0.78 nm at 150 mM and 298 K.

For RNA and DNA with Mg²⁺, the phosphate–Mg²⁺ interaction is scaled by ``lmd``,
which :func:`~HyresBuilder.utils.nMg2lmd` computes from the Mg²⁺ concentration.

When at most 15% of the beads are charged, this force is restricted to the
charged beads, which is faster and gives the same result (see
:doc:`performance`).

----

Starting Velocities
-------------------

The setup functions draw the starting velocities from the Maxwell–Boltzmann
distribution at the target temperature. They do this with a negligible time
step and then restore the requested one, so the velocities are correct also
when the input structure is not minimized and ``params.dt`` is a production
time step. Minimization does not change them. To draw new ones, call
``sim.context.setVelocitiesToTemperature(temperature)`` after minimizing.

----

Restarting a Run
----------------

``run_resume.py`` continues a run from its checkpoint with the same options
as the original run:

.. code-block:: bash

   python run_resume.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 15 15 50 -s 150

It rebuilds the system, loads ``<out>.chk`` (or the file given with ``-r``),
and appends to ``<out>.xtc`` and ``<out>.log``. Since ``run_latest.py`` writes
a DCD trajectory by default, switch one of the two scripts to the other
trajectory format if you want a single appended file.

A checkpoint stores positions, velocities and the box, and can only be loaded
on the same OpenMM version and the same kind of GPU. It can be loaded whether
or not the hydrogen-bond plugin of :doc:`performance` is in use: a checkpoint
written without the plugin continues with it, and the reverse. The system must
be built with the same force field options as the original run.

----

Examples
--------

Single chain in non-periodic system at 298 K, 150 mM NaCl:

.. code-block:: bash

   python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e non -s 150

Slab simulation of condensate in a 15×15×50 nm box:

.. code-block:: bash

   python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 15 15 50 -s 150

RNA simulation with 5 mM MgCl₂ in a 10 nm cubic box at 298 K:

.. code-block:: bash

   python run_latest_Mg.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 10 -s 150 -m 5

RNA G-quadruplex with a G–G strength of 3.5 kcal/mol:

.. code-block:: bash

   python run_latest_rG4s.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 10 -s 150 -g 3.5

----

Custom Force Modifications
--------------------------

To add extra forces or modify the system before simulation, define a custom
function and pass it to ``utils.setup``. It is called after the built-in
forces are added and before the simulation is created:

.. code-block:: python

   from openmm import CustomExternalForce

   def mod(system):
       custom_force = CustomExternalForce("k*x^2")
       custom_force.addGlobalParameter("k", 100.0)
       system.addForce(custom_force)

   system, sim = utils.setup(params, modification=mod)

After modifying the system post-setup (e.g. changing force parameters via
the context), reinitialize the context to apply changes:

.. code-block:: python

   sim.context.reinitialize(preserveState=True)

:doc:`extensions` lists the ready-made modifications: restraints, rigid
bodies, crowding, amyloid aging and others.

----

Output Files
------------

After a completed run, the following files will be present:

.. code-block:: text

   test.xml      ← serialized OpenMM system (inspect forces and parameters)
   test.dcd      ← DCD trajectory for analysis
   test.pdb      ← periodic PDB snapshots
   test.log      ← thermodynamic log (step, T, energy, speed)
   test.chk      ← final checkpoint (use to restart simulation)

----

.. note::
   To switch from DCD to XTC trajectory format, comment out the
   ``DCDReporter`` line and uncomment the ``XTCReporter`` line in the script.
