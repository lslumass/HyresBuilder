Extending a Simulation
======================

Everything on this page is added on top of a standard setup. Most additions
change the OpenMM ``System`` and therefore go into the ``modification``
function of the setup call, which runs after the force field is built and
before the ``Simulation`` is created:

.. code-block:: python

   from HyresBuilder import utils

   def mod(system):
       ...                      # add restraints, rigid bodies, extra forces

   system, sim = utils.setup(params, modification=mod)

Each section links to the module that documents the full set of functions and
arguments.

.. contents::
   :local:
   :depth: 1

----

Pre-relaxing a poor starting structure
--------------------------------------

Packed or converted structures can contain overlapping beads, where the force
field gives enormous forces and minimization fails with NaN.
:func:`HyresBuilder.Relax.relax_simulation` first relaxes the positions with
all nonbonded interactions replaced by a soft repulsion, keeping bonds, angles
and constraints. It is called after setup and before the regular minimization:

.. code-block:: python

   from HyresBuilder import utils, Relax

   system, sim = utils.setup(params)
   Relax.relax_simulation(sim, system)
   sim.minimizeEnergy(maxIterations=500000, tolerance=0.01)

It needs scipy. The simulation's own ``System`` is not modified.

----

Rigid bodies
------------

:mod:`HyresBuilder.Rigid` turns groups of atoms into rigid bodies, for example
folded domains or the chains of a fibril. The geometry of each body is taken
from the input PDB.

.. code-block:: python

   from HyresBuilder.Rigid import createRigidSegments, createRigidComplex

   def mod(system):
       # residues 27-95 of every chain P001 to P080, one rigid body per chain
       createRigidSegments(system, params.psf, params.pdb,
                           residues="27-95", segments="P001-P080")

       # residues of two chains held together as one rigid complex
       createRigidComplex(system, params.psf, params.pdb,
                          residues={"P081": "27-95", "P082": "110-180"})

   system, sim = utils.setup(params, modification=mod)

Useful variants:

* ``loop=False`` keeps only helix and strand residues rigid and leaves the
  coils free (needs mdtraj); ``CA=True`` makes only the CA atoms rigid.
* :func:`~HyresBuilder.Rigid.createRigidCA` makes only selected atom names
  rigid, for example ``'CA'`` or ``'P'``.
* :func:`~HyresBuilder.Rigid.RigidSmallMols` makes many small-molecule copies
  rigid at once, whole or by atom range:
  ``RigidSmallMols(system, psf, pdb, atoms="10-15", segments="M001-M500")``.
* :func:`~HyresBuilder.Rigid.createRigidBodies` is the low-level function that
  takes lists of atom indices.

----

Restraints
----------

Two modules provide restraints. All functions add forces to the ``System`` in
place.

:mod:`HyresBuilder.addRestraints` works with an OpenMM ``PDBFile`` object:

.. code-block:: python

   from openmm.app import PDBFile
   from HyresBuilder import addRestraints

   pdb = PDBFile(params.pdb)

   def mod(system):
       # harmonic positional restraints on the CA atoms of residues 1 to 5
       addRestraints.posres_CAs(system, pdb, residue_list=[1, 2, 3, 4, 5], kpos=300.0)

It also has :func:`~HyresBuilder.addRestraints.posres` (atoms by index),
:func:`~HyresBuilder.addRestraints.comres_xyz` and
:func:`~HyresBuilder.addRestraints.comres_2d` (centre-of-mass restraints in
three or two dimensions), and
:func:`~HyresBuilder.addRestraints.posre_amyloid` /
:func:`~HyresBuilder.addRestraints.freeze_amyloid` for the structured core of
an amyloid fibril.

:mod:`HyresBuilder.Restraints` works with PDB file names and MDTraj selections
(needs mdtraj):

.. code-block:: python

   from HyresBuilder import Restraints

   def mod(system):
       # keep the internal structure of two folded domains with CA-CA bonds
       domains = [('A', (1, 50)), ('B', (75, 200))]
       Restraints.domain_3D_restraint(system, 'reference.pdb', domains, Kcons=400)

       # hold the distance between the centres of mass of two atom groups at 1.0 nm
       Restraints.COM_relative_restraint(system, [([0, 1, 2], [3, 4, 5], 1.0, 400)])

It also has backbone, CA and centre-of-mass positional restraints.

----

Crowding
--------

Crowding can be mimicked by scaling the LJ well depth. There are two ways:

.. code-block:: python

   # 1. scale the side-chain atom types when the parameter files are loaded
   system, sim = utils.setup_crowd(params, crowding_factor=1.2)

   # 2. scale pairs of the built LJ force
   def mod(system):
       utils.crowding_effect(system, crowding_factor=1.4, psf=params.psf)

   system, sim = utils.setup(params, modification=mod)

:func:`~HyresBuilder.utils.crowding_effect` scales all pairs except
backbone–backbone by default; ``mode='sidechain'`` scales only side chain–side
chain pairs and ``mode='all'`` every pair.

----

Amyloid aging
-------------

:func:`HyresBuilder.Aging.inRegisterHB` adds backbone hydrogen bonds that form
only between residues with the same residue number on different chains, which
favours parallel in-register β-sheets. ``age`` is the well depth in kcal/mol.

.. code-block:: python

   from openmm.app import CharmmPsfFile
   from HyresBuilder import Aging

   top = CharmmPsfFile(params.psf).topology

   def mod(system):
       Aging.inRegisterHB(system, top, res_list=list(range(10, 40)), age=2.0)

   system, sim = utils.setup(params, modification=mod)

----

Metabolites and custom molecules
--------------------------------

Metabolite residues need residue-specific bonded parameters, which
:func:`HyresBuilder.Metabolome.modify_metabolite` applies after the system is
built (as in ``run_latest_Metabolite.py``):

.. code-block:: python

   from openmm.app import CharmmPsfFile
   from HyresBuilder.Metabolome import modify_metabolite

   def mod(system):
       modify_metabolite(CharmmPsfFile(params.psf), system, custom=params.custom)

   system, sim = utils.setup(params, modification=mod)

A molecule that is not in the force field is defined in an ``.itp``-style
file. With ``params.custom = "ABC"`` (the ``-r ABC`` option of the run
scripts), ``ABC.itp`` in the working directory is converted to CHARMM files by
:func:`~HyresBuilder.utils.itp2charmm` and loaded. Use ``genpsf --custom ABC``
to build the PSF. ``examples/custom_molecule.itp`` shows the format.

----

Mg²⁺ and Ca²⁺
-------------

For RNA with explicit divalent ions use :func:`~HyresBuilder.utils.setupMg`
(``run_latest_Mg.py``). The strength of the phosphate–Mg²⁺ interaction,
``params.lmd``, comes from the Mg²⁺ concentration:

.. code-block:: python

   params.lmd = utils.nMg2lmd(params.Mg, params.temp, RNA='rA')
   system, sim = utils.setupMg(params)

Presets exist for a few RNAs; :func:`~HyresBuilder.utils.estimate_lmd` gives a
rough estimate for others from the chain length and radius of gyration.

----

Umbrella sampling
-----------------

:mod:`HyresBuilder.USampling` runs umbrella sampling along the distance
between the centres of mass of two atom groups and computes the PMF with the
Grossfield ``wham`` program, which must be installed separately:

1. :func:`~HyresBuilder.USampling.US_define_windows` defines the window targets.
2. :func:`~HyresBuilder.USampling.US_initial_windows` pulls the system to the
   first window.
3. :func:`~HyresBuilder.USampling.US_create_windows` sweeps along the
   coordinate and saves a structure per window.
4. :func:`~HyresBuilder.USampling.US_collect_cv` samples one window and records
   the coordinate.
5. ``gfwham`` writes the metafile and computes the PMF:

.. code-block:: bash

   gfwham metafile.txt 0.5 5.5 18 300 --temp 300 --bins 100
   gfwham metafile.txt 0.5 5.5 18 300 --no-gen-metafile --block    # with error estimate

The arguments are the metafile, the lower and upper bound of the coordinate in
nm, the number of windows and the force constant in kJ mol⁻¹ nm⁻².
