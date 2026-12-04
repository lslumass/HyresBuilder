Quickstart
==========

HyresBuilder prepares structures, topologies and force fields for coarse-grained
OpenMM simulations with the **HyRes** protein model and the **iConRNA / iConDNA**
nucleic-acid models, together with metabolites, aminoglycosides and
coarse-grained polymers (PEG, polyphosphate and others).

.. contents::
   :local:
   :depth: 1

----

Installation
------------

.. code-block:: bash

   git clone https://github.com/lslumass/HyresBuilder.git
   cd HyresBuilder
   pip install .

**Dependencies:**

- `OpenMM <https://openmm.org/>`_ with the CUDA platform (the setup functions
  create the simulation on a GPU) and numpy.
- Optional: scipy for the pre-relaxation in :mod:`HyresBuilder.Relax`, and
  mdtraj for the selection- and DSSP-based helpers in
  :mod:`HyresBuilder.Restraints` and :mod:`HyresBuilder.Rigid`.

PSF files are built by HyresBuilder's own pure-Python builder
(:mod:`HyresBuilder.psfbuilder`); psfgen is not needed.

Installing the package provides these commands:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Command
     - Purpose
   * - ``pepbuilder``
     - build a HyRes peptide from a sequence
   * - ``iconbuilder``
     - build an RNA, DNA, polyphosphate or PEG chain from a sequence
   * - ``convert2cg``
     - convert an all-atom structure to the coarse-grained model
   * - ``genpsf``
     - write the PSF topology for a coarse-grained PDB
   * - ``mutate``
     - mutate, phosphorylate or dye-label residues of a coarse-grained PDB
   * - ``gfwham``
     - compute a PMF from umbrella-sampling data (needs the Grossfield ``wham`` program)
   * - ``hbondtest``
     - test the optional hydrogen-bond plugin (see :doc:`performance`)

Each command prints its options with ``-h``.

----

Step 1: Prepare Your PDB File
------------------------------

You have three options depending on your starting point:

A. Build a peptide from sequence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the command line:

.. code-block:: bash

   pepbuilder myprotein ACDEFGHIKLM

This outputs ``myprotein.pdb``. ``--linear`` builds an extended chain from the
base conformation only, and ``--check-clash`` rebuilds the chain if CA atoms
clash.

From Python:

.. code-block:: python

   from HyresBuilder import PeptideBuilder
   PeptideBuilder.build_peptide("myprotein", "ACDEFGHIKLM")

----

B. Build a nucleic acid or polymer chain from sequence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the command line:

.. code-block:: bash

   iconbuilder myrna AUGCAUGC      # RNA
   iconbuilder polyA A100          # 100 adenines
   iconbuilder mydna dATCG         # DNA: lowercase d prefix
   iconbuilder polyp P10           # polyphosphate, 10 units
   iconbuilder peg EO20            # PEG, 20 repeat units
   iconbuilder par PAR15           # poly(ADP-ribose), 15 units

Each outputs ``<name>.pdb``.

From Python:

.. code-block:: python

   from HyresBuilder import iConBuilder
   iConBuilder.build_rna("myrna", "AUGCAUGC")
   iConBuilder.build_dna("mydna", "ATCG")
   iConBuilder.build_polyP("polyp", 10)
   iConBuilder.build_peg("peg", 20)
   iConBuilder.build_par("par", 15)

----

C. Convert atomistic structure to coarse-grained
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Proteins, RNA, DNA and aminoglycosides can be converted, also as a mixed system
in one file.

From the command line:

.. code-block:: bash

   convert2cg input.pdb output.pdb

With options:

.. code-block:: bash

   # Add backbone amide hydrogens (if missing from PDB)
   convert2cg input.pdb output.pdb --hydrogen

   # Set terminal charge status: neutral, charged, NT or CT
   convert2cg input.pdb output.pdb --terminal charged

   # Renumber each segment's residues to start from 1
   convert2cg input.pdb output.pdb --renumber

   # CHARMM-style PDB whose DNA bases are named like RNA (ADE, GUA, CYT, THY)
   convert2cg input.pdb output.pdb --charmm

From Python:

.. code-block:: python

   from HyresBuilder import Convert2CG
   Convert2CG.at2cg("input.pdb", "output.pdb", terminal="neutral")

.. note::
   If your PDB is missing backbone amide hydrogens (H-N), use the ``--hydrogen`` flag.

.. warning::
   Make sure there are no duplicated chain IDs or seg IDs for adjacent chains in your PDB file.

.. note::
   A PSF file is automatically created when using ``Convert2CG``.

----

Optional: mutate, phosphorylate or label residues
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``mutate`` changes residues of a coarse-grained PDB and writes a new PDB (run
``genpsf`` afterwards):

.. code-block:: bash

   mutate input.pdb output.pdb -s 123 -m ALA               # point mutation
   mutate input.pdb output.pdb -s 23 45 -m SEP TPO         # phosphorylation
   mutate input.pdb output.pdb -s 5 120 -m A48 A59         # Alexa 488 / 594 on cysteines
   mutate rna.pdb rna_mut.pdb -s 10 20 -m GUA CYT -d R001  # RNA

See :mod:`HyresBuilder.Mutator`.

----

Step 2: Prepare Your PSF File
------------------------------

If you used ``Convert2CG`` in Step 1C, the PSF is already created — skip this step.

Otherwise, generate the PSF from your CG PDB:

From the command line:

.. code-block:: bash

   genpsf conf.pdb conf.psf

   # With terminal charge status
   genpsf conf.pdb conf.psf --ter charged

From Python:

.. code-block:: python

   from HyresBuilder import GenPsf
   GenPsf.genpsf("conf.pdb", "conf.psf", terminal="neutral")

Available terminal options: ``neutral``, ``charged``, ``NT``, ``CT``, ``positive``.

For a system with many copies of a few molecules, the fast path builds one
template per molecule and replicates it. The PSF lists the molecules in the
order given, so the coordinate file must have them in that order:

.. code-block:: bash

   genpsf conf.pdb conf.psf --fast -p protein.pdb rna.pdb -n 100 20

Other options: ``--icon`` uses the original iConRNA topology (for
:func:`HyresBuilder.utils.iConRNA_setup`), and ``--custom ABC,UVW`` adds custom
metabolite residues defined in ``ABC.itp`` and ``UVW.itp``.

.. note::
   It is recommended to use different chain IDs for adjacent chains in your PDB,
   especially for phase separation simulations. See the
   `packmol example <https://github.com/lslumass/HyresBuilder/blob/main/examples/packmol.inp>`_
   for guidance.

----

Step 3: Run Simulation
-----------------------

Use the provided ``run_latest.py`` script (folder ``scripts`` of the repository):

.. code-block:: bash

   python run_latest.py -c conf.pdb -p conf.psf -o output_prefix [options]

**Common examples:**

Single chain in non-periodic system at 298 K, 150 mM NaCl:

.. code-block:: bash

   python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e non -s 150

Slab simulation of condensate in a 15×15×50 nm box:

.. code-block:: bash

   python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 15 15 50 -s 150

RNA simulation with 5 mM MgCl2 in a 10 nm cubic box (explicit Mg²⁺ uses its own
script):

.. code-block:: bash

   python run_latest_Mg.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 10 -s 150 -m 5

**Full options:**

.. code-block:: text

   -c, --pdb     PDB file (default: conf.pdb)
   -p, --psf     PSF file (default: conf.psf)
   -o, --out     Output prefix for .dcd, .pdb, .log, .chk, .xml files (default: system)
   -t, --temp    Temperature in K (default: 303 K)
   -b, --box     Box dimensions in nm, e.g. 50 50 50
   -s, --salt    NaCl concentration in mM (default: 150 mM)
   -e, --ens     Ensemble: NPT, NVT, or non (non-periodic) (default: NVT)
   -m, --Mg      Mg2+ concentration in mM
   -r, --custom  Custom residues, comma-separated (needs <name>.itp for each)

See :doc:`simulation` for the scripts for other systems, the workflow and the
parameters, :doc:`extensions` for restraints, rigid bodies and other additions,
and :doc:`performance` for the speed-up options.

----

Performance Benchmarks
-----------------------

Tested on **OpenMM 8.2, GTX 2080Ti**:

+---------------------------+-------------+-----------------+
| System                    | Beads       | Performance     |
+===========================+=============+=================+
| Monomer                   | 800         | 13 µs/day       |
+---------------------------+-------------+-----------------+
| GY23 LLPS                 | 29,000      | 1.5 µs/day      |
+---------------------------+-------------+-----------------+
| LAF1-RGG LLPS             | 105,000     | 550 ns/day      |
+---------------------------+-------------+-----------------+
| 0N4R Tau fibril           | 230,000     | 230 ns/day      |
+---------------------------+-------------+-----------------+

Tested on **L40S**:

+---------------------------+-------------+-----------------+
| System                    | Beads       | Performance     |
+===========================+=============+=================+
| TDP43                     | 90,000      | 1.9 µs/day      |
+---------------------------+-------------+-----------------+
| EWSLCD                    | 160,000     | 1.1 µs/day      |
+---------------------------+-------------+-----------------+
| 0N4R Tau fibril           | 230,000     | 750 ns/day      |
+---------------------------+-------------+-----------------+

These numbers predate the two speed-up options described in
:doc:`performance`, which make large systems 1.4 to 1.9 times faster.
