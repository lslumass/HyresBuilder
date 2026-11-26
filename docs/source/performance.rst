Performance Options
===================

Two options make large systems faster. Neither changes the energies or the
forces: they only change how the pairs are found.

----

Debye-Hückel on charged beads only
----------------------------------

The Debye-Hückel energy is proportional to ``charge1*charge2``, so every pair
with an uncharged bead contributes exactly zero. When at most 15% of the beads
are charged, the force builders restrict the ``DH_ElecForce`` to the charged
beads with an interaction group. This also takes the 1.8 nm electrostatic
cutoff out of the neighbour list it otherwise shares with the LJ force
(cutoff 1.2 nm), which is where most of the gain comes from.

It is automatic, and ``setup`` prints a line when it is applied:

.. code-block:: text

   DH_ElecForce: restricted to the 400 charged beads (1.4% of 29000)

It applies to :func:`HyresBuilder.FFs.buildSystem`, ``rG4sSystem``,
``buildMgSystem`` and ``iConDNASystem``. It does not apply to
``iConRNASystem``, where LJ and electrostatics share one force.

The rule is set by two module-level values in :mod:`HyresBuilder.FFs`, which
must be changed before the system is built:

.. code-block:: python

   from HyresBuilder import FFs, utils

   FFs.DH_CHARGED_ONLY = 'auto'         # default: only when few beads are charged
   FFs.DH_CHARGED_ONLY = True           # always
   FFs.DH_CHARGED_ONLY = False          # never
   FFs.DH_CHARGED_MAX_FRACTION = 0.15   # the limit used by 'auto'

   system, sim = utils.setup(params)

With many charged beads the separate pair list costs more than it saves, which
is why ``'auto'`` has a limit. Nucleic-acid systems sit close to it (one
charged phosphate per nucleotide).

.. note::
   The set of charged beads is fixed when the force is built. If your own code
   later gives a neutral bead a charge with ``setParticleParameters``, set
   ``FFs.DH_CHARGED_ONLY = False`` first.

----

Neighbour list for hydrogen-bond forces
---------------------------------------

OpenMM computes a ``CustomHbondForce`` by testing every block of donors
against every block of acceptors on every step, so the cost grows with
donors × acceptors. The optional ``hbond_nl`` plugin (folder
``plugins/hbond_nl`` of the repository) replaces that search with a
donor-acceptor neighbour list. It applies to every ``CustomHbondForce``: the
backbone N-H···O force, the in-register force of :mod:`HyresBuilder.Aging`,
and the RNA and DNA base-pairing forces. The ``System``, the run script and a
saved ``system.xml`` are unchanged.

**Build** it once, against the OpenMM you run (CUDA platform; needs CMake, a
C++17 compiler and the CUDA headers):

.. code-block:: bash

   conda activate <your OpenMM environment>
   cd plugins/hbond_nl
   cmake -S . -B build -DOPENMM_DIR=$CONDA_PREFIX
   cmake --build build -j
   cmake --install build

``cmake --install`` copies ``libHbondNL.so`` into OpenMM's plugin folder,
where OpenMM loads it for every run from that environment. Rebuild after
upgrading OpenMM.

Without the install step, every ``setup`` function calls
:func:`HyresBuilder.utils.load_hbond_plugin`, which looks for the library at
the environment variable ``HBONDNL_LIB`` and then at
``plugins/hbond_nl/build/libHbondNL.so`` next to the package (found only when
HyresBuilder runs from the source folder, for example after
``pip install -e .``). When the library is not found, the run uses OpenMM's
stock kernel.

**Test** the installation on a machine with a GPU:

.. code-block:: bash

   hbondtest                              # or: python -m HyresBuilder.testPlugin

It needs no input files and takes a few seconds. It checks that the library is
found and is the kernel in use, compares its energies and forces with OpenMM's
stock kernel on a synthetic system, and ends with ``RESULT: PASS`` or
``RESULT: FAIL``. See :mod:`HyresBuilder.testPlugin`.

**Settings** are environment variables:

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Variable
     - Default
     - Meaning
   * - ``HBONDNL_DISABLE``
     - ``0``
     - ``1`` uses the stock kernel for everything
   * - ``HBONDNL_MIN_PAIRS``
     - ``4e6``
     - forces with fewer donors × acceptors use the stock kernel
   * - ``HBONDNL_PADDING``
     - ``0.2``
     - padding added to the cutoff for the list, in nm
   * - ``HBONDNL_VERBOSE``
     - ``0``
     - ``1`` prints which kernel each force uses and how often the list is rebuilt

**Limits.** The plugin hands these cases to the stock kernel: no cutoff or a
non-periodic cutoff (``-e non``), triclinic boxes, and small forces (below
``HBONDNL_MIN_PAIRS``), so a single chain gains nothing from it. Only the
CUDA platform on a single GPU is supported.

----

Measured speed
--------------

OpenMM 8.6.1, RTX 5070 Ti, 8 fs time step:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - System
     - Before
     - Charged-only DH
     - \+ hbond plugin
   * - GY23 LLPS (29K beads)
     - 3.36 µs/day
     - 4.34 µs/day
     - 4.70 µs/day
   * - LAF1-RGG LLPS (105K beads)
     - 1.19 µs/day
     - 1.63 µs/day
     - 1.94 µs/day
   * - G3BP1-FMRP condensate (677K beads)
     - 118 ns/day
     -
     - 228 ns/day

The gain from the plugin grows with system size, because the stock search is
quadratic in the number of donors and acceptors and the list is linear.

----

Validation
----------

Compared with the previous code (stock kernel, Debye-Hückel over all beads):

* Per-force energies and forces on eight systems (protein, protein + RNA with
  ``setup``, ``rG4s_setup`` and ``setupMg``, DNA, two condensates, an aging
  run and a non-periodic monomer) agree to single-precision rounding: energies
  within 5e-5 kJ/mol, forces within a relative 3e-6.
* In double precision, NVT and NPT trajectories of 400 steps are identical to
  1e-11 nm, and energies still match after ``setState``, ``loadCheckpoint``,
  a box change and ``updateParametersInContext``.
* TDP-43 LCD monomer, 4 × 200 ns each: helix fraction 7.19 ± 0.15% before and
  7.21 ± 0.12% after; radius of gyration 2.84 ± 0.05 nm and 2.82 ± 0.06 nm.
